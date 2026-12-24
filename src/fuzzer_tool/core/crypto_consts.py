"""Crypto-constant sniffer: which hash/cipher tables a target carries.

Scans the target's data sections (``elf.word_section_spans``: rodata, data,
relro) for published algorithm constants, little- and big-endian::

    .rodata: ... 98 2f 8a 42 91 44 37 71 cf fb c0 b5 a5 db b5 e9 ...
                 ^ SHA-256 K[0..3], LE                -> CryptoAlgo.SHA256

Tables match on several consecutive words (>= 96 bits), so a chance hit in
random data is ~2**-96 per offset. Single-word or short signatures (TEA
delta, AES S-box head) are weaker; see ``_SIGS``. Shared IVs are split by a
second table:

    SHA-256 IV + BLAKE2 sigma -> BLAKE2S     SHA-256 IV alone -> SHA256
    SHA-512 IV + BLAKE2 sigma -> BLAKE2B     SHA-512 IV alone -> SHA512
    MD5 IV not followed by SHA-1's 5th word  -> MD5

``resolve_hlx`` turns ``--hlx-algo auto`` into the detected Merkle-Damgard
hash, which arms ``hash_len_ext``.
"""

from __future__ import annotations

import enum
import glob
import logging
import os
from collections.abc import Iterable, Mapping
from typing import NamedTuple

from fuzzer_tool.core.ec import P256, SECP256K1
from fuzzer_tool.core.elf import (
    RunpathKind,
    needed_libs,
    runpath_kind,
    runpaths,
    word_section_spans,
)
from fuzzer_tool.core.ldcache import load_cache

log = logging.getLogger(__name__)


class CryptoAlgo(enum.Enum):
    TEA = "tea"  # TEA/XTEA delta
    CHACHA = "chacha"  # Salsa20/ChaCha sigma/tau
    MD5 = "md5"
    SHA1 = "sha1"
    SHA256 = "sha256"
    SHA512 = "sha512"
    KECCAK = "keccak"  # SHA-3 / SHAKE
    BLAKE2B = "blake2b"
    BLAKE2S = "blake2s"
    CRC32 = "crc32"
    AES = "aes"
    MLDSA = "mldsa"  # FIPS 204 NTT zetas
    MLKEM = "mlkem"  # FIPS 203 NTT zetas
    SLHDSA = "slhdsa"  # FIPS 205 parameter-set names
    FNDSA = "fndsa"  # FIPS 206 (Falcon) NTT tables, names
    SECP256K1 = "secp256k1"
    P256 = "p256"  # secp256r1 / prime256v1


class _Mark(enum.Enum):
    """Raw signature hits, before IV disambiguation."""

    TEA_DELTA = enum.auto()
    CHACHA_SIGMA = enum.auto()
    CHACHA_TAU = enum.auto()
    MD5_T = enum.auto()
    MD5_IV = enum.auto()
    SHA1_IV = enum.auto()
    SHA256_K = enum.auto()
    SHA256_IV = enum.auto()
    SHA512_K = enum.auto()
    SHA512_IV = enum.auto()
    KECCAK_RC = enum.auto()
    BLAKE2_SIGMA = enum.auto()
    CRC32_TABLE = enum.auto()
    AES_SBOX = enum.auto()
    MLDSA_ZETAS = enum.auto()
    MLKEM_ZETAS = enum.auto()
    SLHDSA_NAME = enum.auto()
    FNDSA_TABLE = enum.auto()
    FNDSA_NAME = enum.auto()
    SECP256K1_CONST = enum.auto()
    P256_CONST = enum.auto()


_U16 = 2
_U32 = 4
_U64 = 8

# Published constants (spec values). Tables are truncated to their head.
TEA_DELTA = 0x9E3779B9  # floor(2**32 / golden ratio)
CHACHA_SIGMA = b"expand 32-byte k"  # RFC 7539
CHACHA_TAU = b"expand 16-byte k"  # Salsa20 16-byte key
MD5_T_HEAD = (0xD76AA478, 0xE8C7B756, 0x242070DB, 0xC1BDCEEE)  # RFC 1321
MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)  # RFC 1321
SHA1_IV = MD5_IV + (0xC3D2E1F0,)  # FIPS 180-4 5.3.1
SHA256_K_HEAD = (0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5)  # FIPS 180-4 4.2.2
SHA256_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A)  # = BLAKE2s IV[0..3]
SHA512_K_HEAD = (
    0x428A2F98D728AE22,
    0x7137449123EF65CD,
    0xB5C0FBCFEC4D3B2F,
    0xE9B5DBA58189DBBC,
)  # FIPS 180-4 4.2.3
SHA512_IV = (
    0x6A09E667F3BCC908,
    0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B,
    0xA54FF53A5F1D36F1,
)  # FIPS 180-4 5.3.5, = BLAKE2b IV[0..3]
KECCAK_RC_HEAD = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
)  # Keccak-f[1600] iota
BLAKE2_SIGMA_HEAD = bytes(range(16)) + bytes(
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3)
)  # RFC 7693 sigma rows 0-1, uint8
CRC32_TABLE_HEAD = (0x00000000, 0x77073096, 0xEE0E612C, 0x990951BA)  # reflected 0xEDB88320
AES_SBOX_HEAD = bytes.fromhex("637c777bf26b6fc53001672bfed7ab76")  # FIPS 197 row 0
# ML-DSA zetas[1..4] = 1753^brv8(i) mod q (FIPS 204 appendix B). zetas[0] is
# 0 or 1 depending on layout, so it is left out. Three layouts ship:
MLDSA_ZETAS_PLAIN = (4808194, 3765607, 3761513, 5178923)  # spec values
MLDSA_ZETAS_MONT = (25847, 5771523, 7861508, 237124)  # x 2^32 mod q
MLDSA_ZETAS_CENTERED = (25847, -2608894, -518909, 237124)  # pq-crystals ref
# ML-KEM zetas[1..8] = 17^brv7(i) mod 3329 (FIPS 203 appendix A). 16-bit
# words: eight give the 128 bits four int32 ML-DSA zetas give.
MLKEM_ZETAS_PLAIN = (1729, 2580, 3289, 2642, 630, 1897, 848, 1062)  # spec values
MLKEM_ZETAS_MONT = (2571, 2970, 1812, 1493, 1422, 287, 202, 3158)  # x 2^16 mod q
MLKEM_ZETAS_CENTERED = (-758, -359, -1517, 1493, 1422, 287, 202, -171)  # pq-crystals ref
# SLH-DSA has no tables (hash-only): parameter-set names in rodata.
# Full names, not family prefixes (PR #571 review): a generic "SLH-DSA-"
# or "SPHINCS+" prefix armed the mutator on unrelated targets that merely
# mention the family. OpenSSL: "SLH-DSA-SHA2-128s"; liboqs:
# "SPHINCS+-SHAKE-256s-simple"; pq-crystals ref carries none.
SLHDSA_NAMES = (
    b"SLH-DSA-SHA2-128s",
    b"SLH-DSA-SHA2-128f",
    b"SLH-DSA-SHA2-192s",
    b"SLH-DSA-SHA2-192f",
    b"SLH-DSA-SHA2-256s",
    b"SLH-DSA-SHA2-256f",
    b"SLH-DSA-SHAKE-128s",
    b"SLH-DSA-SHAKE-128f",
    b"SLH-DSA-SHAKE-192s",
    b"SLH-DSA-SHAKE-192f",
    b"SLH-DSA-SHAKE-256s",
    b"SLH-DSA-SHAKE-256f",
    b"SPHINCS+-SHA2-128s-simple",
    b"SPHINCS+-SHA2-128f-simple",
    b"SPHINCS+-SHA2-192s-simple",
    b"SPHINCS+-SHA2-192f-simple",
    b"SPHINCS+-SHA2-256s-simple",
    b"SPHINCS+-SHA2-256f-simple",
    b"SPHINCS+-SHAKE-128s-simple",
    b"SPHINCS+-SHAKE-128f-simple",
    b"SPHINCS+-SHAKE-192s-simple",
    b"SPHINCS+-SHAKE-192f-simple",
    b"SPHINCS+-SHAKE-256s-simple",
    b"SPHINCS+-SHAKE-256f-simple",
)
# Falcon NTT tables mod 12289, entries 1..8: 7^rev10(u) (7: 2048th root),
# x 2^16 mod q (vrfy.c GMb), and the inverse (iGMb). Entry 0 is 1 or 4091.
FNDSA_NTT_PLAIN = (10810, 7143, 4043, 10984, 722, 5736, 8155, 3542)
FNDSA_NTT_GMB = (7888, 11060, 11208, 6960, 4342, 6275, 9759, 1591)
FNDSA_NTT_IGMB = (4401, 1081, 1229, 2530, 6014, 7947, 5329, 2579)
# Full parameter-set names, not a family prefix (as SLHDSA_NAMES).
FNDSA_NAMES = (b"FN-DSA-512", b"FN-DSA-1024", b"Falcon-512", b"Falcon-1024")


def _words(values: tuple[int, ...], width: int) -> tuple[bytes, ...]:
    """LE and BE byte layouts of a word table (deduped)."""
    le = b"".join(v.to_bytes(width, "little") for v in values)
    be = b"".join(v.to_bytes(width, "big") for v in values)
    return tuple(dict.fromkeys((le, be)))


def _int32s(*tables: tuple[int, ...]) -> tuple[bytes, ...]:
    """LE/BE layouts of signed int32 tables (two's complement)."""
    words = (_words(tuple(v & 0xFFFFFFFF for v in t), _U32) for t in tables)
    return tuple(dict.fromkeys(nd for pair in words for nd in pair))


def _int16s(*tables: tuple[int, ...]) -> tuple[bytes, ...]:
    """LE/BE layouts of signed int16 tables (two's complement)."""
    words = (_words(tuple(v & 0xFFFF for v in t), _U16) for t in tables)
    return tuple(dict.fromkeys(nd for pair in words for nd in pair))


def _u256(*values: int) -> tuple[bytes, ...]:
    """LE and BE 32-byte layouts of 256-bit constants."""
    return tuple(v.to_bytes(32, order) for v in values for order in ("little", "big"))


def _swap32(raw: bytes) -> bytes:
    """A byte string read as BE u32 words (ChaCha sigma on a BE host)."""
    return b"".join(raw[i : i + _U32][::-1] for i in range(0, len(raw), _U32))


# Mark -> needles; any needle hit sets the mark.
_SIGS: dict[_Mark, tuple[bytes, ...]] = {
    _Mark.TEA_DELTA: _words((TEA_DELTA,), _U32),  # 32 bits: weakest signature
    _Mark.CHACHA_SIGMA: (CHACHA_SIGMA, _swap32(CHACHA_SIGMA)),
    _Mark.CHACHA_TAU: (CHACHA_TAU, _swap32(CHACHA_TAU)),
    _Mark.MD5_T: _words(MD5_T_HEAD, _U32),
    _Mark.MD5_IV: _words(MD5_IV, _U32),
    _Mark.SHA1_IV: _words(SHA1_IV, _U32),
    _Mark.SHA256_K: _words(SHA256_K_HEAD, _U32),
    _Mark.SHA256_IV: _words(SHA256_IV, _U32),
    _Mark.SHA512_K: _words(SHA512_K_HEAD, _U64),
    _Mark.SHA512_IV: _words(SHA512_IV, _U64),
    _Mark.KECCAK_RC: _words(KECCAK_RC_HEAD, _U64),
    _Mark.BLAKE2_SIGMA: (BLAKE2_SIGMA_HEAD,),
    _Mark.CRC32_TABLE: _words(CRC32_TABLE_HEAD, _U32),
    _Mark.AES_SBOX: (AES_SBOX_HEAD,),
    _Mark.MLDSA_ZETAS: _int32s(MLDSA_ZETAS_PLAIN, MLDSA_ZETAS_MONT, MLDSA_ZETAS_CENTERED),
    _Mark.MLKEM_ZETAS: _int16s(MLKEM_ZETAS_PLAIN, MLKEM_ZETAS_MONT, MLKEM_ZETAS_CENTERED),
    _Mark.SLHDSA_NAME: SLHDSA_NAMES,
    _Mark.FNDSA_TABLE: _int16s(FNDSA_NTT_PLAIN, FNDSA_NTT_GMB, FNDSA_NTT_IGMB),
    _Mark.FNDSA_NAME: FNDSA_NAMES,
    # Field prime and order. LE bytes = LE 32/64-bit limb arrays (OpenSSL BN);
    # BE = byte strings. 52-bit limbs (libsecp256k1) are not covered.
    _Mark.SECP256K1_CONST: _u256(SECP256K1.p, SECP256K1.n),
    _Mark.P256_CONST: _u256(P256.p, P256.n),
}

# Marks that name one algorithm outright.
_DIRECT = {
    _Mark.TEA_DELTA: CryptoAlgo.TEA,
    _Mark.CHACHA_SIGMA: CryptoAlgo.CHACHA,
    _Mark.CHACHA_TAU: CryptoAlgo.CHACHA,
    _Mark.MD5_T: CryptoAlgo.MD5,
    _Mark.SHA1_IV: CryptoAlgo.SHA1,
    _Mark.SHA256_K: CryptoAlgo.SHA256,
    _Mark.SHA512_K: CryptoAlgo.SHA512,
    _Mark.KECCAK_RC: CryptoAlgo.KECCAK,
    _Mark.CRC32_TABLE: CryptoAlgo.CRC32,
    _Mark.AES_SBOX: CryptoAlgo.AES,
    _Mark.MLDSA_ZETAS: CryptoAlgo.MLDSA,
    _Mark.MLKEM_ZETAS: CryptoAlgo.MLKEM,
    _Mark.SLHDSA_NAME: CryptoAlgo.SLHDSA,
    _Mark.FNDSA_TABLE: CryptoAlgo.FNDSA,
    _Mark.FNDSA_NAME: CryptoAlgo.FNDSA,
    _Mark.SECP256K1_CONST: CryptoAlgo.SECP256K1,
    _Mark.P256_CONST: CryptoAlgo.P256,
}


class _SharedIv(NamedTuple):
    iv: _Mark
    blake: CryptoAlgo  # IV plus BLAKE2 sigma
    sha: CryptoAlgo  # IV alone


_SHARED_IVS = (
    _SharedIv(_Mark.SHA256_IV, CryptoAlgo.BLAKE2S, CryptoAlgo.SHA256),
    _SharedIv(_Mark.SHA512_IV, CryptoAlgo.BLAKE2B, CryptoAlgo.SHA512),
)

HLX_AUTO = "auto"
"""``--hlx-algo auto``: pick the length-extension hash from the target."""

# Strongest first: a binary with SHA-256 and MD5 most likely MACs with SHA-256.
_HLX_ORDER = (
    (CryptoAlgo.SHA256, "sha256"),
    (CryptoAlgo.SHA1, "sha1"),
    (CryptoAlgo.MD5, "md5"),
)


def _count(elf: bytes, spans: list[tuple[int, int]], needle: bytes) -> int:
    return sum(elf.count(needle, lo, hi) for lo, hi in spans)


def _marks(elf: bytes, spans: list[tuple[int, int]]) -> set[_Mark]:
    """Every signature with a needle inside some span (``bytes.find``, no copies)."""
    found = set()
    for mark, needles in _SIGS.items():
        if any(elf.find(nd, lo, hi) != -1 for nd in needles for lo, hi in spans):
            found.add(mark)

    # MD5's IV is SHA-1's first four words: count only the runs SHA-1 lacks.
    if _Mark.MD5_IV in found:
        md5 = sum(_count(elf, spans, nd) for nd in _SIGS[_Mark.MD5_IV])
        sha1 = sum(_count(elf, spans, nd) for nd in _SIGS[_Mark.SHA1_IV])
        if md5 <= sha1:
            found.discard(_Mark.MD5_IV)
    return found


def _classify(marks: set[_Mark]) -> frozenset[CryptoAlgo]:
    algos = {_DIRECT[m] for m in marks if m in _DIRECT}
    if _Mark.MD5_IV in marks:
        algos.add(CryptoAlgo.MD5)

    blake = _Mark.BLAKE2_SIGMA in marks
    for shared in _SHARED_IVS:
        if shared.iv not in marks:
            continue
        algos.add(shared.blake if blake else shared.sha)
    return frozenset(algos)


def sniff_elf(elf: bytes) -> frozenset[CryptoAlgo]:
    """Algorithms whose constants appear in the ELF image's data sections.

    A corrupt or non-ELF image yields an empty set (the section walk declines).
    """
    spans = word_section_spans(elf)
    if not spans:
        return frozenset()
    return _classify(_marks(elf, spans))


# System dirs searched after the target's RUNPATH, newest-wins by name.
_LIB_ROOTS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib")
_ORIGIN_TOKENS = (b"${ORIGIN}", b"$ORIGIN")


_LD_CACHE = "/etc/ld.so.cache"
_ABI_HEAD = 20  # e_ident + e_type + e_machine


def _abi(head: bytes) -> bytes:
    """EI_CLASS, EI_DATA and e_machine: what ld.so requires a library to share."""
    return head[4:6] + head[18:20]


def _expand(entries: Iterable[bytes], origin: bytes) -> list[str]:
    """Dirs with ``$ORIGIN`` expanded; empty entries and other ``$`` tokens skipped.

    Example: origin ``/b`` with ``$ORIGIN/lib`` -> ``["/b/lib"]``.
    """
    dirs = []
    for entry in entries:
        for token in _ORIGIN_TOKENS:
            entry = entry.replace(token, origin)
        if not entry or b"$" in entry:
            continue  # $LIB / $PLATFORM: loader-specific, unresolved here
        dirs.append(os.fsdecode(entry))
    return dirs


def _search_dirs(target: str, elf: bytes, env: Mapping[str, str]) -> list[str]:
    """Dirs ld.so tries before its cache, in its order.

    DT_RPATH, then LD_LIBRARY_PATH, then DT_RUNPATH (RPATH is ignored when
    RUNPATH is present, so at most one of the two applies).
    """
    origin = os.path.dirname(os.path.realpath(target)).encode()
    own = _expand(runpaths(elf) or (), origin)
    ld_path = _expand(os.fsencode(env.get("LD_LIBRARY_PATH", "")).split(b":"), origin)
    if runpath_kind(elf) is RunpathKind.RPATH:
        return own + ld_path
    return ld_path + own


def _loadable(path: str, abi: bytes) -> bool:
    """*path* is a readable file of the target's ABI."""
    try:
        with open(path, "rb") as f:
            head = f.read(_ABI_HEAD)
    except OSError:
        return False
    return _abi(head) == abi


def _resolve_lib(
    soname: str, dirs: list[str], cache: dict[str, list[str]], abi: bytes
) -> str | None:
    """Search dirs, then ld.so.cache, then the newest system-root match; ABI-checked."""
    for path in [os.path.join(d, soname) for d in dirs] + cache.get(soname, []):
        if _loadable(path, abi):
            return path

    hits: list[str] = []
    for root in _LIB_ROOTS:
        hits += glob.glob(f"{root}/{soname}*")
    return next((h for h in sorted(hits, reverse=True) if _loadable(h, abi)), None)


def provider_images(target: str, env: Mapping[str, str] | None = None) -> list[tuple[str, bytes]]:
    """``(path, image)`` of each shared library the target dynamically links.

    A target that calls into a dlopen'd/DT_NEEDED provider (liboqs,
    OpenSSL) usually carries none of the algorithm's tables itself; the
    provider image does (PR #571 review). Libraries resolve through the
    target in ld.so's order: RPATH, LD_LIBRARY_PATH (from *env*, default
    the process environment the target inherits), RUNPATH, ld.so.cache,
    then system dirs; libraries of another ABI are skipped, as ld.so does.
    Best-effort: unreadable entries are skipped.
    """
    try:
        with open(target, "rb") as f:
            elf = f.read()
    except OSError:
        return []

    dirs = _search_dirs(target, elf, os.environ if env is None else env)
    cache = load_cache(_LD_CACHE)
    abi = _abi(elf[:_ABI_HEAD])
    out: list[tuple[str, bytes]] = []
    for soname in needed_libs(elf) or ():
        path = _resolve_lib(soname.decode(errors="replace"), dirs, cache, abi)
        if path is None:
            continue
        try:
            with open(path, "rb") as f:
                out.append((path, f.read()))
        except OSError:
            continue
    return out


def sniff_target(target: str) -> frozenset[CryptoAlgo]:
    """``sniff_elf`` on the target plus its mapped provider images.

    The executable alone misses algorithms whose tables live in a shared
    provider it links (PR #571 review); empty if unreadable.
    """
    try:
        with open(target, "rb") as f:
            elf = f.read()
    except OSError as exc:
        log.debug("crypto sniff: cannot read %s: %s", target, exc)
        return frozenset()
    algos = sniff_elf(elf)
    for _path, image in provider_images(target):
        algos = algos | sniff_elf(image)
    return algos


def resolve_hlx(choice: str | None, algos: Iterable[CryptoAlgo]) -> str | None:
    """Concrete ``--hlx-algo``: ``auto`` -> strongest detected MD hash, else unchanged.

    Example: ``resolve_hlx("auto", {SHA1, MD5}) == "sha1"``; none found -> None.
    """
    if choice != HLX_AUTO:
        return choice
    present = set(algos)
    for algo, name in _HLX_ORDER:
        if algo in present:
            return name
    return None


def describe(algos: Iterable[CryptoAlgo]) -> str:
    """Stable, comma-joined names for the startup line, e.g. ``crc32, sha256``."""
    return ", ".join(sorted(a.value for a in algos))
