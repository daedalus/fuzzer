"""Crypto-constant sniffer: algorithm tables in a target's data sections.

Fixtures are tiny clang-built ELFs whose ``const`` arrays hold the
published constants (FIPS 180-4, RFC 1321/7539/7693, Keccak reference).
The expected sets are literals, not derived from the module under test.
"""

import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from fuzzer_tool.core import crypto_consts
from fuzzer_tool.core.crypto_consts import (
    CryptoAlgo,
    provider_images,
    resolve_hlx,
    sniff_elf,
    sniff_target,
)
from tests.support.ldcache_writer import write_cache

pytestmark = pytest.mark.skipif(shutil.which("clang") is None, reason="clang required")

A = CryptoAlgo

# C initialisers, one array per signature. *_BE arrays hold byte-swapped
# words, i.e. the table as a big-endian target would lay it out.
SHA256_K = "const uint32_t k256[8] = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 1, 2, 3, 4};"
SHA256_K_2 = "const uint32_t k256[2] = {0x428a2f98, 0x71374491};"
SHA256_IV = "const uint32_t iv256[4] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a};"
SHA512_IV = (
    "const uint64_t iv512[4] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,"
    " 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL};"
)
BLAKE2_SIGMA = (
    "const uint8_t sigma[32] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,"
    "14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3};"
)
TEA_BE = "const uint32_t delta[1] = {0xb979379e};"
CHACHA = 'const char sigma_s[17] = "expand 32-byte k";'
KECCAK = (
    "const uint64_t rc[4] = {0x0000000000000001ULL, 0x0000000000008082ULL,"
    " 0x800000000000808aULL, 0x8000000080008000ULL};"
)
AES = (
    "const uint8_t sbox[16] = {0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,"
    "0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76};"
)
CRC32 = "const uint32_t crc[4] = {0x00000000, 0x77073096, 0xee0e612c, 0x990951ba};"
MD5_IV = "const uint32_t md5iv[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};"
SHA1_IV = "const uint32_t sha1iv[5] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0};"
SHA1_IV_BE = (
    "const uint32_t sha1be[5] = {0x01234567, 0x89abcdef, 0xfedcba98, 0x76543210, 0xf0e1d2c3};"
)
# ML-DSA zetas[0..4] (FIPS 204 appendix B, q = 8380417) in the three layouts
# implementations ship: plain, Montgomery (x 2^32 mod q) in [0, q), and
# Montgomery centered (pq-crystals reference).
MLDSA_PLAIN = "const int32_t zp[5] = {1, 4808194, 3765607, 3761513, 5178923};"
MLDSA_MONT = "const int32_t zm[5] = {0, 25847, 5771523, 7861508, 237124};"
MLDSA_CENTERED = "const int32_t zc[5] = {0, 25847, -2608894, -518909, 237124};"
MLDSA_3 = "const int32_t z3[3] = {25847, -2608894, -518909};"
# ML-KEM zetas[0..8] (FIPS 203 appendix A, q = 3329): plain, Montgomery
# (x 2^16 mod q, Kyber round 2) and Montgomery centered (pq-crystals int16).
MLKEM_PLAIN = "const uint16_t kp[9] = {1, 1729, 2580, 3289, 2642, 630, 1897, 848, 1062};"
MLKEM_MONT = "const uint16_t km[9] = {2285, 2571, 2970, 1812, 1493, 1422, 287, 202, 3158};"
MLKEM_CENTERED = "const int16_t kc[9] = {-1044, -758, -359, -1517, 1493, 1422, 287, 202, -171};"
# Centered table byte-swapped: a big-endian target's layout.
MLKEM_CENTERED_BE = (
    "const uint16_t kbe[9] = {0xecfb, 0x0afd, 0x99fe, 0x13fa,"
    " 0xd505, 0x8e05, 0x1f01, 0xca00, 0x55ff};"
)
MLKEM_4 = "const int16_t k4[4] = {-758, -359, -1517, 1493};"
# SLH-DSA has no tables: parameter-set names in rodata (OpenSSL, liboqs).
SLHDSA_NAME = 'const char slh_s[18] = "SLH-DSA-SHA2-128s";'
SPHINCS_NAME = 'const char sph_s[26] = "SPHINCS+-SHAKE-256f-simple";'
SLHDSA_STEM = 'const char slh_x[7] = "SLH-DS";'
# Falcon NTT tables mod 12289 (vrfy.c GMb / iGMb, R = 2^16) and the plain
# powers 7^rev10(u); entries 0..8.
FALCON_GMB = "const uint16_t gmb[9] = {4091, 7888, 11060, 11208, 6960, 4342, 6275, 9759, 1591};"
FALCON_IGMB = "const uint16_t igmb[9] = {4091, 4401, 1081, 1229, 2530, 6014, 7947, 5329, 2579};"
FALCON_4 = "const uint16_t g4[4] = {7888, 11060, 11208, 6960};"
FALCON_NAME = 'const char fal_s[11] = "Falcon-512";'
FNDSA_PREFIX = 'const char fn_x[8] = "FN-DSA-";'  # family prefix only
# secp256k1 field prime as BE bytes (SEC 2); P-256 order as LE 64-bit limbs
# (OpenSSL BN layout, FIPS 186-4 D.1.2.3). Half a constant is not a table.
K1_P_BE = (
    "const uint8_t k1p[32] = {"
    + ",".join(["0xff"] * 27 + ["0xfe", "0xff", "0xff", "0xfc", "0x2f"])
    + "};"
)
R1_N_LE = (
    "const uint64_t r1n[4] = {0xf3b9cac2fc632551ULL, 0xbce6faada7179e84ULL,"
    " 0xffffffffffffffffULL, 0xffffffff00000000ULL};"
)
R1_N_HALF = "const uint64_t r1h[2] = {0xf3b9cac2fc632551ULL, 0xbce6faada7179e84ULL};"


def _build(tmp_path, *decls, name="t"):
    """Compile a probe whose ``main`` touches every array so none is dropped."""
    names = [d.split("[")[0].split()[-1] for d in decls]
    uses = " + ".join(f"(int)((const unsigned char *){n})[argc]" for n in names) or "0"
    src = tmp_path / f"{name}.c"
    src.write_text(
        "#include <stdint.h>\n"
        + "\n".join(f"__attribute__((used)) {d}" for d in decls)
        + f"\nint main(int argc, char **argv) {{ (void)argv; return {uses}; }}\n"
    )
    out = tmp_path / name
    subprocess.run(["clang", "-O0", "-o", str(out), str(src)], check=True)
    return str(out)


def test_detects_every_family(tmp_path):
    target = _build(tmp_path, SHA256_K, TEA_BE, CHACHA, KECCAK, AES, CRC32, MD5_IV)
    assert sniff_target(target) == {A.SHA256, A.TEA, A.CHACHA, A.KECCAK, A.AES, A.CRC32, A.MD5}


def test_sha512_iv_with_sigma_is_blake2b(tmp_path):
    assert sniff_target(_build(tmp_path, SHA512_IV, BLAKE2_SIGMA)) == {A.BLAKE2B}
    assert sniff_target(_build(tmp_path, SHA512_IV, name="u")) == {A.SHA512}


def test_sha256_iv_with_sigma_is_blake2s(tmp_path):
    assert sniff_target(_build(tmp_path, SHA256_IV, BLAKE2_SIGMA)) == {A.BLAKE2S}
    assert sniff_target(_build(tmp_path, SHA256_IV, name="u")) == {A.SHA256}


def test_sha1_iv_is_not_md5(tmp_path):
    # SHA-1's IV starts with MD5's four words; only the five-word run counts.
    assert sniff_target(_build(tmp_path, SHA1_IV)) == {A.SHA1}
    assert sniff_target(_build(tmp_path, SHA1_IV, MD5_IV, name="u")) == {A.SHA1, A.MD5}


def test_big_endian_table(tmp_path):
    assert sniff_target(_build(tmp_path, SHA1_IV_BE)) == {A.SHA1}


def test_falsify_partial_table_is_not_a_hit(tmp_path):
    """Two of SHA-256's K words is a chance-level match, not a table."""
    assert sniff_target(_build(tmp_path, SHA256_K_2)) == set()


@pytest.mark.parametrize("table", [MLDSA_PLAIN, MLDSA_MONT, MLDSA_CENTERED])
def test_detects_mldsa_zetas(tmp_path, table):
    assert sniff_target(_build(tmp_path, table)) == {A.MLDSA}


@pytest.mark.parametrize("table", [MLKEM_PLAIN, MLKEM_MONT, MLKEM_CENTERED])
def test_detects_mlkem_zetas(tmp_path, table):
    assert sniff_target(_build(tmp_path, table)) == {A.MLKEM}


def test_adversarial_mlkem_zetas_big_endian(tmp_path):
    assert sniff_target(_build(tmp_path, MLKEM_CENTERED_BE)) == {A.MLKEM}


def test_falsify_four_mlkem_zetas_are_not_a_table(tmp_path):
    """64 bits of int16 zetas: chance level, like two SHA-256 K words."""
    assert sniff_target(_build(tmp_path, MLKEM_4)) == set()


@pytest.mark.parametrize("name", [SLHDSA_NAME, SPHINCS_NAME])
def test_detects_slhdsa_names(tmp_path, name):
    assert sniff_target(_build(tmp_path, name)) == {A.SLHDSA}


def test_falsify_slhdsa_stem_is_not_a_name(tmp_path):
    assert sniff_target(_build(tmp_path, SLHDSA_STEM)) == set()


def _falcon_plain():
    rev = [int(format(u, "010b")[::-1], 2) for u in range(9)]
    vals = ", ".join(str(pow(7, r, 12289)) for r in rev)
    return f"const uint16_t gpl[9] = {{{vals}}};"


@pytest.mark.parametrize("table", [FALCON_GMB, FALCON_IGMB, _falcon_plain(), FALCON_NAME])
def test_detects_fndsa(tmp_path, table):
    assert sniff_target(_build(tmp_path, table)) == {A.FNDSA}


def test_falsify_four_falcon_entries_are_not_a_table(tmp_path):
    assert sniff_target(_build(tmp_path, FALCON_4)) == set()


def test_falsify_fndsa_family_prefix_is_not_a_name(tmp_path):
    assert sniff_target(_build(tmp_path, FNDSA_PREFIX)) == set()


def test_detects_ec_curve_constants(tmp_path):
    assert sniff_target(_build(tmp_path, K1_P_BE)) == {A.SECP256K1}
    assert sniff_target(_build(tmp_path, R1_N_LE, name="u")) == {A.P256}


def test_falsify_half_curve_order_is_not_a_hit(tmp_path):
    assert sniff_target(_build(tmp_path, R1_N_HALF)) == set()


def test_falsify_three_mldsa_zetas_are_not_a_table(tmp_path):
    assert sniff_target(_build(tmp_path, MLDSA_3)) == set()


def test_falsify_plain_binary_is_empty(tmp_path):
    assert sniff_target(_build(tmp_path)) == set()


@pytest.mark.parametrize(
    "mangle",
    [
        lambda b: b[:40],  # truncated header
        lambda b: b[:40] + (2**63).to_bytes(8, "little") + b[48:],  # e_shoff past EOF
        lambda b: b[:60] + b"\xff\xff" + b[62:],  # e_shnum huge
        lambda b: b"MZ" + b[2:],  # not ELF
    ],
)
def test_adversarial_corrupt_headers(tmp_path, mangle):
    with open(_build(tmp_path, SHA256_K), "rb") as f:
        elf = f.read()
    assert sniff_elf(mangle(elf)) == frozenset()


def test_adversarial_table_straddling_section_end(tmp_path):
    """Table bytes split across the file's end are not a match."""
    with open(_build(tmp_path, SHA256_K), "rb") as f:
        elf = f.read()
    k = (0x428A2F98).to_bytes(4, "little")
    cut = elf.find(k) + 6
    assert sniff_elf(elf[:cut]) == frozenset()


def _linked(tmp_path, decl: str, rpath: str = "$ORIGIN/lib") -> tuple[str, str]:
    """(target, lib): target holds no table, links ``libprov.so`` via RUNPATH."""
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    lib_src = tmp_path / "prov.c"
    lib_src.write_text(
        f"#include <stdint.h>\n__attribute__((used)) {decl}\nint prov(void) {{ return 0; }}\n"
    )
    lib = lib_dir / "libprov.so"
    subprocess.run(
        ["clang", "-shared", "-fPIC", "-Wl,-soname,libprov.so", "-o", str(lib), str(lib_src)],
        check=True,
    )
    src = tmp_path / "main.c"
    src.write_text("int prov(void);\nint main(void) { return prov(); }\n")
    target = tmp_path / "main"
    subprocess.run(
        ["clang", "-o", str(target), str(src), f"-L{lib_dir}", "-lprov",
         f"-Wl,--enable-new-dtags,-rpath,{rpath}"],
        check=True,
    )  # fmt: skip
    return str(target), str(lib)


def test_regression_provider_found_via_runpath(tmp_path):
    """$ORIGIN RUNPATH libs were missed: only system dirs were searched."""
    target, lib = _linked(tmp_path, AES)

    assert sniff_elf(Path(target).read_bytes()) == frozenset()
    assert A.AES in sniff_target(target)
    assert lib in [path for path, _ in provider_images(target)]


def test_falsify_missing_runpath_lib_is_skipped(tmp_path):
    target, lib = _linked(tmp_path, AES)
    os.remove(lib)

    assert lib not in [path for path, _ in provider_images(target)]
    assert A.AES not in sniff_target(target)


def test_adversarial_unresolved_runpath_token_is_skipped(tmp_path):
    """``$LIB``/``$PLATFORM`` are loader-specific: skip, never glob them."""
    target, lib = _linked(tmp_path, AES, rpath="$PLATFORM/x:$ORIGIN/lib")

    assert lib in [path for path, _ in provider_images(target)]


def test_missing_target_is_empty(tmp_path):
    assert sniff_target(str(tmp_path / "absent")) == frozenset()


# ── --hlx-algo auto ─────────────────────────────────────────────────────


def test_resolve_hlx_prefers_strongest():
    assert resolve_hlx("auto", {A.MD5, A.SHA1}) == "sha1"
    assert resolve_hlx("auto", {A.SHA256, A.MD5}) == "sha256"
    assert resolve_hlx("auto", {A.CRC32}) is None
    assert resolve_hlx("md5", {A.SHA256}) == "md5"  # explicit choice wins
    assert resolve_hlx(None, {A.SHA256}) is None  # off stays off


def test_fuzzer_arms_hash_len_ext_from_target(tmp_path, capsys):
    from fuzzer_tool.core.operator_registry import REGISTRY
    from fuzzer_tool.services.fuzzer import Fuzzer

    target = _build(tmp_path, SHA256_K, CRC32)
    with patch("os.access", return_value=True):
        f = Fuzzer(
            target=target,
            corpus_dir=str(tmp_path / "corpus"),
            crashes_dir=str(tmp_path / "crashes"),
            max_len=4096,
            timeout=1,
            hlx_algo="auto",
            cmplog=False,  # no FIFO left in ~/.cache
        )
    assert f.crypto_algos == {A.SHA256, A.CRC32}
    assert f.hlx_algo == "sha256"
    assert "hash_len_ext" in REGISTRY.available(f, b"x" * 64)
    assert capsys.readouterr().out.count("Crypto constants:") == 1


def test_fuzzer_auto_without_hash_stays_off(tmp_path):
    from fuzzer_tool.services.fuzzer import Fuzzer

    target = _build(tmp_path, CRC32)
    with patch("os.access", return_value=True):
        f = Fuzzer(
            target=target,
            corpus_dir=str(tmp_path / "corpus"),
            crashes_dir=str(tmp_path / "crashes"),
            max_len=4096,
            timeout=1,
            hlx_algo="auto",
            cmplog=False,  # no FIFO left in ~/.cache
        )
    assert f.hlx_algo is None


def test_fuzzer_arms_mldsa_sig_mutate_from_target(tmp_path):
    from fuzzer_tool.services.fuzzer import Fuzzer

    targets = {"mldsa": _build(tmp_path, MLDSA_CENTERED), "crc": _build(tmp_path, CRC32, name="u")}
    live = {}
    for key, target in targets.items():
        with patch("os.access", return_value=True):
            f = Fuzzer(
                target=target,
                corpus_dir=str(tmp_path / key / "corpus"),
                crashes_dir=str(tmp_path / key / "crashes"),
                max_len=8192,
                timeout=1,
                cmplog=False,  # no FIFO left in ~/.cache
            )
        live[key] = getattr(f, "_live_formats", set())
    assert "mldsa_sig_mutate" in live["mldsa"]
    assert "mldsa_sig_mutate" not in live["crc"]


# ---- loader search order: RPATH, LD_LIBRARY_PATH, RUNPATH, ld.so.cache, dirs ----

_EM_OFFSET = 18  # e_machine
_EM_AARCH64 = 183


def _prov(d: Path) -> str:
    """``d/libprov.so`` (soname libprov.so)."""
    d.mkdir(parents=True, exist_ok=True)
    src = d / "prov.c"
    src.write_text("int prov(void) { return 0; }\n")
    lib = d / "libprov.so"
    subprocess.run(
        ["clang", "-shared", "-fPIC", "-Wl,-soname,libprov.so", "-o", str(lib), str(src)],
        check=True,
    )
    return str(lib)


def _main(tmp_path, link_dir: str, *ldflags: str) -> str:
    """Target linking libprov.so from *link_dir*, with extra *ldflags*."""
    src = tmp_path / "main.c"
    src.write_text("int prov(void);\nint main(void) { return prov(); }\n")
    target = tmp_path / "main"
    subprocess.run(
        ["clang", "-o", str(target), str(src), f"-L{link_dir}", "-lprov", *ldflags], check=True
    )
    return str(target)


def _paths(target: str, **env: str) -> list[str]:
    """Resolved libprov.so paths (libc also resolves; it is not under test)."""
    return [path for path, _ in provider_images(target, env) if path.endswith("/libprov.so")]


@pytest.fixture
def no_cache(tmp_path, monkeypatch):
    """System ld.so.cache replaced by an empty one."""
    cache = tmp_path / "empty.cache"
    cache.write_bytes(write_cache([]))
    monkeypatch.setattr(crypto_consts, "_LD_CACHE", str(cache))


def test_provider_found_via_ld_library_path(tmp_path, no_cache):
    lib = _prov(tmp_path / "env")
    target = _main(tmp_path, str(tmp_path / "env"))

    assert _paths(target, LD_LIBRARY_PATH=f"/nonexistent::{tmp_path / 'env'}") == [lib]
    assert _paths(target) == []  # falsification: no env, no rpath, no cache entry


def test_ld_library_path_defaults_to_process_env(tmp_path, no_cache, monkeypatch):
    lib = _prov(tmp_path / "env")
    target = _main(tmp_path, str(tmp_path / "env"))
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "env"))

    assert lib in [path for path, _ in provider_images(target)]


def test_ld_library_path_origin_expands(tmp_path, no_cache):
    lib = _prov(tmp_path / "env")
    target = _main(tmp_path, str(tmp_path / "env"))

    assert _paths(target, LD_LIBRARY_PATH="$ORIGIN/env") == [lib]


def test_ld_library_path_precedes_runpath(tmp_path, no_cache):
    _prov(tmp_path / "rp")
    lib = _prov(tmp_path / "env")
    target = _main(
        tmp_path, str(tmp_path / "rp"), f"-Wl,--enable-new-dtags,-rpath,{tmp_path / 'rp'}"
    )

    assert _paths(target, LD_LIBRARY_PATH=str(tmp_path / "env")) == [lib]


def test_rpath_precedes_ld_library_path(tmp_path, no_cache):
    lib = _prov(tmp_path / "rp")
    _prov(tmp_path / "env")
    target = _main(
        tmp_path, str(tmp_path / "rp"), f"-Wl,--disable-new-dtags,-rpath,{tmp_path / 'rp'}"
    )

    assert _paths(target, LD_LIBRARY_PATH=str(tmp_path / "env")) == [lib]


def test_provider_found_via_ld_cache(tmp_path, monkeypatch):
    lib = _prov(tmp_path / "cached")
    target = _main(tmp_path, str(tmp_path / "cached"))
    cache = tmp_path / "ld.so.cache"
    cache.write_bytes(write_cache([(b"libprov.so", lib.encode())]))
    monkeypatch.setattr(crypto_consts, "_LD_CACHE", str(cache))

    assert _paths(target) == [lib]

    cache.write_bytes(write_cache([(b"libother.so", lib.encode())]))
    assert _paths(target) == []  # falsification: soname not cached


def test_adversarial_wrong_abi_library_is_skipped(tmp_path, no_cache):
    """ld.so skips a same-named library of another machine; so must we."""
    lib = _prov(tmp_path / "rp")
    foreign = Path(_prov(tmp_path / "env"))
    data = bytearray(foreign.read_bytes())
    data[_EM_OFFSET : _EM_OFFSET + 2] = _EM_AARCH64.to_bytes(2, "little")
    foreign.write_bytes(bytes(data))
    target = _main(
        tmp_path, str(tmp_path / "rp"), f"-Wl,--enable-new-dtags,-rpath,{tmp_path / 'rp'}"
    )

    assert _paths(target, LD_LIBRARY_PATH=str(tmp_path / "env")) == [lib]


def test_adversarial_cached_path_missing_falls_through(tmp_path, monkeypatch):
    target = _main(tmp_path, str(Path(_prov(tmp_path / "gone")).parent))
    cache = tmp_path / "ld.so.cache"
    cache.write_bytes(write_cache([(b"libprov.so", str(tmp_path / "nowhere.so").encode())]))
    monkeypatch.setattr(crypto_consts, "_LD_CACHE", str(cache))

    assert _paths(target) == []
