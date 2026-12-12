"""RSA key (PKCS#1 DER) and PKCS#1 v1.5 padding mutators.

Fixtures are encoded here from RFC 8017 (A.1.1/A.1.2 key syntax, 9.2
EMSA-PKCS1-v1_5, 7.2 RSAES-PKCS1-v1_5), not with the module under test.
"""

import pytest

from fuzzer_tool.core.mutations.rsa import (
    rsa_key_mutate,
    rsa_pad_mutate,
    sniff_pkcs1_pad,
    sniff_rsa_key,
)
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

MAX_LEN = 8192


def _len(n: int) -> bytes:
    if n < 0x80:
        return bytes((n,))
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes((0x80 | len(raw),)) + raw


def _tlv(tag: int, body: bytes) -> bytes:
    return bytes((tag,)) + _len(len(body)) + body


def _int(v: int) -> bytes:
    """DER INTEGER, two's complement, minimal."""
    width = max(1, ((v if v >= 0 else ~v).bit_length() + 8) // 8)
    return _tlv(0x02, v.to_bytes(width, "big", signed=True))


def _ints(blob: bytes) -> list[int]:
    """INTEGER values of a DER SEQUENCE of INTEGERs."""
    i = 1
    i += 1 + (blob[i] & 0x7F) if blob[i] & 0x80 else 1
    out = []
    while i < len(blob):
        assert blob[i] == 0x02
        ln, hdr = blob[i + 1], 2
        if ln & 0x80:
            k = ln & 0x7F
            ln, hdr = int.from_bytes(blob[i + 2 : i + 2 + k], "big"), 2 + k
        out.append(int.from_bytes(blob[i + hdr : i + hdr + ln], "big", signed=True))
        i += hdr + ln
    return out


N = (1 << 1023) | 0xB5  # odd, 1024-bit
E = 65537
PRIV = [0, N, E, 0xD00D << 900, 0xAB << 504, 0xCD << 504, 0x11 << 500, 0x22 << 500, 0x33 << 500]
PUB = _tlv(0x30, _int(N) + _int(E))
PRIV_DER = _tlv(0x30, b"".join(_int(v) for v in PRIV))
HDR, TAIL = b"key:", b":end"


def _n_cands(n):
    b = n.bit_length()
    return [
        x for x in dict.fromkeys((0, 1, -1, n - 1, n + 1, n ^ (1 << (b - 1)), 2 * n, 15)) if x != n
    ]


def _e_cands(n, e):
    raw = (0, 1, 2, 3, -1, 65537, n, n + 2, (1 << 64) + 1)
    return [x for x in dict.fromkeys(raw) if x != e]


def _other_cands(n, v):
    return [x for x in dict.fromkeys((0, 1, -1, v - 1, v + 1, n)) if x != v]


# ── key sniffer ───────────────────────────────────────────────────────


def test_sniffs_public_and_private_keys():
    assert sniff_rsa_key(HDR + PUB + TAIL)
    assert sniff_rsa_key(HDR + PRIV_DER + TAIL)


@pytest.mark.parametrize(
    "blob",
    [
        _tlv(0x30, _int(N - 1) + _int(E)),  # even modulus
        _tlv(0x30, _int((1 << 255) | 1) + _int(E)),  # 256-bit: below 512
        _tlv(0x30, _int(N) + _int(4)),  # even e
        _tlv(0x30, _int(N) + _int(E) + _int(1)),  # 3 INTEGERs
        _tlv(0x30, _int(1) + b"".join(_int(v) for v in PRIV[1:])),  # version 1
        PUB[:-1],
        bytes(512),
    ],
)
def test_falsify_key_sniffer(blob):
    assert not sniff_rsa_key(blob)


def test_adversarial_key_sniffer_lying_lengths():
    lie = bytearray(PUB)
    lie[2] = 0xFF  # outer long-form length byte claims more than present
    assert not sniff_rsa_key(bytes(lie))
    assert not sniff_rsa_key(b"\x30\x84\xff\xff\xff\xff\x02")


def test_adversarial_key_probe_cap():
    """Prefilter survivors past the cap are not parsed: bounded per-call cost."""
    from fuzzer_tool.core.mutations.rsa import _MAX_KEY_PROBES

    decoy = b"\x30\x45\x02\x40"  # passes the prefilter, fails the parse
    assert sniff_rsa_key(decoy * (_MAX_KEY_PROBES - 1) + PUB)
    assert not sniff_rsa_key(decoy * _MAX_KEY_PROBES + PUB)


# ── rsa_key_mutate ────────────────────────────────────────────────────


@pytest.mark.parametrize("field", [0, 1])
def test_public_key_every_candidate(field):
    data = HDR + PUB + TAIL
    cands = _n_cands(N) if field == 0 else _e_cands(N, E)
    for idx, want in enumerate(cands):
        out = rsa_key_mutate(data, ScriptedRng(choice_idxs=[0, idx], randints=[field]), MAX_LEN)

        assert out.startswith(HDR) and out.endswith(TAIL)
        expect = [want, E] if field == 0 else [N, want]
        assert _ints(out[len(HDR) : -len(TAIL)]) == expect


def test_private_key_version_and_crt_fields():
    for field, cands in ((0, [1, 2, -1]), (8, _other_cands(N, PRIV[8]))):
        for idx, want in enumerate(cands):
            rng = ScriptedRng(choice_idxs=[0, idx], randints=[field])
            out = rsa_key_mutate(PRIV_DER, rng, MAX_LEN)

            expect = list(PRIV)
            expect[field] = want
            assert _ints(out) == expect


def test_untouched_integers_keep_bytes():
    """A BER-padded e (00 01 00 01) survives an edit of n."""
    padded_e = b"\x02\x04\x00\x01\x00\x01"
    blob = _tlv(0x30, _int(N) + padded_e)
    out = rsa_key_mutate(blob, ScriptedRng(choice_idxs=[0, 0], randints=[0]), MAX_LEN)
    assert out.endswith(padded_e)


def test_adversarial_key_declines():
    assert rsa_key_mutate(bytes(300), ScriptedRng(), MAX_LEN) is None
    script = {"choice_idxs": [0, _n_cands(N).index(2 * N)], "randints": [0]}
    assert rsa_key_mutate(PUB, ScriptedRng(**script), len(PUB)) is not None  # 2n: same width
    assert rsa_key_mutate(PUB, ScriptedRng(**script), len(PUB) - 1) is None


# ── PKCS#1 v1.5 padding ───────────────────────────────────────────────

SHA256 = bytes.fromhex("608648016503040201")
SHA1 = bytes.fromhex("2b0e03021a")
MD5 = bytes.fromhex("2a864886f70d0205")
# Module order: md5, sha1, sha224, sha256, sha384, sha512.
OIDS = [MD5, SHA1, bytes.fromhex("608648016503040204"), SHA256]
OIDS += [bytes.fromhex("608648016503040202"), bytes.fromhex("608648016503040203")]


def _di(oid=SHA256, null=True, digest=bytes(range(32))):
    alg = _tlv(0x06, oid) + (b"\x05\x00" if null else b"")
    return _tlv(0x30, _tlv(0x30, alg) + _tlv(0x04, digest))


K = 128  # 1024-bit modulus


def _em1(di=None, k=K):
    di = di or _di()
    return b"\x00\x01" + b"\xff" * (k - 3 - len(di)) + b"\x00" + di


def _em2(msg=b"session-key-0123", k=K):
    ps = bytes((i % 255) + 1 for i in range(k - 3 - len(msg)))
    return b"\x00\x02" + ps + b"\x00" + msg


# Mode indices, module order.
BT, PS_RESIZE, PS_BYTE, SEP_DROP, OID_SWAP, NULL_TOGGLE, DIGEST_TRUNC = range(7)


def test_sniffs_type1_anywhere_and_type2_at_start():
    assert sniff_pkcs1_pad(HDR + _em1() + TAIL)
    assert sniff_pkcs1_pad(_em2())


@pytest.mark.parametrize(
    "blob",
    [
        b"\x00\x01" + b"\xff" * 7 + b"\x00" + _di(),  # PS < 8
        HDR + _em2(),  # type 2 not at offset 0
        b"\x00\x02" + b"\x01" * 7 + b"\x00msg",
        bytes(256),
    ],
)
def test_falsify_pad_sniffer(blob):
    assert not sniff_pkcs1_pad(blob)


def _pad(data, mode, choices=(), ints=()):
    return rsa_pad_mutate(
        data, ScriptedRng(choice_idxs=[0, mode, *choices], randints=list(ints)), MAX_LEN
    )


def test_block_type_swap():
    em = _em1()
    for idx, bt in enumerate((0x00, 0x02, 0xFF)):  # current 0x01 skipped
        assert _pad(em, BT, [idx]) == em[:1] + bytes((bt,)) + em[2:]


def test_ps_resize_moves_padding_behind_digest_info():
    """Bleichenbacher 2006 shape: short PS, garbage after DigestInfo, same length."""
    em = _em1() + TAIL
    di = _di()
    ps_len = K - 3 - len(di)
    for idx, new in enumerate((0, 1, 7, 8)):
        out = _pad(em, PS_RESIZE, [idx])
        cut = ps_len - new
        assert out == b"\x00\x01" + b"\xff" * new + b"\x00" + di + bytes(cut) + TAIL
        assert len(out) == len(em)


def test_ps_byte_and_separator():
    em = _em1()
    out = _pad(em, PS_BYTE, [0], [5])
    assert out[2 + 5] == 0x00 and out[:7] + out[8:] == em[:7] + em[8:]
    out = _pad(em, PS_BYTE, [1], [5])
    assert out[2 + 5] == 0xFE

    sep = em.index(b"\x00", 2)
    assert _pad(em, SEP_DROP) == em[:sep] + b"\xff" + em[sep + 1 :]


def test_digest_info_edits_keep_em_length():
    em = _em1()
    swapped = _pad(em, OID_SWAP, [OIDS.index(SHA1)])  # sha256 (after sha1) skipped
    no_null = _pad(em, NULL_TOGGLE)
    trunc = _pad(em, DIGEST_TRUNC)

    assert swapped == _em1(_di(oid=SHA1))
    assert no_null == _em1(_di(null=False))
    assert trunc == _em1(_di(digest=bytes(range(31))))
    assert len(swapped) == len(no_null) == len(trunc) == K


def test_type2_edits():
    em = _em2()
    assert _pad(em, BT, [1]) == b"\x00\x01" + em[2:]  # 0x00, 0x01, 0xff without 0x02
    out = _pad(em, PS_BYTE, [0], [3])
    assert out[5] == 0x00


def test_adversarial_pad_declines():
    assert rsa_pad_mutate(bytes(200), ScriptedRng(), MAX_LEN) is None
    # No DigestInfo after the separator: DigestInfo modes decline.
    assert _pad(_em2(), OID_SWAP) is None
    # PS of 8: a 1-byte shorter OID fits; an equal-length one keeps the size.
    tight = _em1(k=len(_di()) + 11)
    assert _pad(tight, OID_SWAP, [OIDS.index(MD5)]) is not None
    sha512_long = _pad(tight, OID_SWAP, [len(OIDS) - 2])  # sha512 same length as sha256
    assert sha512_long is not None and len(sha512_long) == len(tight)


def test_adversarial_digest_info_growth_beyond_ps_declines():
    """Adding NULL needs 2 PS bytes; a PS of 1 (non-canonical) cannot give them."""
    di = _di(null=False)
    em = b"\x00\x01" + b"\xff" * 8 + b"\x00" + di
    shrunk = _pad(em, PS_RESIZE, [1])  # PS := 1
    # Direct: the DigestInfo mode must decline, not lean on a sniff fallback
    # (the `or not sniff` arm passed vacuously, PR #569 review).
    assert _pad(shrunk, NULL_TOGGLE) is None


def test_real_rng_never_raises():
    data = HDR + PUB + PRIV_DER + _em1() + TAIL
    rng = RandPool(seed=9)
    for _ in range(64):
        for out in (rsa_key_mutate(data, rng, MAX_LEN), rsa_pad_mutate(data, rng, MAX_LEN)):
            assert out is None or len(out) <= MAX_LEN


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_with_sniffers():
    for op, hit, miss in (
        ("rsa_key_mutate", PUB, _tlv(0x30, _int(N - 1) + _int(E))),
        ("rsa_pad_mutate", _em1(), b"\x00\x01" + b"\xff" * 7 + b"\x00"),
    ):
        assert REGISTRY.category_of(op) == "format"
        assert format_gate_matches(op, hit) is True
        assert format_gate_matches(op, miss) is False
