"""Operators for the non-DER surfaces of targets/openssl_read.c.

Inputs are built here with independent encoders, so expected bytes never
come from the code under test.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import pytest

from fuzzer_tool.core.mutations import (
    der_stream,
    oid_sibling,
    ossl_conf,
    ossl_surface,
    pem_armor,
    tls_record,
)
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

_MAX = 4096
_TARGET = Path(__file__).resolve().parent.parent / "targets" / "openssl_read.c"


def _tlv(tag: int, value: bytes) -> bytes:
    n = len(value)
    if n < 0x80:
        return bytes((tag, n)) + value
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes((tag, 0x80 | len(raw))) + raw + value


def _mode(module, name: str, table: str = "MODES") -> int:
    return [m.__name__ for m in getattr(module, table)].index(name)


# ── oid_sibling_mutate ───────────────────────────────────────────────────

_SHA256 = bytes.fromhex("608648016503040201")
_SHA512 = bytes.fromhex("608648016503040203")


def test_oid_sibling_swaps_digest_inside_octet_string():
    wrap = lambda oid: _tlv(0x30, _tlv(0x04, _tlv(0x30, _tlv(0x06, oid))))  # noqa: E731
    # Siblings of sha256 (arc 1) are 2, 3, ...: index 1 is sha512.
    rng = ScriptedRng(choice_idxs=[0, 1])
    assert oid_sibling.oid_sibling_mutate(wrap(_SHA256), rng, _MAX) == wrap(_SHA512)


def test_oid_sibling_picks_among_all_sites():
    cn, sn = _tlv(0x06, b"\x55\x04\x03"), _tlv(0x06, b"\x55\x04\x04")
    rng = ScriptedRng(choice_idxs=[1, 0])
    assert oid_sibling.oid_sibling_mutate(cn + cn, rng, _MAX) == cn + sn


# Falsification: an OID of no family, and a family prefix without its header.
@pytest.mark.parametrize("data", [_tlv(0x06, b"\x2a\x03\x04"), _SHA256, b""])
def test_oid_sibling_declines_unknown(data):
    assert not oid_sibling.sniff_oid(data)
    assert oid_sibling.oid_sibling_mutate(data, ScriptedRng(), _MAX) is None


def test_oid_families_have_siblings():
    for prefix, arcs in oid_sibling.FAMILIES.items():
        assert len(set(arcs)) == len(arcs) >= 2, prefix.hex()
        assert all(0 < a < 0x80 for a in arcs), prefix.hex()


# ── der_stream_mutate ────────────────────────────────────────────────────


def _cert(cn: bytes, issuer: bytes, serial: int = 1) -> bytes:
    name = lambda s: _tlv(0x30, _tlv(0x0C, s))  # noqa: E731
    alg = _tlv(0x30, _tlv(0x06, b"\x2a\x03"))
    fields = (
        _tlv(0xA0, _tlv(0x02, b"\x02")),
        _tlv(0x02, bytes((serial,))),
        alg,
        name(issuer),
        _tlv(0x30, _tlv(0x17, b"250101000000Z") * 2),
        name(cn),
        _tlv(0x30, alg + _tlv(0x03, b"\x00" + cn)),
    )
    return _tlv(0x30, _tlv(0x30, b"".join(fields)) + alg + _tlv(0x03, b"\x00"))


_LEAF, _ROOT = _cert(b"leaf", b"nobody"), _cert(b"a longer root name", b"root")
_KEY = _tlv(0x30, _tlv(0x02, b"\x00") + _tlv(0x04, b"key"))


def test_stream_swap():
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_swap")], randints=[0, 2])
    out = der_stream.der_stream_mutate(_LEAF + _ROOT + _KEY, rng, _MAX)
    assert out == _KEY + _ROOT + _LEAF


def test_stream_dup():
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_dup")], randints=[1, 0])
    assert der_stream.der_stream_mutate(_LEAF + _ROOT, rng, _MAX) == _ROOT + _LEAF + _ROOT


def test_stream_drop_keeps_trailing_bytes():
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_drop")], randints=[0])
    assert der_stream.der_stream_mutate(_LEAF + _ROOT + b"\x30", rng, _MAX) == _ROOT + b"\x30"


def test_stream_graft_makes_donor_the_issuer():
    graft = der_stream.GRAFTS.index((der_stream.ISSUER, der_stream.SUBJECT))
    # Receiver = cert 0, donor = the other one; the key is no candidate.
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_graft"), graft], randints=[0, 1])
    out = der_stream.der_stream_mutate(_LEAF + _KEY + _ROOT, rng, _MAX)
    assert out == _cert(b"leaf", b"a longer root name") + _KEY + _ROOT


@pytest.mark.parametrize("graft", range(len(der_stream.GRAFTS)))
def test_regression_graft_reaches_the_spki(graft):
    """The field slice stopped at the subject: a key graft raised IndexError."""
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_graft"), graft], randints=[0, 1])
    root = _cert(b"r", b"root", serial=2).replace(b"250101", b"260101")
    out = der_stream.der_stream_mutate(_LEAF + root, rng, _MAX)
    assert out is not None and out.endswith(root) and out != _LEAF + root


# Falsification: one object is not a stream; without a second certificate the
# graft has no donor and swaps instead.
def test_stream_declines():
    assert not der_stream.sniff_der_stream(_LEAF)
    assert der_stream.der_stream_mutate(_LEAF, ScriptedRng(), _MAX) is None
    rng = ScriptedRng(choice_idxs=[_mode(der_stream, "_graft")], randints=[0, 1])
    assert der_stream.der_stream_mutate(_LEAF + _KEY, rng, _MAX) == _KEY + _LEAF


# ── pem_armor_mutate ─────────────────────────────────────────────────────


def _pem(label: bytes, der: bytes, end: bytes | None = None, header: bytes = b"") -> bytes:
    b64 = base64.b64encode(der)
    lines = b"".join(b64[i : i + 64] + b"\n" for i in range(0, len(b64), 64))
    tail = b"-----END " + (label if end is None else end) + b"-----"
    return b"-----BEGIN " + label + b"-----\n" + header + lines + tail


def test_pem_body_edits_the_der():
    der = _tlv(0x30, _tlv(0x06, _SHA256))
    op = [f.__name__ for f in pem_armor._DER_OPS].index("oid_sibling_mutate")
    rng = ScriptedRng(choice_idxs=[0, _mode(pem_armor, "_body"), 0, 1], randints=[op])
    out = pem_armor.pem_armor_mutate(b"x\n" + _pem(b"CMS", der) + b"\ny", rng, _MAX)
    assert out == b"x\n" + _pem(b"CMS", _tlv(0x30, _tlv(0x06, _SHA512))) + b"\ny"


def test_pem_label_and_end_label():
    crl = pem_armor.LABELS.index(b"X509 CRL")
    src = _pem(b"CERTIFICATE", _LEAF)
    rng = ScriptedRng(choice_idxs=[0, _mode(pem_armor, "_label"), crl])
    assert pem_armor.pem_armor_mutate(src, rng, _MAX) == _pem(b"X509 CRL", _LEAF)
    rng = ScriptedRng(choice_idxs=[0, _mode(pem_armor, "_end_label"), crl])
    assert pem_armor.pem_armor_mutate(src, rng, _MAX) == _pem(b"CERTIFICATE", _LEAF, b"X509 CRL")


def test_pem_header_added_and_removed():
    enc = b"Proc-Type: 4,ENCRYPTED\n"
    src, dst = _pem(b"PRIVATE KEY", _KEY), _pem(b"PRIVATE KEY", _KEY, header=enc + b"\n")
    at = _mode(pem_armor, "_header")
    rng = ScriptedRng(choice_idxs=[0, at, pem_armor.HEADERS.index(enc)])
    assert pem_armor.pem_armor_mutate(src, rng, _MAX) == dst
    rng = ScriptedRng(choice_idxs=[0, at, pem_armor.HEADERS.index(b"")])
    assert pem_armor.pem_armor_mutate(dst, rng, _MAX) == src


def test_pem_second_block_dropped():
    a, b = _pem(b"CERTIFICATE", _LEAF), _pem(b"PRIVATE KEY", _KEY)
    rng = ScriptedRng(choice_idxs=[1, _mode(pem_armor, "_drop")])
    assert pem_armor.pem_armor_mutate(a + b"\n" + b, rng, _MAX) == a + b"\n"


# Falsification: ciphertext has no DER to edit; half a block is no block.
def test_pem_declines():
    src = _pem(b"PRIVATE KEY", b"\x99" * 32)
    rng = ScriptedRng(choice_idxs=[0, _mode(pem_armor, "_body")], randints=[0])
    assert pem_armor.pem_armor_mutate(src, rng, _MAX) is None
    assert not pem_armor.sniff_pem(src[:-20])
    assert pem_armor.pem_armor_mutate(src[:-20], ScriptedRng(), _MAX) is None


# ── ossl_conf_mutate ─────────────────────────────────────────────────────

_CONF = b"[ext]\nkeyUsage = nope\nfoo = SEQUENCE:ext\n"


def test_conf_value_matches_the_name():
    name = b"basicConstraints"
    rng = ScriptedRng(choice_idxs=[0, _mode(ossl_conf, "_value"), 0])
    out = ossl_conf.ossl_conf_mutate(b"[e]\n" + name + b" = CA:FALSE\n", rng, _MAX)
    assert out == b"[e]\n" + name + b" = " + ossl_conf.EXT_VALUES[name][0] + b"\n"


def test_conf_unknown_name_becomes_a_known_pair():
    names = list(ossl_conf.EXT_VALUES)
    at = names.index(b"tlsfeature")
    rng = ScriptedRng(choice_idxs=[1, _mode(ossl_conf, "_value"), at, 0])
    out = ossl_conf.ossl_conf_mutate(_CONF, rng, _MAX)
    assert out == b"[ext]\nkeyUsage = nope\ntlsfeature = " + (
        ossl_conf.EXT_VALUES[b"tlsfeature"][0] + b"\n"
    )


def test_conf_critical_toggles_back():
    at = _mode(ossl_conf, "_critical")
    out = ossl_conf.ossl_conf_mutate(_CONF, ScriptedRng(choice_idxs=[0, at]), _MAX)
    assert out == _CONF.replace(b"nope", b"critical,nope")
    assert ossl_conf.ossl_conf_mutate(out, ScriptedRng(choice_idxs=[0, at]), _MAX) == _CONF


def test_conf_section_ref_needs_a_section():
    rng = ScriptedRng(choice_idxs=[0, _mode(ossl_conf, "_section_ref"), 1, 0])
    out = ossl_conf.ossl_conf_mutate(_CONF, rng, _MAX)
    assert out == _CONF.replace(b"nope", b"SEQUENCE:ext")
    rng = ScriptedRng(choice_idxs=[0, _mode(ossl_conf, "_section_ref")])
    assert ossl_conf.ossl_conf_mutate(b"keyUsage = x", rng, _MAX) is None


def test_conf_directive_goes_above_the_line():
    at = ossl_conf.DIRECTIVES.index(b"[default]")
    rng = ScriptedRng(choice_idxs=[1, _mode(ossl_conf, "_directive"), at])
    out = ossl_conf.ossl_conf_mutate(_CONF, rng, _MAX)
    assert out == b"[ext]\nkeyUsage = nope\n[default]\nfoo = SEQUENCE:ext\n"


# Falsification: an ordinary ini file is not an X.509v3 config.
def test_conf_sniffer():
    assert ossl_conf.sniff_ossl_conf(_CONF)
    assert not ossl_conf.sniff_ossl_conf(b"[core]\nbare = false\n")
    assert not ossl_conf.sniff_ossl_conf(b"see keyUsage in RFC 5280")


def test_conf_sniffer_scans_a_bounded_text_head():
    assert not ossl_conf.sniff_ossl_conf(b"\x00\n" + _CONF)  # target routes it as binary
    assert not ossl_conf.sniff_ossl_conf(b"#\n" * ossl_conf._SNIFF_WINDOW + _CONF)


# ── tls_record_mutate ────────────────────────────────────────────────────

_RANDOM = bytes(range(32))
_SNI = (0, b"\x00\x04\x00\x00\x01a")
_EMS = (23, b"")


def _v(data: bytes, width: int) -> bytes:
    return len(data).to_bytes(width, "big") + data


def _hello(exts, ciphers=b"\x13\x01", sid=b"", ver=b"\x03\x03", dtls=False, kind=1) -> bytes:
    """One record holding one ClientHello (kind 1) or ServerHello (kind 2)."""
    msg = ver + _RANDOM + _v(sid, 1)
    if dtls:
        msg += _v(b"", 1)
    msg += _v(ciphers, 2) + _v(b"\x00", 1) if kind == 1 else ciphers + b"\x00"
    if exts:
        msg += _v(b"".join(t.to_bytes(2, "big") + _v(d, 2) for t, d in exts), 2)
    frag = bytes(5) + len(msg).to_bytes(3, "big") if dtls else b""
    body = bytes((kind,)) + len(msg).to_bytes(3, "big") + frag + msg
    head = b"\x16\xfe\xfd" + bytes(8) if dtls else b"\x16\x03\x01"
    return head + _v(body, 2)


def _tls(name: str, *idxs: int, ints=()) -> ScriptedRng:
    """Script: record 0, the hello mode, then the edit's own draws."""
    first = [_mode(tls_record, "_hello"), _mode(tls_record, name, "HELLO_MODES")]
    return ScriptedRng(choice_idxs=[*first, *idxs], randints=[0, *ints])


_FLAVOURS = pytest.mark.parametrize("dtls", [False, True], ids=["tls", "dtls"])
_KINDS = pytest.mark.parametrize("kind", [1, 2], ids=["client", "server"])


@_FLAVOURS
@_KINDS
def test_tls_ext_insert_repairs_every_length(dtls, kind):
    kw = {"dtls": dtls and kind == 1, "kind": kind}
    new = tls_record.EXTENSIONS[-1]
    rng = _tls("_ext_put", len(tls_record.EXTENSIONS) - 1, ints=[1])
    out = tls_record.tls_record_mutate(_hello([_SNI, _EMS], **kw), rng, _MAX)
    assert out == _hello([_SNI, new, _EMS], **kw)


def test_tls_ext_put_replaces_its_own_type():
    rng = _tls("_ext_put", 0)
    assert tls_record.EXTENSIONS[0] == (0, b"")
    out = tls_record.tls_record_mutate(_hello([_SNI, _EMS]), rng, _MAX)
    assert out == _hello([(0, b""), _EMS])


@pytest.mark.parametrize(
    ("name", "idxs", "ints", "exts"),
    [
        ("_ext_dup", [1], [], [_SNI, _EMS, _EMS]),
        ("_ext_drop", [], [0], [_EMS]),
        ("_ext_last", [], [0], [_EMS, _SNI]),
        ("_ext_resize", [], [0, 1], [(0, _SNI[1][:-1]), _EMS]),
        ("_ext_resize", [], [1], [_SNI, (23, b"\x00")]),
    ],
)
def test_tls_ext_edits(name, idxs, ints, exts):
    rng = _tls(name, *idxs, ints=ints)
    assert tls_record.tls_record_mutate(_hello([_SNI, _EMS]), rng, _MAX) == _hello(exts)


def test_tls_hello_scalars():
    src = _hello([_SNI])
    at = tls_record.CIPHERS.index(0xC02F)
    out = tls_record.tls_record_mutate(src, _tls("_cipher", at), _MAX)
    assert out == _hello([_SNI], ciphers=b"\xc0\x2f")
    at = tls_record.HELLO_VERSIONS.index(0x0304)
    out = tls_record.tls_record_mutate(src, _tls("_hello_version", at), _MAX)
    assert out == _hello([_SNI], ver=b"\x03\x04")
    at = tls_record.SESSION_ID_SIZES.index(33)  # one past the limit
    out = tls_record.tls_record_mutate(src, _tls("_session_id", at), _MAX)
    assert out == _hello([_SNI], sid=bytes(33))


def test_tls_record_edits():
    src = _hello([])
    split = ScriptedRng(choice_idxs=[_mode(tls_record, "_split")], randints=[0, 3])
    body = src[5:]
    head = b"\x16\x03\x01"
    out = tls_record.tls_record_mutate(src, split, _MAX)
    assert out == head + _v(body[:3], 2) + head + _v(body[3:], 2)

    lie = tls_record.RECORD_LENGTHS.index(0xFFFF)
    rng = ScriptedRng(choice_idxs=[_mode(tls_record, "_length_lie"), lie], randints=[0])
    assert tls_record.tls_record_mutate(src, rng, _MAX) == head + b"\xff\xff" + body

    rng = ScriptedRng(choice_idxs=[_mode(tls_record, "_inject"), 0], randints=[0])
    assert tls_record.tls_record_mutate(src, rng, _MAX) == b"\x14\x03\x01\x00\x01\x01" + src


# Falsification: a fragment has no whole hello; other magics are not TLS.
def test_tls_declines():
    fragment = b"\x16\x03\x01" + _v(_hello([_SNI])[5:20], 2)
    rng = ScriptedRng(choice_idxs=[_mode(tls_record, "_hello")], randints=[0])
    assert tls_record.tls_record_mutate(fragment, rng, _MAX) is None
    for other in (b"", b"\x16", b"\x16\x03\x01\x40\x00", b"\x14\x00\x06\x00\x08\x00", _LEAF):
        assert not tls_record.sniff_tls(other)
        assert tls_record.tls_record_mutate(other, ScriptedRng(), _MAX) is None


# ── ossl_surface_mutate ──────────────────────────────────────────────────

_LOOP = b"\x80" + bytes(7)


def _surface_mode(data: bytes, name: str) -> int:
    return [m.__name__ for m in ossl_surface.modes_for(data)].index(name)


def test_surface_field_stays_in_range():
    # Field 0 of tls_loop has 8 entries: 6 + 5 wraps to 3.
    src = b"\x80\x06" + bytes(6)
    rng = ScriptedRng(choice_idxs=[_surface_mode(src, "_field"), 0], randints=[5])
    assert ossl_surface.ossl_surface_mutate(src, rng, _MAX) == b"\x80\x03" + bytes(6)


def test_surface_flag_toggles_one_bit():
    rng = ScriptedRng(choice_idxs=[_surface_mode(_LOOP, "_flag")], randints=[7])
    out = ossl_surface.ossl_surface_mutate(_LOOP, rng, _MAX)
    assert out == b"\x80" + bytes(4) + b"\x80" + bytes(2)


def test_surface_tamper_appends_then_overwrites():
    at = _surface_mode(_LOOP, "_tamper")
    xor = ossl_surface.XORS.index(0xFF)
    rng = ScriptedRng(choice_idxs=[at, xor], randints=[9, 2, 0])  # offset, flight, slot
    one = ossl_surface.ossl_surface_mutate(_LOOP, rng, _MAX)
    assert one == _LOOP + b"\x02\x00\x09\xff"
    rng = ScriptedRng(choice_idxs=[at, xor], randints=[5, 1, 0])
    assert ossl_surface.ossl_surface_mutate(one, rng, _MAX) == _LOOP + b"\x01\x00\x05\xff"


def test_surface_kdf_line_replaces_the_same_key():
    head = b"\x81\x03\x00\x20"
    src = head + b"HKDF\ndigest:SHA1\nhexkey:00"
    at = _surface_mode(src, "_kdf_line")
    line = ossl_surface.KDF_LINES.index(b"digest:MD5")
    out = ossl_surface.ossl_surface_mutate(src, ScriptedRng(choice_idxs=[at, line]), _MAX)
    assert out == head + b"HKDF\ndigest:MD5\nhexkey:00"
    line = ossl_surface.KDF_LINES.index(b"iter:0")
    out = ossl_surface.ossl_surface_mutate(src, ScriptedRng(choice_idxs=[at, line]), _MAX)
    assert out == src + b"\niter:0"


# Falsification: PNG opens with a selector-like byte; out-of-range headers.
@pytest.mark.parametrize(
    "data", [b"", b"\x80", b"\x89PNG\r\n\x1a\n", b"\x80\xff" + bytes(6), b"\x9b\xff\x00", _LEAF]
)
def test_surface_sniffer_rejects(data):
    assert not ossl_surface.sniff_ossl_surface(data)


def _count(pattern: str) -> int:
    """Entries of a string/aggregate table in the target source."""
    body = re.search(pattern + r"\[\](?:\[2\])? = \{(.*?)\n?\s*\};", _TARGET.read_text(), re.S)
    text = re.sub(r"/\*.*?\*/", "", body.group(1), flags=re.S)
    return len(re.findall(r"\{[^{}]*\}", text)) or len([x for x in text.split(",") if x.strip()])


def test_surface_table_matches_target():
    """Field sizes mirror the target's tables; selectors mirror g_binary[]."""
    fields = ossl_surface.FIELDS
    assert fields[0x80][2:4] == (_count(r"const ciphers"), _count(r"const groups"))
    assert fields[0x84] == (_count(r"kems"), 3, _count(r"aeads"))

    src = _TARGET.read_text()
    table = re.search(r"g_binary\[\] = \{(.*?)\n\};", src, re.S).group(1)
    names = re.findall(r"^\s+(\w+),", table, re.M)
    want = {
        0x80: "run_tls_loop", 0x81: "run_sym", 0x82: "run_curve", 0x84: "run_hpke",
        0x85: "run_drbg", 0x8D: "ossl_h_ml_dsa", 0x8E: "ossl_h_ml_kem", 0x8F: "ossl_h_slh_dsa",
        0x91: "ossl_h_provider", 0x9A: "run_quic_loop", 0x9B: "run_keygen", 0x9C: "run_http",
    }  # fmt: skip
    assert {s: names[s - ossl_surface.SELECTOR_BASE] for s in fields} == want


# ── adversarial: arbitrary bytes never raise, never exceed max_len ───────

_OPS = {
    "oid_sibling_mutate": oid_sibling.oid_sibling_mutate,
    "der_stream_mutate": der_stream.der_stream_mutate,
    "pem_armor_mutate": pem_armor.pem_armor_mutate,
    "ossl_conf_mutate": ossl_conf.ossl_conf_mutate,
    "tls_record_mutate": tls_record.tls_record_mutate,
    "ossl_surface_mutate": ossl_surface.ossl_surface_mutate,
}

_SAMPLES = {
    "oid_sibling_mutate": _tlv(0x30, _tlv(0x06, _SHA256)),
    "der_stream_mutate": _LEAF + _ROOT + _KEY,
    "pem_armor_mutate": _pem(b"CERTIFICATE", _LEAF) + b"\n" + _pem(b"PRIVATE KEY", _KEY),
    "ossl_conf_mutate": _CONF,
    "tls_record_mutate": _hello([_SNI, _EMS]) + b"\x17\x03\x03\x00\x01x",
    "ossl_surface_mutate": _LOOP + b"\x01\x00\x05\xff" * 8,
}

_BLOBS = (
    *_SAMPLES.values(),
    _hello([_SNI], dtls=True),
    _hello([_SNI], kind=2),
    b"\x16\x03\x01\x00\x04\x01\xff\xff\xff",
    b"\x16\x03\x01\x00\x00" * 80,
    b"\x30\x84\xff\xff\xff\xff",
    b"\x30\x00" * 300,
    _tlv(0x30, b"") + _tlv(0x31, _tlv(0x30, _tlv(0xA0, b""))),
    b"-----BEGIN -----\n-----END -----",
    b"-----BEGIN X" * 100 + b"-----END X-----",
    b"-----BEGIN A-----\n:\n\n=\n-----END A-----",
    b"[a]\n" + b"a=\n" * 300,
    b"\x81\x03\x00\x00",
    bytes(range(256)),
    b"\xff" * 64,
)


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("max_len", [1, 8, 64, 300, 4096])
def test_adversarial_bounded(op, max_len):
    for seed in range(40):
        rng = RandPool(seed=seed)
        for blob in _BLOBS:
            src = blob[:max_len]
            out = _OPS[op](src, rng, max_len)
            assert out is None or (0 < len(out) <= max_len and out != src)


# ── registry wiring ──────────────────────────────────────────────────────


@pytest.mark.parametrize("op", _OPS)
def test_registered_handled_and_gated(op):
    from fuzzer_tool.core.operator_registry import _FORMAT_SNIFFERS, REGISTRY
    from fuzzer_tool.services.operators import OperatorEngine

    assert REGISTRY.category_of(op) == "format"
    assert callable(getattr(OperatorEngine, f"_op_{op}", None))
    assert _FORMAT_SNIFFERS[op](_SAMPLES[op])
    for other in (b"", b"GIF89a" + bytes(30), b"PK\x03\x04" + bytes(30), b"{}", bytes(64)):
        assert not _FORMAT_SNIFFERS[op](other), other
