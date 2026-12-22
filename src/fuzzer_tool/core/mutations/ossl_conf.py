"""OpenSSL config text edits (``openssl_read.c``, ``X509V3_EXT_nconf``).

    [ext]                                   section
    basicConstraints = critical,CA:TRUE     name = value
    subjectAltName   = @alt                 reference to a section
    x = SEQUENCE:alt                        ASN1_generate_nconf template

Each value is a small language of its own, picked by the name. Token
dictionaries hit the words but not the pairing, so the edits here keep a
known name next to a value its parser branches on.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, NamedTuple

_BIG = b"9" * 40  # past int64 and any fixed-size buffer

# Extension name -> values for its v2i / s2i / r2i parser.
EXT_VALUES: dict[bytes, tuple[bytes, ...]] = {
    b"basicConstraints": (b"CA:TRUE,pathlen:-1", b"CA:TRUE,pathlen:" + _BIG, b"CA:", b"pathlen:0"),
    b"keyUsage": (b"digitalSignature,decipherOnly", b"keyCertSign,keyCertSign", b"nope", b","),
    b"extendedKeyUsage": (b"serverAuth,2.999." + _BIG, b"1", b"clientAuth,,OCSPSigning"),
    b"subjectAltName": (
        b"IP:1.2.3.4.5",
        b"IP:::1::2",
        b"IP:" + b"f:" * 9,
        b"DNS:" + b"a." * 200,
        b"otherName:1.2.3;SEQUENCE:none",
        b"otherName:1.2.3;",
        b"dirName:none",
        b"RID:1.2.999999999999999999999",
        b"email:copy,email:move",
    ),
    b"issuerAltName": (b"issuer:copy", b"DNS:", b"URI:"),
    b"subjectKeyIdentifier": (b"hash", b"none", b"0", b"00:11:2", b"zz"),
    b"authorityKeyIdentifier": (b"keyid,issuer", b"keyid:always,issuer:always", b"none", b"x"),
    b"authorityInfoAccess": (b"OCSP;URI:", b"OCSP;", b"1.2.3;DNS:x", b";URI:x"),
    b"crlDistributionPoints": (b"URI:http://x,URI:", b"none", b"dirName:none"),
    b"issuingDistributionPoint": (b"@none", b"indirectCRL:TRUE,onlyuser:TRUE", b"fullname:URI:x"),
    b"certificatePolicies": (b"ia5org,@none", b"1.2,1.2", b"@none", b"anyPolicy"),
    b"policyConstraints": (b"requireExplicitPolicy:-1", b"inhibitPolicyMapping:" + _BIG, b"x:1"),
    b"policyMappings": (b"1.2:anyPolicy", b"1.2:", b"1.2:1.3,1.2:1.3"),
    b"inhibitAnyPolicy": (b"-1", b"0x", _BIG),
    b"nameConstraints": (
        b"permitted;IP:1.2.3.4/33",
        b"permitted;IP:::/::",
        b"excluded;DNS:.",
        b"permitted;",
        b"other;DNS:x",
    ),
    b"tlsfeature": (b"status_request,status_request_v2", b"65536", b"-1", b"x"),
    b"sbgp-ipAddrBlock": (
        b"IPv4:10.0.0.0/33",
        b"IPv4:10.0.0.9-10.0.0.1",
        b"IPv6:::/0,IPv6:inherit",
        b"IPv4-SAFI:256:10.0.0.0/8",
        b"IPv4:0.0.0.0/0,IPv4:0.0.0.0/0",
    ),
    b"sbgp-autonomousSysNum": (b"AS:9-1", b"AS:" + _BIG, b"AS:inherit,AS:1", b"RDI:0-4294967296"),
    b"proxyCertInfo": (
        b"language:id-ppl-inheritAll,policy:text:x",
        b"pathlen:-1,language:1.2",
        b"language:1.2,policy:hex:0",
        b"language:1.2,policy:file:x",
    ),
    b"nsCertType": (b"client,server,objCA", b"x"),
    b"sxnet": (b"1:" + b"z" * 65, _BIG + b":z", b"1:z,1:z"),
    b"noCheck": (b"x",),
}

# ASN1_generate_nconf: modifiers, types and formats that nest or overflow.
ASN1_TEMPLATES = (
    b"INTEGER:" + _BIG * 4,
    b"INTEGER:-0x80",
    b"ENUMERATED:0x",
    b"BOOLEAN:maybe",
    b"NULL:x",
    b"OID:2.999." + _BIG,
    b"UTCTIME:991332000000Z",
    b"GENTIME:99991231235959Z",
    b"FORMAT:BITLIST,BITSTRING:1,99999",
    b"FORMAT:BITLIST,BITSTRING:256",
    b"FORMAT:HEX,OCTETSTRING:abc",
    b"FORMAT:UTF8,BMP:\xc3\x28",
    b"FORMAT:UTF8,UNIV:\xf0\x9f\x98\x80",
    b"IMPLICIT:16383P,NULL",
    b"IMPLICIT:0U,IMPLICIT:1A,NULL",
    b"EXPLICIT:0,IMPLICIT:0,SEQWRAP,INTEGER:1",
    b"EXPLICIT:0," * 20 + b"NULL",  # ASN1_FLAG_EXP_MAX
    b"EXPLICIT:0," * 21 + b"NULL",
    b"BITWRAP,SETWRAP,OCTWRAP,SEQWRAP,NULL",
    b"SEQUENCE:none",
    b"SET:",
)

# Value prefixes any extension accepts (v3_check_critical / v3_check_generic).
GENERIC_VALUES = (
    b"DER:0500",
    b"DER:05",
    b"DER:0",
    b"DER:zz",
    b"DER:",
    b"critical,DER:30:80:00:00",
    b"ASN1:NULL",
    b"ASN1:",
    b"critical,critical,DER:00",
)

# Lines the CONF reader itself acts on.
DIRECTIVES = (
    b".pragma = dollarid:on",
    b".pragma = abspath:true",
    b".pragma = includedir:x",
    b".pragma = x",
    b".include = x",
    b".include x",
    b"[default]",
    b"[ ]",
    b"[x",
    b"a = ${",
    b"a = $(x::y)",
    b"a = ${none::x}",
    b"a = \\",
    b'a = "x\\"',
    b"a = 'x",
    b"a::b = c",
)

_CRITICAL = b"critical,"
_LINE = re.compile(rb"^[ \t]*([\w.:-]+)[ \t]*=[ \t]*([^\r\n]*)", re.M)
_SECTION = re.compile(rb"^[ \t]*\[[ \t]*([^\]\r\n]+?)[ \t]*\]", re.M)
_NAMES = tuple(EXT_VALUES)
_KNOWN = re.compile(
    rb"^[ \t]*(?:" + b"|".join(map(re.escape, _NAMES)) + rb")[ \t]*="
    rb"|=[ \t]*(?:SEQUENCE|SET|EXPLICIT|IMPLICIT|FORMAT):",
    re.M,
)


# Text by the target's own rule (is_text): only such inputs reach CONF.
_TEXT_LEADS = frozenset((*range(0x20, 0x7F), *b"\t\r\n"))
_SNIFF_WINDOW = 1024  # bounds the scan of unrelated text


class Site(NamedTuple):
    """One ``name = value`` line."""

    start: int  # line start
    name: bytes
    vstart: int
    vend: int


def sniff_ossl_conf(data: bytes) -> bool:
    """True for text with an X.509v3 extension line or an ASN.1 template."""
    if not data or data[0] not in _TEXT_LEADS:
        return False
    head = data[:_SNIFF_WINDOW]
    return b"=" in head and _KNOWN.search(head) is not None


def _set(data: bytes, site: Site, value: bytes) -> bytes:
    return data[: site.vstart] + value + data[site.vend :]


def _value(data: bytes, site: Site, rng: Any) -> bytes | None:
    """Known name: a value its parser branches on. Else a known pair."""
    if site.name in EXT_VALUES:
        return _set(data, site, rng.choice(EXT_VALUES[site.name]))
    name: bytes = rng.choice(_NAMES)
    line: bytes = name + b" = " + rng.choice(EXT_VALUES[name])
    return data[: site.start] + line + data[site.vend :]


def _add(data: bytes, site: Site, rng: Any) -> bytes | None:
    """Insert a known pair above the line, inside the same section."""
    name: bytes = rng.choice(_NAMES)
    line: bytes = name + b" = " + rng.choice(EXT_VALUES[name]) + b"\n"
    return data[: site.start] + line + data[site.start :]


def _critical(data: bytes, site: Site, _rng: Any) -> bytes | None:
    value = data[site.vstart : site.vend]
    if value.startswith(_CRITICAL):
        return _set(data, site, value[len(_CRITICAL) :])
    return _set(data, site, _CRITICAL + value)


def _generic(data: bytes, site: Site, rng: Any) -> bytes | None:
    return _set(data, site, rng.choice(GENERIC_VALUES))


def _template(data: bytes, site: Site, rng: Any) -> bytes | None:
    return _set(data, site, rng.choice(ASN1_TEMPLATES))


def _section_ref(data: bytes, site: Site, rng: Any) -> bytes | None:
    """Point the value at a section: wrong type, or itself (recursion)."""
    sections = _SECTION.findall(data)
    if not sections:
        return None
    how = rng.choice((b"@", b"SEQUENCE:", b"SET:", b"dirName:"))
    return _set(data, site, how + rng.choice(sections))


def _expand(data: bytes, site: Site, rng: Any) -> bytes | None:
    """Variable expansion: reuse this line's name inside its value."""
    form = rng.choice((b"$%s", b"${%s}", b"$(%s)", b"${ENV::%s}", b"$%s$%s"))
    return _set(data, site, form.replace(b"%s", site.name))


def _directive(data: bytes, site: Site, rng: Any) -> bytes | None:
    line: bytes = rng.choice(DIRECTIVES)
    return data[: site.start] + line + b"\n" + data[site.start :]


# _value twice: the per-extension parsers are most of the surface.
MODES: tuple[Callable[[bytes, Site, Any], bytes | None], ...] = (
    _value,
    _value,
    _add,
    _critical,
    _generic,
    _template,
    _section_ref,
    _expand,
    _directive,
)


def ossl_conf_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Apply one config edit; None when it cannot apply."""
    sites = [Site(m.start(), m[1], m.start(2), m.end(2)) for m in _LINE.finditer(data)]
    if not sites:
        return None

    site = rng.choice(sites)
    out = rng.choice(MODES)(data, site, rng)
    return out if out is not None and out != data and len(out) <= max_len else None
