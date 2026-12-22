"""PEM armor edits, including DER edits behind the base64 (``openssl_read.c``).

    -----BEGIN CERTIFICATE-----        label   picks the decoder
    Proc-Type: 4,ENCRYPTED             header  picks the decryption path
                                       blank line
    MIIB...                            base64  the object
    -----END CERTIFICATE-----

Byte mutations of base64 mostly break the decode, so the object behind it
stays as it was. ``_body`` decodes a block, applies a DER operator and
re-encodes. Other modes edit label, header, line width and block order.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from fuzzer_tool.core.mutations.asn1_values import asn1_value_mutate
from fuzzer_tool.core.mutations.der_canon import der_canon_mutate
from fuzzer_tool.core.mutations.oid_sibling import oid_sibling_mutate
from fuzzer_tool.core.mutations.x509_fields import x509_field_mutate

_BEGIN = b"-----BEGIN "
_END = b"-----END "
_DASHES = b"-----"
_MAX_LABEL = 64
PEM_WIDTH = 64

# Labels OpenSSL's readers branch on, plus one nobody knows.
LABELS = (
    b"CERTIFICATE",
    b"X509 CERTIFICATE",
    b"TRUSTED CERTIFICATE",
    b"CERTIFICATE REQUEST",
    b"NEW CERTIFICATE REQUEST",
    b"X509 CRL",
    b"PUBLIC KEY",
    b"RSA PUBLIC KEY",
    b"PRIVATE KEY",
    b"ENCRYPTED PRIVATE KEY",
    b"RSA PRIVATE KEY",
    b"DSA PRIVATE KEY",
    b"EC PRIVATE KEY",
    b"EC PARAMETERS",
    b"DH PARAMETERS",
    b"X9.42 DH PARAMETERS",
    b"DSA PARAMETERS",
    b"PARAMETERS",
    b"PKCS7",
    b"PKCS #7 SIGNED DATA",
    b"CMS",
    b"SSL SESSION PARAMETERS",
    b"ATTRIBUTE CERTIFICATE",
    b"ECHCONFIG",
    b"ANY PRIVATE KEY",
    b"FUZZ",
)

# RFC 1421 headers: PEM_get_EVP_CIPHER_INFO's branches (empty = none).
_ENC = b"Proc-Type: 4,ENCRYPTED\n"
HEADERS = (
    b"",
    _ENC + b"DEK-Info: AES-128-CBC," + b"00" * 16 + b"\n",
    _ENC + b"DEK-Info: DES-EDE3-CBC," + b"00" * 8 + b"\n",
    _ENC + b"DEK-Info: AES-128-CBC,00\n",  # IV too short
    _ENC + b"DEK-Info: AES-128-CBC," + b"zz" * 16 + b"\n",  # IV not hex
    _ENC + b"DEK-Info: AES-128-ECB\n",  # no IV
    _ENC + b"DEK-Info: AES-128-GCM," + b"00" * 12 + b"\n",  # AEAD in a CBC format
    _ENC + b"DEK-Info: NOPE,00\n",
    _ENC,  # no DEK-Info
    b"Proc-Type: 4,MIC-ONLY\n",
    b"Proc-Type: 3,ENCRYPTED\n",
    b"X: " + b"a" * 300 + b"\n",  # longer than a PEM line
)

# Line widths around the decoder's 64, 76 (MIME) and 254 (buffer) limits.
WIDTHS = (1, 4, 63, 65, 76, 253, 254, 255, 1 << 16)
EOLS = (b"\n", b"\r\n", b" \n")
PADS = (b"", b"=", b"==", b"===", b"=A", b"=\n=")

_DER_OPS = (x509_field_mutate, asn1_value_mutate, der_canon_mutate, oid_sibling_mutate)


@dataclass(frozen=True)
class Block:
    """One armored block at ``data[start:stop]``."""

    start: int
    stop: int
    label: bytes
    header: bytes
    b64: bytes  # line breaks removed


def _split_body(body: bytes) -> tuple[bytes, bytes]:
    """(header lines, base64 without line breaks)."""
    header = b""
    if b":" in body:
        header, _, body = body.replace(b"\r\n", b"\n").partition(b"\n\n")
        header = header.strip(b"\n") + b"\n"
    return header, b"".join(body.split())


def parse_pem(data: bytes) -> list[Block]:
    """Complete blocks in order. Linear: each search starts past the last hit."""
    blocks: list[Block] = []
    pos = 0
    while (start := data.find(_BEGIN, pos)) >= 0:
        name = start + len(_BEGIN)
        name_end = data.find(_DASHES, name, name + _MAX_LABEL + len(_DASHES))
        if name_end < 0:
            pos = name
            continue

        body = name_end + len(_DASHES)
        end = data.find(_END, body)
        stop = data.find(_DASHES, end + len(_END)) if end >= 0 else -1
        if stop < 0:
            break
        stop += len(_DASHES)
        header, b64 = _split_body(data[body:end])
        blocks.append(Block(start, stop, data[name:name_end], header, b64))
        pos = stop
    return blocks


def sniff_pem(data: bytes) -> bool:
    """True when *data* holds a BEGIN line and an END line after it."""
    start = data.find(_BEGIN)
    return start >= 0 and data.find(_END, start) >= 0


def _wrap(b64: bytes, width: int, eol: bytes) -> bytes:
    return b"".join(b64[i : i + width] + eol for i in range(0, len(b64), width))


def _render(b: Block, end_label: bytes, width: int = PEM_WIDTH, eol: bytes = b"\n") -> bytes:
    header = b.header + b"\n" if b.header else b""
    head = _BEGIN + b.label + _DASHES + eol + header
    return head + _wrap(b.b64, width, eol) + _END + end_label + _DASHES


def _body(b: Block, rng: Any, room: int) -> bytes | None:
    """Edit the DER behind the base64; None for ciphertext and non-DER."""
    try:
        der = base64.b64decode(b.b64, validate=True)
    except (binascii.Error, ValueError):
        return None

    # Start anywhere, take the first operator with a site.
    first = rng.randint(0, len(_DER_OPS) - 1)
    for op in _DER_OPS[first:] + _DER_OPS[:first]:
        out = op(der, rng, room)
        if out is not None:
            return _render(replace(b, b64=base64.b64encode(out)), b.label)
    return None


def _label(b: Block, rng: Any, _room: int) -> bytes | None:
    label = rng.choice(LABELS)
    return _render(replace(b, label=label), label)


def _end_label(b: Block, rng: Any, _room: int) -> bytes | None:
    """END names another type than BEGIN."""
    return _render(b, rng.choice(LABELS))


def _header(b: Block, rng: Any, _room: int) -> bytes | None:
    return _render(replace(b, header=rng.choice(HEADERS)), b.label)


def _rewrap(b: Block, rng: Any, _room: int) -> bytes | None:
    return _render(b, b.label, rng.choice(WIDTHS), rng.choice(EOLS))


def _pad(b: Block, rng: Any, _room: int) -> bytes | None:
    return _render(replace(b, b64=b.b64.rstrip(b"=") + rng.choice(PADS)), b.label)


def _dup(b: Block, _rng: Any, _room: int) -> bytes | None:
    text = _render(b, b.label)
    return text + b"\n" + text


def _drop(_b: Block, _rng: Any, _room: int) -> bytes | None:
    return b""


# _body twice: it alone reaches past the armor.
MODES: tuple[Callable[[Block, Any, int], bytes | None], ...] = (
    _body,
    _body,
    _label,
    _end_label,
    _header,
    _rewrap,
    _pad,
    _dup,
    _drop,
)


def pem_armor_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Apply one edit to one PEM block; None when it cannot apply."""
    blocks = parse_pem(data)
    if not blocks:
        return None

    block = rng.choice(blocks)
    text = rng.choice(MODES)(block, rng, max_len)
    if text is None:
        return None
    out = data[: block.start] + text + data[block.stop :]
    return out if out and out != data and len(out) <= max_len else None
