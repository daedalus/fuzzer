"""Object-level edits on a stream of DER objects (``openssl_read.c``).

The target reads ``cert || cert || CRL || key``: the first certificate is
the leaf, the last one the trust anchor, a key unlocks sign and decrypt.

    [leaf][intermediate][root][key]
      |                    |     '- must match the leaf
      '- verified          '------- X509_STORE

The DER operators work inside one TLV and never move whole objects.
``graft`` also copies a tbsCertificate field between two certificates, the
relations chain building compares (issuer = subject, same key, same serial).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fuzzer_tool.core.mutations.der import DerNode, parse_der, serialize_der

_TAG_SEQUENCE = 0x30
_TAG_VERSION = 0xA0
_CONSTRUCTED_HEADS = (0x30, 0x31)
_LONG_FORM = 0x80
_MAX_LENGTH_BYTES = 4

# The target parses this many objects (MAX_STREAM); more is dead weight.
MAX_OBJECTS = 8

# tbsCertificate fields, counted from the serial (RFC 5280 §4.1).
SERIAL, _SIG_ALG, ISSUER, VALIDITY, SUBJECT, SPKI, TBS_FIELDS = range(7)

# (field written, field read in the donor).
GRAFTS = (
    (ISSUER, SUBJECT),  # donor becomes the issuer
    (SUBJECT, ISSUER),  # donor becomes a child
    (SUBJECT, SUBJECT),  # two candidates for one name
    (SPKI, SPKI),  # cross-certified key
    (SERIAL, SERIAL),  # AKID / CRL lookup collision
    (VALIDITY, VALIDITY),
)


def split_objects(data: bytes, limit: int | None = None) -> list[bytes]:
    """Top-level definite-length TLVs, at most *limit*; stops at a malformed one."""
    out: list[bytes] = []
    pos, n = 0, len(data)
    while pos + 2 <= n and len(out) != limit:
        size, body = data[pos + 1], pos + 2
        if size >= _LONG_FORM:
            count = size & 0x7F
            if not 0 < count <= _MAX_LENGTH_BYTES:
                break
            body += count
            size = int.from_bytes(data[pos + 2 : body], "big")

        end = body + size
        if end > n:
            break
        out.append(data[pos:end])
        pos = end
    return out


def sniff_der_stream(data: bytes) -> bool:
    """True for two or more back-to-back SEQUENCE/SET objects."""
    if len(data) < 4 or data[0] not in _CONSTRUCTED_HEADS:
        return False
    objs = split_objects(data, limit=2)
    return len(objs) > 1 and objs[1][0] in _CONSTRUCTED_HEADS


def _swap(objs: list[bytes], rng: Any) -> list[bytes] | None:
    """Exchange two objects: another leaf, another anchor."""
    i = rng.randint(0, len(objs) - 1)
    j = (i + rng.randint(1, len(objs) - 1)) % len(objs)
    out = list(objs)
    out[i], out[j] = out[j], out[i]
    return out


def _dup(objs: list[bytes], rng: Any) -> list[bytes] | None:
    """Copy an object to any slot: loops and duplicate candidates."""
    if len(objs) >= MAX_OBJECTS:
        return None
    copy = objs[rng.randint(0, len(objs) - 1)]
    at = rng.randint(0, len(objs))
    return [*objs[:at], copy, *objs[at:]]


def _drop(objs: list[bytes], rng: Any) -> list[bytes] | None:
    """Remove an object: missing issuer, missing key."""
    i = rng.randint(0, len(objs) - 1)
    return objs[:i] + objs[i + 1 :]


def _tbs_fields(nodes: list[DerNode] | None) -> list[DerNode] | None:
    """serial..spki of a certificate, None for any other object."""
    if not nodes or nodes[0].tag[0] != _TAG_SEQUENCE or not nodes[0].children:
        return None
    tbs = nodes[0].children[0]
    first = 1 if tbs.children and tbs.children[0].tag[0] == _TAG_VERSION else 0
    fields = tbs.children[first : first + TBS_FIELDS]
    return fields if len(fields) == TBS_FIELDS else None


def _graft(objs: list[bytes], rng: Any) -> list[bytes] | None:
    """Copy one tbs field from one certificate into another; swap without two."""
    certs = []
    for i, obj in enumerate(objs[:MAX_OBJECTS]):
        nodes = parse_der(obj)
        fields = _tbs_fields(nodes)
        if nodes and fields:
            certs.append((i, nodes, fields))
    if len(certs) < 2:
        return _swap(objs, rng)

    to = rng.randint(0, len(certs) - 1)
    donor = certs[(to + rng.randint(1, len(certs) - 1)) % len(certs)][2]
    slot, nodes, fields = certs[to]
    dst, src = rng.choice(GRAFTS)
    value = donor[src]

    new = serialize_der(nodes, target=fields[dst], ttag=value.tag, tvalue=value.value)
    return [*objs[:slot], new, *objs[slot + 1 :]]


MODES: tuple[Callable[[list[bytes], Any], list[bytes] | None], ...] = (
    _swap,
    _dup,
    _drop,
    _graft,
)


def der_stream_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Apply one object-level edit; None when it cannot apply."""
    objs = split_objects(data)
    if len(objs) < 2:
        return None

    out = rng.choice(MODES)(objs, rng)
    if out is None:
        return None
    result = b"".join(out) + data[sum(map(len, objs)) :]
    return result if result != data and len(result) <= max_len else None
