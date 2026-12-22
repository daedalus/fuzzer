"""TLS / DTLS record and hello edits (``openssl_read.c``).

An input that opens with a record goes to OpenSSL's client and server
harnesses. Three nested lengths guard every field:

    record     16 | 03 03 | len16 | body           DTLS: + epoch16 seq48
    handshake  01 | len24 | body                   DTLS: + seq16 off24 len24
    hello      ver16 random32 sid<1> [cookie<1>] ciphers<2> comp<1> exts<2>
    extension  type16 | len16 | data

A byte edit inside an extension survives; one that changes its size dies at
the record layer. Here a hello is parsed, edited and rebuilt with all
lengths repaired. Lies about a length are a mode of their own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

CCS, ALERT, HANDSHAKE, APP_DATA = 0x14, 0x15, 0x16, 0x17
CLIENT_HELLO, SERVER_HELLO = 1, 2
_TLS_MAJOR, _DTLS_MAJOR = 0x03, 0xFE

_TLS_HDR, _DTLS_HDR = 5, 13
_TLS_MSG_HDR, _DTLS_MSG_HDR = 4, 12
_VERSION_RANDOM = 34  # legacy_version + random
_SERVER_CHOICE = 3  # cipher suite + compression method
_MAX_RECORDS = 64
_U8, _U16, _U24 = 0xFF, 0xFFFF, 0xFFFFFF

MAX_PLAINTEXT = 0x4000  # 2^14; ciphertext may add 256 (TLS 1.3) or 2048

RECORD_TYPES = (CCS, ALERT, HANDSHAKE, APP_DATA, 0x18, 0x00, 0xFF)
RECORD_VERSIONS = (0x0300, 0x0301, 0x0302, 0x0303, 0x0304, 0x03FF, 0xFEFF, 0xFEFD, 0x0100)
RECORD_LENGTHS = (0, 1, MAX_PLAINTEXT, MAX_PLAINTEXT + 1, MAX_PLAINTEXT + 0x801, _U16)
MSG_LENGTHS = (0, 1, MAX_PLAINTEXT, 0x20000, _U24)
# hello_request .. key_update, message_hash; then undefined.
MSG_TYPES = (0, 1, 2, 3, 4, 5, 8, 11, 12, 13, 14, 15, 16, 20, 21, 22, 24, 25, 254, 255)

# (type, body) of whole records worth meeting mid-handshake.
RECORDS = (
    (CCS, b"\x01"),
    (CCS, b"\x01\x01"),
    (CCS, b"\x00"),
    (ALERT, b"\x01\x00"),  # close_notify
    (ALERT, b"\x02\x28"),  # fatal handshake_failure
    (ALERT, b"\x01\x5a"),  # user_canceled
    (ALERT, b"\x02"),
    (ALERT, b"\x03\xff"),
    (HANDSHAKE, b""),
    (APP_DATA, b""),
    (APP_DATA, bytes(17)),
    (0x18, b"\x01\x40\x00"),  # heartbeat claiming 16 KiB
)

_KEY = bytes(range(1, 33))

# (extension type, data): one edge per branch in ssl/statem/extensions*.c.
EXTENSIONS = (
    (0, b""),  # server_name: server's empty ack
    (0, b"\x00\x03\x00\x00\x00"),  # empty host
    (0, b"\x00\x06\x00\x00\x03a\x00b"),  # NUL inside
    (0, b"\x00\x04\x01\x00\x01a"),  # unknown name type
    (1, b"\x01"),  # max_fragment_length: 512
    (1, b"\x05"),  # undefined code
    (5, b"\x01\x00\x00\x00\x00"),  # status_request: OCSP
    (5, b"\x01\x00\x02\x00\x00\x00\x00"),  # empty responder id
    (10, b"\x00\x02\x00\x1d"),  # supported_groups: x25519
    (10, b"\x00\x02\x11\xec"),  # X25519MLKEM768
    (10, b"\x00\x03\x00\x1d\x00"),  # odd length
    (10, b"\x00\x00"),
    (11, b"\x01\x00"),  # ec_point_formats
    (11, b"\x00"),
    (13, b"\x00\x02\x04\x03"),  # signature_algorithms
    (13, b"\x00\x01\x04"),
    (14, b"\x00\x02\x00\x01\x00"),  # use_srtp
    (14, b"\x00\x02\x00\x01\xff"),
    (16, b"\x00\x03\x02h2"),  # ALPN
    (16, b"\x00\x01\x00"),  # empty protocol
    (16, b"\x00\x03\xffh2"),  # inner length past the end
    (18, b""),  # SCT
    (19, b"\x01\x02"),  # client_cert_type: raw public key
    (20, b"\x02\x02\x00"),  # server_cert_type
    (21, bytes(64)),  # padding
    (22, b""),  # encrypt_then_mac
    (23, b""),  # extended_master_secret
    (27, b"\x02\x00\x01"),  # compress_certificate: zlib
    (27, b"\x01\x00"),
    (35, b""),  # session_ticket
    (35, bytes(48)),
    (41, b"\x00\x07\x00\x01x\x00\x00\x00\x00\x00\x21\x20" + _KEY),  # pre_shared_key
    (41, b"\x00\x00"),  # server: selected identity
    (42, b""),  # early_data
    (43, b"\x02\x03\x04"),  # supported_versions
    (43, b"\x03\x04"),  # server form
    (43, b"\x02\xfe\xfc"),  # DTLS 1.3
    (43, b"\x00"),
    (43, b"\x01\x03"),
    (44, b"\x00\x01\x00"),  # cookie
    (44, b"\x00\x00"),
    (45, b"\x01\x01"),  # psk_key_exchange_modes
    (45, b"\x01\x02"),
    (47, b"\x00\x02\x00\x00"),  # certificate_authorities
    (49, b""),  # post_handshake_auth
    (50, b"\x00\x02\x08\x07"),  # signature_algorithms_cert
    (51, b"\x00\x24\x00\x1d\x00\x20" + _KEY),  # key_share: x25519
    (51, b"\x00\x1d\x00\x20" + _KEY),  # server form
    (51, b"\x00\x24\x00\x1d\x00\x20" + bytes(32)),  # low-order point
    (51, b"\x00\x05\x00\x1d\x00\x01\x01"),  # short key
    (51, b"\x00\x00"),  # asks for a HelloRetryRequest
    (51, b"\x00\x17"),  # HelloRetryRequest form
    (57, b"\x01\x02\x40\x00"),  # QUIC transport parameters
    (0x0A0A, b""),  # GREASE
    (0x3374, b""),  # next_proto_neg
    (0xFD00, b"\x02\x00\x0a"),  # ech_outer_extensions
    (0xFE0D, b"\x01"),  # ECH inner
    (0xFE0D, b"\x00\x00\x01\x00\x01\x00\x00\x20" + _KEY + b"\x00\x10" + bytes(16)),
    (0xFF01, b"\x00"),  # renegotiation_info
    (0xFF01, b"\x01x"),
)

# One suite per key exchange / record protection family, then signalling.
CIPHERS = (
    0x1301, 0x1302, 0x1303, 0x1304, 0x1305,  # TLS 1.3
    0xC02B, 0xC02F, 0xCCA8, 0xC013, 0xC009,  # ECDHE
    0x009E, 0x0033, 0x006B,  # DHE
    0x009C, 0x002F, 0x003C, 0x000A, 0x0005,  # RSA
    0x008C, 0x00A8, 0xC035, 0x0090, 0x0094,  # PSK, ECDHE/DHE/RSA-PSK
    0xC018, 0x0034, 0xC01D,  # anon, SRP
    0xC09C, 0xC0A0, 0x0041, 0xC03C,  # CCM, CCM_8, Camellia, ARIA
    0x0001, 0x0002,  # NULL
    0x00FF, 0x5600, 0x0A0A, 0x0000,  # SCSVs, GREASE, NULL_WITH_NULL
)  # fmt: skip

HELLO_VERSIONS = RECORD_VERSIONS
SESSION_ID_SIZES = (0, 1, 31, 32, 33, 255)


@dataclass(frozen=True)
class Record:
    """One record; *seq* is DTLS' epoch + sequence number, else empty."""

    type: int
    version: int
    seq: bytes
    body: bytes

    def encode(self, length: int | None = None) -> bytes:
        size = len(self.body) if length is None else length
        head = bytes((self.type,)) + self.version.to_bytes(2, "big") + self.seq
        return head + (size & _U16).to_bytes(2, "big") + self.body


@dataclass(frozen=True)
class Hello:
    """First handshake message of a record, split into fields."""

    kind: int
    dtls: bytes  # message_seq, DTLS only
    fixed: bytes  # legacy_version + random
    sid: bytes
    cookie: bytes | None  # DTLS ClientHello only
    ciphers: bytes  # ServerHello: the chosen suite + compression
    comp: bytes
    exts: tuple[tuple[int, bytes], ...]
    rest: bytes  # messages after this one

    def encode(self) -> bytes:
        body = self.fixed + _vec(self.sid, 1)
        if self.cookie is not None:
            body += _vec(self.cookie, 1)
        if self.kind == CLIENT_HELLO:
            body += _vec(self.ciphers, 2) + _vec(self.comp, 1)
        else:
            body += self.ciphers
        if self.exts:
            body += _vec(b"".join(_u16(t) + _vec(d, 2) for t, d in self.exts), 2)

        size = len(body).to_bytes(3, "big")
        frag = self.dtls + bytes(3) + size if self.dtls else b""
        return bytes((self.kind,)) + size + frag + body + self.rest


def _u16(n: int) -> bytes:
    return n.to_bytes(2, "big")


def _vec(data: bytes, width: int) -> bytes:
    """Length-prefixed vector; an oversize body is cut to what fits."""
    data = data[: (1 << 8 * width) - 1]
    return len(data).to_bytes(width, "big") + data


class _Truncated(ValueError):
    """A length points past the end of its container."""


def _take(buf: bytes, pos: int, width: int) -> tuple[bytes, int]:
    """(body, end) of a length-prefixed vector at *pos*."""
    start = pos + width
    end = start + int.from_bytes(buf[pos:start], "big")
    if start > len(buf) or end > len(buf):
        raise _Truncated
    return buf[start:end], end


def parse_records(data: bytes) -> tuple[list[Record], bytes]:
    """(whole records, undecoded tail)."""
    recs: list[Record] = []
    pos, n = 0, len(data)
    while pos < n and len(recs) < _MAX_RECORDS:
        dtls = data[pos + 1 : pos + 2] == b"\xfe"
        body = pos + (_DTLS_HDR if dtls else _TLS_HDR)
        if body > n:
            break
        end = body + int.from_bytes(data[body - 2 : body], "big")
        if end > n:
            break

        version = int.from_bytes(data[pos + 1 : pos + 3], "big")
        recs.append(Record(data[pos], version, data[pos + 3 : body - 2], data[body:end]))
        pos = end
    return recs, data[pos:]


def sniff_tls(data: bytes) -> bool:
    """True when *data* opens with a whole TLS or DTLS record."""
    if len(data) < _TLS_HDR or not CCS <= data[0] <= APP_DATA:
        return False
    if data[1] == _TLS_MAJOR:
        hdr, minor_ok = _TLS_HDR, data[2] <= 4
    else:
        hdr, minor_ok = _DTLS_HDR, data[1] == _DTLS_MAJOR and data[2] >= 0xFC
    return minor_ok and len(data) >= hdr + int.from_bytes(data[hdr - 2 : hdr], "big")


def _parse_exts(msg: bytes, pos: int) -> tuple[tuple[int, bytes], ...]:
    """Extension block at *pos*: absent, or exactly the rest of *msg*."""
    if pos == len(msg):
        return ()
    block, end = _take(msg, pos, 2)
    if end != len(msg):
        raise _Truncated

    exts = []
    pos = 0
    while pos < len(block):
        data, end = _take(block, pos + 2, 2)
        exts.append((int.from_bytes(block[pos : pos + 2], "big"), data))
        pos = end
    return tuple(exts)


def _parse_msg(kind: int, seq: bytes, msg: bytes, rest: bytes) -> Hello:
    """Fields of one hello body."""
    sid, pos = _take(msg, _VERSION_RANDOM, 1)
    cookie, comp = None, b""
    if kind == CLIENT_HELLO:
        if seq:
            cookie, pos = _take(msg, pos, 1)
        ciphers, pos = _take(msg, pos, 2)
        comp, pos = _take(msg, pos, 1)
    else:
        ciphers, pos = msg[pos : pos + _SERVER_CHOICE], pos + _SERVER_CHOICE
        if pos > len(msg):
            raise _Truncated
    exts = _parse_exts(msg, pos)
    return Hello(kind, seq, msg[:_VERSION_RANDOM], sid, cookie, ciphers, comp, exts, rest)


def parse_hello(rec: Record) -> Hello | None:
    """The unfragmented hello that opens *rec*, or None."""
    body = rec.body
    hdr = _DTLS_MSG_HDR if rec.seq else _TLS_MSG_HDR
    if rec.type != HANDSHAKE or len(body) < hdr or body[0] not in (CLIENT_HELLO, SERVER_HELLO):
        return None

    size = body[1:4]
    end = hdr + int.from_bytes(size, "big")
    if end > len(body) or (rec.seq and body[6:hdr] != bytes(3) + size):
        return None  # truncated or fragmented

    seq = body[4:6] if rec.seq else b""
    try:
        return _parse_msg(body[0], seq, body[hdr:end], body[end:])
    except _Truncated:
        return None


# ── Hello edits: every length above the edit is rebuilt ─────────────────


def _ext_put(h: Hello, rng: Any) -> Hello | None:
    """Write a known extension: over its own type, else at any position."""
    new = rng.choice(EXTENSIONS)
    exts = list(h.exts)
    same = [i for i, (kind, _) in enumerate(exts) if kind == new[0]]
    if same:
        exts[same[0]] = new
    else:
        exts.insert(rng.randint(0, len(exts)), new)
    return replace(h, exts=tuple(exts))


def _ext_dup(h: Hello, rng: Any) -> Hello | None:
    """Repeat an extension: duplicates are a fatal alert."""
    if not h.exts:
        return None
    return replace(h, exts=(*h.exts, rng.choice(h.exts)))


def _ext_drop(h: Hello, rng: Any) -> Hello | None:
    if not h.exts:
        return None
    i = rng.randint(0, len(h.exts) - 1)
    return replace(h, exts=h.exts[:i] + h.exts[i + 1 :])


def _ext_last(h: Hello, rng: Any) -> Hello | None:
    """Move an extension to the end: pre_shared_key must be last."""
    if len(h.exts) < 2:
        return None
    i = rng.randint(0, len(h.exts) - 2)
    return replace(h, exts=(*h.exts[:i], *h.exts[i + 1 :], h.exts[i]))


def _ext_resize(h: Hello, rng: Any) -> Hello | None:
    """One byte more or less in an extension, outer lengths correct."""
    if not h.exts:
        return None
    i = rng.randint(0, len(h.exts) - 1)
    kind, data = h.exts[i]
    data = data[:-1] if data and rng.randint(0, 1) else data + b"\x00"
    return replace(h, exts=(*h.exts[:i], (kind, data), *h.exts[i + 1 :]))


def _cipher(h: Hello, rng: Any) -> Hello | None:
    """ServerHello: choose another suite. ClientHello: offer only that one."""
    suite = _u16(rng.choice(CIPHERS))
    tail = h.ciphers[2:] if h.kind == SERVER_HELLO else b""
    return replace(h, ciphers=suite + tail)


def _hello_version(h: Hello, rng: Any) -> Hello | None:
    return replace(h, fixed=_u16(rng.choice(HELLO_VERSIONS)) + h.fixed[2:])


def _session_id(h: Hello, rng: Any) -> Hello | None:
    size = rng.choice(SESSION_ID_SIZES)
    return replace(h, sid=(h.sid + bytes(size))[:size])


HELLO_MODES: tuple[Callable[[Hello, Any], Hello | None], ...] = (
    _ext_put,
    _ext_put,
    _ext_dup,
    _ext_drop,
    _ext_last,
    _ext_resize,
    _cipher,
    _hello_version,
    _session_id,
)


# ── Record edits: each returns the bytes that replace record i ──────────


def _hello(rec: Record, rng: Any) -> bytes | None:
    hello = parse_hello(rec)
    if hello is None:
        return None
    out = rng.choice(HELLO_MODES)(hello, rng)
    return replace(rec, body=out.encode()).encode() if out else None


def _header(rec: Record, rng: Any) -> bytes | None:
    """Another content type or version."""
    if rng.randint(0, 1):
        return replace(rec, type=rng.choice(RECORD_TYPES)).encode()
    return replace(rec, version=rng.choice(RECORD_VERSIONS)).encode()


def _length_lie(rec: Record, rng: Any) -> bytes | None:
    return rec.encode(length=rng.choice((*RECORD_LENGTHS, len(rec.body) + 1, len(rec.body) - 1)))


def _msg_lie(rec: Record, rng: Any) -> bytes | None:
    """Handshake length that disagrees with the record."""
    if rec.type != HANDSHAKE or len(rec.body) < _TLS_MSG_HDR:
        return None
    real = int.from_bytes(rec.body[1:4], "big")
    size = rng.choice((*MSG_LENGTHS, real + 1, real - 1)) & _U24
    return replace(rec, body=rec.body[:1] + size.to_bytes(3, "big") + rec.body[4:]).encode()


def _msg_type(rec: Record, rng: Any) -> bytes | None:
    if rec.type != HANDSHAKE or not rec.body:
        return None
    return replace(rec, body=bytes((rng.choice(MSG_TYPES),)) + rec.body[1:]).encode()


def _split(rec: Record, rng: Any) -> bytes | None:
    """One record as two: the message must be reassembled."""
    if len(rec.body) < 2:
        return None
    k = rng.randint(1, len(rec.body) - 1)
    return replace(rec, body=rec.body[:k]).encode() + replace(rec, body=rec.body[k:]).encode()


def _inject(rec: Record, rng: Any) -> bytes | None:
    kind, body = rng.choice(RECORDS)
    return replace(rec, type=kind, body=body).encode() + rec.encode()


def _dup(rec: Record, _rng: Any) -> bytes | None:
    """Repeat a record: replay in DTLS, unexpected message in TLS."""
    return rec.encode() * 2


def _drop(_rec: Record, _rng: Any) -> bytes | None:
    return b""


# _hello three times: most branches sit in the hello parsers.
MODES: tuple[Callable[[Record, Any], bytes | None], ...] = (
    _hello,
    _hello,
    _hello,
    _header,
    _length_lie,
    _msg_lie,
    _msg_type,
    _split,
    _inject,
    _dup,
    _drop,
)


def tls_record_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Apply one record or hello edit; None when it cannot apply."""
    if not sniff_tls(data):
        return None
    recs, tail = parse_records(data)
    if not recs:
        return None

    i = rng.randint(0, len(recs) - 1)
    # _drop comes last: it would empty a single-record input.
    new = rng.choice(MODES if len(recs) > 1 else MODES[:-1])(recs[i], rng)
    if new is None:
        return None
    parts = [r.encode() for r in recs]
    parts[i] = new
    out = b"".join(parts) + tail
    return out if out and out != data and len(out) <= max_len else None
