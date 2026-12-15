"""Small valid seeds: JPEG XL codestream, JP2, Matroska."""

from __future__ import annotations

import struct

from fuzzer_tool.core.mutations.webm import _encode_size_vint

# libjxl 32x32 modular lossless codestream (ffmpeg libjxl).
JXL = bytes.fromhex(
    "ff0a4740240802010094034b2834169e6f0a1f050505a5140528b001b131064f558c8d468cc128ac91c6188327c698bce405c204e8d23100c0ce75fd825b02bae3ebba37ef146b03000027e01eec4f9dc11eecd3bec1be05010000b06da4ff53d703e0d71cc07bfff6bff77bbff7db9d7abf7730680300eceff6ff0f4cfdf9050a08a1a08a4050014e830bbc0903663c3ba709a70b941d1d39cbb6aba93d4b563c3be79a0e4c455fe6672ab0c39a0b4b8a9694e50b4a2a77a88a861887920b96efa5d9005af440c9a19500eb48dc01b5bc9a2c8e60c315c0ec4a4798588feb35a5bd06415a60bbe9713969d5a18c3b00"
)
JXL_SIG = b"\xff\x0a"


def box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + typ + payload


def _marker(code: int, body: bytes) -> bytes:
    return b"\xff" + bytes([code]) + struct.pack(">H", 2 + len(body)) + body


def j2k() -> bytes:
    siz = struct.pack(">HIIIIIIIIH", 0, 8, 8, 0, 0, 8, 8, 0, 0, 1) + bytes([7, 1, 1])
    cod = bytes([0, 0]) + struct.pack(">H", 1) + bytes([0, 1, 4, 4, 0, 1])
    qcd = bytes([0x40, 0x40, 0x48, 0x48, 0x50])
    tile = struct.pack(">HIBB", 0, 14 + 2 + 4, 0, 1) + b"\xff\x93" + bytes(4)
    return (
        b"\xff\x4f"
        + _marker(0x51, siz)
        + _marker(0x52, cod)
        + _marker(0x5C, qcd)
        + b"\xff\x90\x00\x0a"
        + tile
        + b"\xff\xd9"
    )


def jp2() -> bytes:
    ihdr = box(b"ihdr", struct.pack(">IIHBBBB", 8, 8, 1, 7, 7, 0, 0))
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 17))
    return (
        b"\x00\x00\x00\x0cjP  \r\n\x87\n"
        + box(b"ftyp", b"jp2 " + bytes(4) + b"jp2 ")
        + box(b"jp2h", ihdr + colr)
        + box(b"jp2c", j2k())
    )


def el(elem_id: int, payload: bytes) -> bytes:
    raw = elem_id.to_bytes((elem_id.bit_length() + 7) // 8, "big")
    return raw + _encode_size_vint(len(payload)) + payload


def mkv() -> bytes:
    head = el(0x1A45DFA3, el(0x4282, b"matroska"))
    entry = el(0xAE, el(0xD7, b"\x01") + el(0x83, b"\x01") + el(0x86, b"V_VP8"))
    cluster = el(0x1F43B675, el(0xE7, b"\x00") + el(0xA3, bytes([0x81, 0, 0, 0x80, 0])))
    seek = el(0x114D9B74, el(0x4DBB, el(0x53AB, bytes.fromhex("1F43B675")) + el(0x53AC, b"\x10")))
    seg = el(0x18538067, seek + el(0x1654AE6B, entry) + cluster)
    return head + seg
