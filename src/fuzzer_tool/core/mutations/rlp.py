"""Structure-aware RLP (Recursive Length Prefix) mutator.

RLP is Ethereum's serialization (Yellow Paper, Appendix B)::

    value                  encoding
    0x00..0x7f             the byte itself
    string, len <= 55      0x80 + len, then bytes
    string, len > 55       0xb7 + len(len), len big-endian, then bytes
    list, payload <= 55    0xc0 + len, then items
    list, payload > 55     0xf7 + len(len), len big-endian, then items

The encoder follows trezor-firmware's ``core/src/trezor/crypto/rlp.py``
(``STRING_HEADER_BYTE`` / ``LIST_HEADER_BYTE``, minimal big-endian integer
payloads, no header for a one-byte string below 0x80).

Parsing keeps every header verbatim in :class:`RLPNode`, so
``serialize_rlp(parse_rlp(data))`` is ``data`` even for non-canonical
encodings; a mutation can rewrite one header without disturbing the rest.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import cast

from fuzzer_tool.core.mutations.generic import MAX_NEST_DEPTH, _swap_pair
from fuzzer_tool.core.rand_pool import RandPool

STRING_HEADER_BYTE = 0x80
LIST_HEADER_BYTE = 0xC0
SHORT_LEN_MAX = 55
SINGLE_BYTE_MAX = 0x7F
LEN_BYTES_MAX = 8
INT_BYTES_MAX = 64

# Plausible parser traps written by _mutate_header: empty, one-byte,
# short/long boundary, overlong length, all-ones length.
STRING_HEADERS = (b"\x80", b"\x81", b"\x82", b"\xb7", b"\xb8", b"\xb9", b"\xbf", b"\xff")
LIST_HEADERS = (b"\xc0", b"\xc1", b"\xc2", b"\xf7", b"\xf8", b"\xf9", b"\xff")
EDGE_BYTES = (0x00, 0x01, 0x02, 0x03, 0x7F, 0x80, 0x81, 0xB7, 0xB8, 0xBF, 0xC0, 0xF7, 0xF8, 0xFF)

RANDOM_DEPTH_MAX = 4
RANDOM_CHILDREN_MAX = 8
RANDOM_LEAF_MAX = 16
# Odds as (K, N), drawn as randint(0, N - 1) < K: a bounded draw keeps the
# operator enumerable, random() < p does not.
LIST_ODDS = (3, 5)
CONTINUE_ODDS = (7, 10)


@dataclass
class RLPNode:
    """One RLP item: its header verbatim plus a leaf payload or list children.

    ``children is None`` distinguishes a string from an empty list.
    """

    header: bytes
    payload: bytes | None = None
    children: list[RLPNode] | None = None

    @property
    def is_list(self) -> bool:
        return self.children is not None


class RLPStream(list[RLPNode]):
    """Top-level items plus the trailing bytes no item consumed."""

    def __init__(self, iterable: Iterable[RLPNode] = (), remainder: bytes = b"") -> None:
        super().__init__(iterable)
        self.remainder = bytes(remainder)


# ── encoder (trezor rlp.py semantics) ───────────────────────────────────────


def _byte_size(x: int) -> int:
    """Bytes needed for *x* big-endian; 0 for x == 0 (trezor semantics)."""
    if x < 0:
        raise ValueError("only unsigned ints are supported")
    for exp in range(INT_BYTES_MAX):
        if x < 0x100**exp:
            return exp
    raise ValueError("int is too large")


def int_to_bytes(x: int) -> bytes:
    """Minimal big-endian payload of *x*; zero is empty."""
    return x.to_bytes(_byte_size(x), "big")


def _make_header(payload_len: int, is_list: bool, data: bytes | None = None) -> bytes:
    """Header for *payload_len*: none for one byte below 0x80, short or long."""
    if not is_list and payload_len == 1 and data and data[0] <= SINGLE_BYTE_MAX:
        return b""

    base = LIST_HEADER_BYTE if is_list else STRING_HEADER_BYTE
    if payload_len <= SHORT_LEN_MAX:
        return bytes((base + payload_len,))

    encoded = int_to_bytes(payload_len)
    return bytes((base + SHORT_LEN_MAX + len(encoded),)) + encoded


def header_length(payload_len: int, data: bytes | None = None) -> int:
    """Encoded header size of a string payload (trezor's header_length)."""
    return len(_make_header(payload_len, False, data))


def _data_of(item: object) -> bytes:
    """Leaf payload of an int or bytes-like item."""
    if isinstance(item, int):
        return int_to_bytes(item)
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    raise TypeError(f"unsupported RLP item: {type(item).__name__}")


def item_length(item: object) -> int:
    """Encoded size of an int, bytes-like or list item."""
    if isinstance(item, list):
        payload_len = sum(item_length(i) for i in item)
        return len(_make_header(payload_len, True)) + payload_len
    data = _data_of(item)
    return len(_make_header(len(data), False, data)) + len(data)


def encode_rlp(item: object) -> bytes:
    """Canonical RLP encoding of an int, bytes-like or list item."""
    if isinstance(item, list):
        payload = b"".join(encode_rlp(i) for i in item)
        return _make_header(len(payload), True) + payload
    data = _data_of(item)
    return _make_header(len(data), False, data) + data


# ── parser (headers kept verbatim) ───────────────────────────────────────────


def _read_long(
    data: bytes, pos: int, end: int, n: int, is_list: bool
) -> tuple[bool, int, int] | None:
    """Long-form header: *n* big-endian length bytes after the tag."""
    if n > LEN_BYTES_MAX or pos + 1 + n > end:
        return None
    payload_len = int.from_bytes(data[pos + 1 : pos + 1 + n], "big")
    return is_list, pos + 1 + n, payload_len


def _read_header(data: bytes, pos: int, end: int) -> tuple[bool, int, int] | None:
    """(is_list, payload_start, payload_len) for the header at *pos*."""
    if pos >= end:
        return None
    head = data[pos]
    if head < STRING_HEADER_BYTE:
        return False, pos, 1  # the byte is its own payload
    if head <= 0xB7:
        return False, pos + 1, head - STRING_HEADER_BYTE
    if head <= 0xBF:
        return _read_long(data, pos, end, head - 0xB7, False)
    if head <= 0xF7:
        return True, pos + 1, head - LIST_HEADER_BYTE
    return _read_long(data, pos, end, head - 0xF7, True)


def _read_item(data: bytes, pos: int, end: int, depth: int = 0) -> tuple[RLPNode, int] | None:
    """Parse one item at *pos* -> (node, next_pos), or None if incomplete."""
    head = _read_header(data, pos, end)
    if head is None:
        return None
    is_list, start, payload_len = head
    stop = start + payload_len
    if stop > end:
        return None

    header = bytes(data[pos:start])
    # Past the cap, keep the payload opaque: bounded recursion and a
    # lossless round trip (header + payload are the original bytes).
    if not is_list or depth >= MAX_NEST_DEPTH:
        return RLPNode(header, payload=bytes(data[start:stop])), stop

    children: list[RLPNode] = []
    while start < stop:
        got = _read_item(data, start, stop, depth + 1)
        if got is None:
            return None
        child, start = got
        children.append(child)
    return RLPNode(header, children=children), stop


def parse_rlp(data: bytes) -> RLPStream | None:
    """Parse a stream of RLP items; None when not even one item is complete.

    Trailing bytes after the last complete item are kept in
    :attr:`RLPStream.remainder` so a round trip never loses input.
    """
    data = bytes(data)
    if not data:
        return None
    items: list[RLPNode] = []
    pos = 0
    while pos < len(data):
        got = _read_item(data, pos, len(data))
        if got is None:
            break
        item, pos = got
        items.append(item)
    if not items:
        return None
    return RLPStream(items, data[pos:])


def _serialize_node(node: RLPNode) -> bytes:
    if node.children is None:
        return node.header + (node.payload or b"")
    return node.header + b"".join(_serialize_node(c) for c in node.children)


def serialize_rlp(stream: Iterable[RLPNode]) -> bytes:
    """Encode a parsed stream; byte-identical to the input when unmutated."""
    out = bytearray()
    for node in stream:
        out.extend(_serialize_node(node))
    out.extend(getattr(stream, "remainder", b""))
    return bytes(out)


def sniff_rlp(data: bytes) -> bool:
    """A list-rooted RLP stream that consumes the whole buffer.

    RLP has no magic and a short string root is a single byte for any ASCII
    input, so only the list header (0xc0..0xff) is a useful gate.
    """
    if not data or data[0] < LIST_HEADER_BYTE:
        return False
    stream = parse_rlp(data)
    return stream is not None and not stream.remainder


# ── tree helpers ────────────────────────────────────────────────────────────


def _leaves(nodes: Iterable[RLPNode]) -> Iterator[RLPNode]:
    for node in nodes:
        if node.children is None:
            yield node
        else:
            yield from _leaves(node.children)


def _walk(nodes: Iterable[RLPNode]) -> Iterator[RLPNode]:
    for node in nodes:
        yield node
        if node.children is not None:
            yield from _walk(node.children)


def _slots(stream: RLPStream) -> Iterator[tuple[list[RLPNode], int]]:
    """(container, index) for every node; container is the stream or a children list."""
    pending: list[tuple[list[RLPNode], int]] = [(stream, i) for i in range(len(stream))]
    while pending:
        container, index = pending.pop()
        yield container, index
        children = container[index].children
        if children is not None:
            pending.extend((children, i) for i in range(len(children)))


def _hit(rng: RandPool, odds: tuple[int, int]) -> bool:
    """True K times in N for *odds* = (K, N)."""
    hits, sides = odds
    return rng.randint(0, sides - 1) < hits


def _payload_len(node: RLPNode) -> int:
    if node.children is None:
        return len(node.payload or b"")
    return sum(len(_serialize_node(c)) for c in node.children)


def _repair(node: RLPNode) -> None:
    """Rewrite *node*'s header canonically, bottom-up."""
    if node.children is None:
        payload = node.payload or b""
        node.header = _make_header(len(payload), False, payload)
        return
    for child in node.children:
        _repair(child)
    node.header = _make_header(sum(len(_serialize_node(c)) for c in node.children), True)


def _repair_all(stream: RLPStream) -> None:
    for node in stream:
        _repair(node)


# ── mutator ─────────────────────────────────────────────────────────────────


class RlpMutator:
    """Structure-aware RLP mutator.

    Ops that repair headers emit valid RLP; header-only and truncating ops
    deliberately emit malformed lengths, which is what a parser must survive.
    """

    OPS = (
        "_mutate_leaf",
        "_mutate_header",
        "_resize_leaf",
        "_edit_children",
        "_nest",
        "_flatten",
        "_append_item",
        "_truncate",
        "_canonicalize",
        "_generate_random_rlp",
    )

    def __init__(self, seed: int | None = None) -> None:
        # One pool per mutator, as in the sibling formats; a caller's ``rng=``
        # wins for that call.
        self._rng = RandPool(seed=seed)

    def mutate(self, data: bytes, max_len: int = 4096, rng: RandPool | None = None) -> bytes:
        self._rng = rng if rng is not None else self._rng
        stream = parse_rlp(data)
        if stream is None:
            return self._generate_random_rlp(max_len=max_len, rng=self._rng)[:max_len]
        ops = [getattr(self, name) for name in self.OPS]
        op = cast("Callable[[RLPStream, int], bytes]", self._rng.choice(ops))
        return op(stream, max_len)[:max_len]

    def _mutate_leaf(self, stream: RLPStream, _max_len: int) -> bytes:
        """Edit one leaf payload; half the time keep its stale header."""
        leaves = list(_leaves(stream))
        if not leaves:
            return serialize_rlp(stream)
        leaf = cast("RLPNode", self._rng.choice(leaves))
        raw = bytearray(leaf.payload or b"")
        if not raw:
            raw.extend(self._rng.randbytes(self._rng.randint(1, 8)))
        elif self._rng.randint(0, 1) == 0:
            raw[self._rng.randint(0, len(raw) - 1)] = cast("int", self._rng.choice(EDGE_BYTES))
        elif self._rng.randint(0, 1) == 0:
            del raw[self._rng.randint(0, len(raw) - 1)]
        else:
            raw.insert(self._rng.randint(0, len(raw)), self._rng.randint(0, 0xFF))
        leaf.payload = bytes(raw)
        if self._rng.randint(0, 1) == 0:
            _repair(leaf)  # ancestors may keep a stale length: on purpose
        return serialize_rlp(stream)

    def _mutate_header(self, stream: RLPStream, _max_len: int) -> bytes:
        """Rewrite one header: canonical, overlong, or a boundary trap."""
        nodes = list(_walk(stream))
        if not nodes:
            return serialize_rlp(stream)
        node = cast("RLPNode", self._rng.choice(nodes))
        if self._rng.randint(0, 1) == 0:
            node.header = _make_header(_payload_len(node), node.is_list, node.payload)
        else:
            headers = LIST_HEADERS if node.is_list else STRING_HEADERS
            node.header = cast("bytes", self._rng.choice(headers))
        return serialize_rlp(stream)

    def _resize_leaf(self, stream: RLPStream, _max_len: int) -> bytes:
        """Grow or shrink one leaf payload, then re-canonicalize the tree."""
        leaves = list(_leaves(stream))
        if not leaves:
            return serialize_rlp(stream)
        leaf = cast("RLPNode", self._rng.choice(leaves))
        raw = leaf.payload or b""
        if raw and self._rng.randint(0, 1) == 0:
            raw = raw[: self._rng.randint(0, len(raw))]
        else:
            raw += self._rng.randbytes(self._rng.randint(1, RANDOM_LEAF_MAX))
        leaf.payload = raw
        _repair_all(stream)
        return serialize_rlp(stream)

    def _edit_children(self, stream: RLPStream, _max_len: int) -> bytes:
        """Delete, duplicate or swap one child of a non-empty list."""
        lists = [n.children for n in _walk(stream) if n.children]
        if not lists:
            return serialize_rlp(stream)
        children = cast("list[RLPNode]", self._rng.choice(lists))
        action = self._rng.randint(0, 2)
        if action == 0:
            del children[self._rng.randint(0, len(children) - 1)]
        elif action == 1:
            index = self._rng.randint(0, len(children) - 1)
            children.insert(index, copy.deepcopy(children[index]))
        elif (pair := _swap_pair(len(children), self._rng)) is not None:  # type: ignore[no-untyped-call]
            i, j = pair
            children[i], children[j] = children[j], children[i]
        _repair_all(stream)
        return serialize_rlp(stream)

    def _nest(self, stream: RLPStream, _max_len: int) -> bytes:
        """Wrap one node in a fresh list."""
        slots = list(_slots(stream))
        if not slots:
            return serialize_rlp(stream)
        container, index = cast("tuple[list[RLPNode], int]", self._rng.choice(slots))
        node = container[index]
        container[index] = RLPNode(_make_header(_payload_len(node), True), children=[node])
        _repair_all(stream)
        return serialize_rlp(stream)

    def _flatten(self, stream: RLPStream, _max_len: int) -> bytes:
        """Replace a list by one child, or splice its children into the parent."""
        slots = [(c, i, kids) for c, i in _slots(stream) if (kids := c[i].children)]
        if not slots:
            return serialize_rlp(stream)
        container, index, children = cast(
            "tuple[list[RLPNode], int, list[RLPNode]]", self._rng.choice(slots)
        )
        if self._rng.randint(0, 1) == 0:
            container[index] = children[self._rng.randint(0, len(children) - 1)]
        else:
            container[index : index + 1] = children
        _repair_all(stream)
        return serialize_rlp(stream)

    def _append_item(self, stream: RLPStream, max_len: int) -> bytes:
        stream.append(self._random_node(0, max(1, max_len)))
        return serialize_rlp(stream)

    def _truncate(self, stream: RLPStream, _max_len: int) -> bytes:
        raw = serialize_rlp(stream)
        return raw[: self._rng.randint(0, len(raw))]

    def _canonicalize(self, stream: RLPStream, _max_len: int) -> bytes:
        _repair_all(stream)
        return serialize_rlp(stream)

    def _random_node(self, depth: int, budget: int) -> RLPNode:
        rng = self._rng
        if depth >= RANDOM_DEPTH_MAX or budget <= 1 or not _hit(rng, LIST_ODDS):
            size = rng.randint(0, min(RANDOM_LEAF_MAX, max(0, budget - 1)))
            payload = rng.randbytes(size)
            return RLPNode(_make_header(size, False, payload), payload=payload)

        children: list[RLPNode] = []
        remaining = budget - 1
        while remaining > 0 and len(children) < RANDOM_CHILDREN_MAX:
            if children and not _hit(rng, CONTINUE_ODDS):
                break
            child = self._random_node(depth + 1, remaining)
            size = len(_serialize_node(child))
            if size > remaining:
                break
            children.append(child)
            remaining -= size
        payload_len = sum(len(_serialize_node(c)) for c in children)
        return RLPNode(_make_header(payload_len, True), children=children)

    def _generate_random_rlp(
        self, _items: object = None, max_len: int = 4096, rng: RandPool | None = None
    ) -> bytes:
        """Generate a random RLP stream.

        *_items* is a vestigial slot that also takes max_len positionally,
        the same overload bmp/gzip/jpeg/protobuf generators handle.
        """
        if isinstance(_items, int):
            max_len = _items
        self._rng = rng if rng is not None else self._rng
        stream = RLPStream()
        for _ in range(self._rng.randint(1, 3)):
            stream.append(self._random_node(0, max(1, max_len)))
        return serialize_rlp(stream)[:max_len]
