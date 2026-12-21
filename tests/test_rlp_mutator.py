"""RLP (Recursive Length Prefix) structure-aware mutator.

The encoder side ports trezor-firmware's ``core/src/trezor/crypto/rlp.py``
semantics: minimal big-endian integer payloads, ``0x80``/``0xC0`` header bases,
and no header for a one-byte string below ``0x80``. The parser keeps headers
verbatim so parse -> serialize is byte-identical even when non-canonical.
"""

import pytest

from fuzzer_tool.core.rand_pool import RandPool

# Canonical vectors: Ethereum Yellow Paper Appendix B / RLP spec examples.
# (item, encoding); the first three groups are the wiki's own examples.
VECTORS = [
    (b"", b"\x80"),
    (b"dog", b"\x83dog"),
    (b"\x00", b"\x00"),
    (b"\x0f", b"\x0f"),
    (b"\x04\x00", b"\x82\x04\x00"),
    (0, b"\x80"),
    (15, b"\x0f"),
    (1024, b"\x82\x04\x00"),
    ([], b"\xc0"),
    ([b"cat", b"dog"], b"\xc8\x83cat\x83dog"),
    ([[], [[]], [[], [[]]]], b"\xc7\xc0\xc1\xc0\xc3\xc0\xc1\xc0"),
    (b"a" * 56, b"\xb8\x38" + b"a" * 56),
    ([b"a" * 55], b"\xf8\x38\xb7" + b"a" * 55),
]

SEED = b"\xc8\x83cat\x83dog"


class TestEncoder:
    """Ported trezor encoder semantics."""

    @pytest.mark.parametrize("item,encoded", VECTORS)
    def test_vector(self, item, encoded):
        from fuzzer_tool.core.mutations.rlp import encode_rlp, item_length

        assert encode_rlp(item) == encoded
        if not isinstance(item, list) or item:
            assert item_length(item) == len(encoded)

    def test_falsification_single_byte_boundary(self):
        """The no-header path is only for one byte < 0x80, never for lists.

        A shared header helper that keys on payload length alone emits
        ``b"\\x7f"`` for the list ``[b"\\x7f"]`` too -- invalid RLP.
        """
        from fuzzer_tool.core.mutations.rlp import encode_rlp

        assert encode_rlp(b"\x7f") == b"\x7f"
        assert encode_rlp(b"\x80") == b"\x81\x80"
        assert encode_rlp([b"\x7f"]) == b"\xc1\x7f"
        assert encode_rlp([b"\x80"]) == b"\xc2\x81\x80"

    def test_falsification_short_long_boundary(self):
        """55 bytes is short form, 56 is long form, for strings and lists."""
        from fuzzer_tool.core.mutations.rlp import (
            LIST_HEADER_BYTE,
            STRING_HEADER_BYTE,
            encode_rlp,
        )

        assert encode_rlp(b"a" * 55)[0] == STRING_HEADER_BYTE + 55
        assert encode_rlp(b"a" * 56)[:2] == b"\xb8\x38"
        # 54-byte string encodes to 55 bytes, the longest short list payload.
        assert encode_rlp([b"a" * 54])[0] == LIST_HEADER_BYTE + 55
        assert encode_rlp([b"a" * 55])[:2] == b"\xf8\x38"

    def test_byte_size(self):
        from fuzzer_tool.core.mutations.rlp import _byte_size

        assert _byte_size(0) == 0
        assert _byte_size(255) == 1
        assert _byte_size(256) == 2
        assert _byte_size(2**64 - 1) == 8
        assert _byte_size(2**64) == 9
        with pytest.raises(ValueError):
            _byte_size(256**64)  # more than INT_BYTES_MAX length bytes
        with pytest.raises(ValueError):
            _byte_size(-1)

    def test_header_length_agrees_with_encoder(self):
        from fuzzer_tool.core.mutations.rlp import header_length

        assert header_length(0) == 1
        assert header_length(55) == 1
        assert header_length(56) == 2
        assert header_length(256) == 3
        assert header_length(1, b"\x7f") == 0
        assert header_length(1, b"\x80") == 1


class TestParser:
    @pytest.mark.parametrize("_item,encoded", VECTORS)
    def test_roundtrip_canonical(self, _item, encoded):
        from fuzzer_tool.core.mutations.rlp import parse_rlp, serialize_rlp

        stream = parse_rlp(encoded)
        assert stream is not None
        assert serialize_rlp(stream) == encoded

    def test_structure(self):
        from fuzzer_tool.core.mutations.rlp import parse_rlp

        stream = parse_rlp(SEED)
        assert stream is not None and len(stream) == 1
        root = stream[0]
        assert root.is_list and root.children is not None
        assert [c.payload for c in root.children] == [b"cat", b"dog"]

    @pytest.mark.parametrize(
        "data",
        [
            b"\x81\x05",  # single byte 0x05 in the long-ish short-string form
            b"\xb8\x01A",  # long-string form for a 1-byte payload
            b"\xb9\x00\x01A",  # leading zero in the length
            b"\xc1\x80",  # list holding an empty string
        ],
    )
    def test_noncanonical_is_preserved_verbatim(self, data):
        from fuzzer_tool.core.mutations.rlp import parse_rlp, serialize_rlp

        stream = parse_rlp(data)
        assert stream is not None
        assert serialize_rlp(stream) == data

    def test_trailing_remainder_is_preserved(self):
        from fuzzer_tool.core.mutations.rlp import parse_rlp, serialize_rlp

        data = b"\x83dog\x83"  # valid item, then a truncated header
        stream = parse_rlp(data)
        assert stream is not None
        assert len(stream) == 1
        assert stream.remainder == b"\x83"
        assert serialize_rlp(stream) == data

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"\x83do",  # truncated string
            b"\xc2\x83a",  # list whose child overruns the payload
            b"\xc3\x80",  # list payload longer than its children consume
            b"\xb8",  # long form without the length byte
        ],
    )
    def test_rejects_incomplete(self, data):
        from fuzzer_tool.core.mutations.rlp import parse_rlp

        assert parse_rlp(data) is None

    def test_length_bomb_does_not_allocate(self):
        """An 8-byte length of 2**64-1 must be refused by bounds, not read."""
        from fuzzer_tool.core.mutations.rlp import parse_rlp

        assert parse_rlp(b"\xbf" + b"\xff" * 8) is None
        assert parse_rlp(b"\xff" + b"\xff" * 8) is None

    def test_depth_bomb_is_opaque_and_lossless(self):
        """Nesting past the cap becomes an opaque leaf: no RecursionError,
        and the bytes still round-trip exactly."""
        from fuzzer_tool.core.mutations.rlp import encode_rlp, parse_rlp, serialize_rlp

        item = b"x"
        for _ in range(1500):
            item = encode_rlp([item])
        stream = parse_rlp(item)
        assert stream is not None
        assert serialize_rlp(stream) == item


class TestSniffer:
    def test_accepts_list_root(self):
        from fuzzer_tool.core.mutations.rlp import sniff_rlp

        assert sniff_rlp(SEED)
        assert sniff_rlp(b"\xc0")
        assert sniff_rlp(b"\xc1\x80")

    def test_declines_string_root_and_junk(self):
        from fuzzer_tool.core.mutations.rlp import sniff_rlp

        assert not sniff_rlp(b"")
        assert not sniff_rlp(b"dog")
        assert not sniff_rlp(b"\x83dog")  # string root: too weak a signal
        assert not sniff_rlp(b"\xc8\x83cat")  # truncated
        assert not sniff_rlp(b"\xc2\x83a")  # child overruns
        assert not sniff_rlp(b"\xc1\x80\x83")  # trailing truncated header

    @pytest.mark.parametrize("data", [b"", b"\x00", b"\xbf", b"\xff", b"\xff" * 8])
    def test_never_raises_on_short_input(self, data):
        from fuzzer_tool.core.mutations.rlp import sniff_rlp

        assert sniff_rlp(data) in (True, False)


class TestMutator:
    def test_diversity(self):
        from fuzzer_tool.core.mutations.rlp import RlpMutator

        rng = RandPool(seed=42)
        outputs = {RlpMutator().mutate(SEED, max_len=4096, rng=rng) for _ in range(60)}
        assert len(outputs) > 1

    def test_deterministic_with_seeded_pool(self):
        from fuzzer_tool.core.mutations.rlp import RlpMutator

        a = RlpMutator().mutate(SEED, max_len=4096, rng=RandPool(seed=11))
        b = RlpMutator().mutate(SEED, max_len=4096, rng=RandPool(seed=11))
        assert a == b

    @pytest.mark.parametrize("cap", [1, 2, 3, 16, 64])
    def test_respects_max_len(self, cap):
        from fuzzer_tool.core.mutations.rlp import RlpMutator

        mut = RlpMutator(seed=1)
        for _ in range(20):
            out = mut.mutate(SEED, max_len=cap, rng=RandPool(seed=7))
            assert isinstance(out, bytes)
            assert len(out) <= cap

    @pytest.mark.parametrize(
        "data", [b"", b"\x80", b"\xc0", b"\xff", b"\x81", b"\xb8", b"\xc1", b"\xbf"]
    )
    def test_never_raises_on_degenerate_input(self, data):
        from fuzzer_tool.core.mutations.rlp import RlpMutator

        out = RlpMutator(seed=1).mutate(data, max_len=4096, rng=RandPool(seed=1))
        assert isinstance(out, bytes)

    @pytest.mark.parametrize(
        "op",
        [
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
        ],
    )
    def test_every_op_runs(self, op):
        from fuzzer_tool.core.mutations.rlp import RlpMutator, parse_rlp

        mut = RlpMutator(seed=3)
        mut._rng = RandPool(seed=3)
        stream = parse_rlp(SEED)
        assert stream is not None
        out = getattr(mut, op)(stream, 4096)
        assert isinstance(out, bytes)
        assert len(out) <= 4096

    def test_generator_honours_positional_cap(self):
        from fuzzer_tool.core.mutations.rlp import RlpMutator

        gen = RlpMutator()._generate_random_rlp
        assert len(gen(64, rng=RandPool(seed=1))) == len(gen(max_len=64, rng=RandPool(seed=1)))
        assert len(gen(64, rng=RandPool(seed=1))) <= 64
