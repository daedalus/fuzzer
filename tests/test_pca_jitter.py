"""Corpus-conditioned PCA jitter operator (``core/mutations/pca_jitter.py``).

Project the input into the content model's latent space, perturb along the
corpus's own principal directions, reconstruct, and write back only into
offsets the format table marks ``data`` (magic/length/crc/padding untouched).

Handover: ``docs/handover/handover_content_density_port_2026-12-14.md`` (C2).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from fuzzer_tool.core.content_density import ContentDensity
from fuzzer_tool.core.mutations.pca_jitter import (
    MIN_LEN,
    FieldSpan,
    JitterScale,
    pca_jitter,
)
from tests.support.scripted_rng import ScriptedRng

LENGTH = 32


def _corpus(n, start=0):
    """Structured seeds: fixed header, varying byte, small-alphabet filler."""
    x = (start or 1) & 0xFFFFFFFF
    out = []
    for _ in range(n):
        vals = []
        for _ in range(LENGTH):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= x >> 17
            x ^= (x << 5) & 0xFFFFFFFF
            vals.append(x)
        out.append(b"HDR" + bytes([vals[0] & 0xFF]) + bytes(v & 0x0F for v in vals[1:]))
    return out


@pytest.fixture
def model():
    m = ContentDensity()
    assert m.fit(_corpus(48), ScriptedRng())
    return m


FIELDS = [
    FieldSpan(0, 3, "magic"),
    FieldSpan(3, 1, "length"),
    FieldSpan(4, 4, "crc"),
    FieldSpan(8, 16, "data"),
    FieldSpan(24, 8, "padding"),
]

DATA_LO, DATA_HI = 8, 24


def _rng():
    return ScriptedRng(randoms=[0.25, 0.5, 0.75, 0.125], choice_idxs=[1])


class TestDeclines:
    def test_short_data(self, model):
        assert pca_jitter(b"\x00" * (MIN_LEN - 1), model, _rng(), FIELDS) is None

    def test_unfitted_model(self):
        assert pca_jitter(b"\x00" * LENGTH, ContentDensity(), _rng(), FIELDS) is None

    def test_no_fields(self, model):
        assert pca_jitter(b"\x00" * LENGTH, model, _rng(), None) is None
        assert pca_jitter(b"\x00" * LENGTH, model, _rng(), []) is None

    def test_no_data_field(self, model):
        fields = [FieldSpan(0, 4, "magic"), FieldSpan(4, 4, "crc")]
        assert pca_jitter(b"\x00" * LENGTH, model, _rng(), fields) is None

    def test_data_field_outside_input(self, model):
        fields = [FieldSpan(1000, 10, "data")]
        assert pca_jitter(b"\x00" * LENGTH, model, _rng(), fields) is None


class TestInvariants:
    @pytest.mark.parametrize("length", [MIN_LEN, 16, LENGTH, 300])
    def test_length_preserved(self, model, length):
        data = _corpus(1)[0] * 10
        out = pca_jitter(data[:length], model, _rng(), FIELDS)
        assert out is None or len(out) == length

    def test_protected_fields_untouched(self, model):
        data = _corpus(1)[0]
        out = pca_jitter(data, model, _rng(), FIELDS)
        assert out is not None
        for i, byte in enumerate(out):
            if not DATA_LO <= i < DATA_HI:
                assert byte == data[i], i

    def test_data_field_changes(self, model):
        data = _corpus(1)[0]
        out = pca_jitter(data, model, _rng(), FIELDS)
        assert out is not None and out != data

    def test_dict_fields_accepted(self, model):
        fields = [
            {"offset": 0, "width": 3, "field_type": "magic"},
            {"offset": 8, "width": 16, "field_type": "data"},
        ]
        assert pca_jitter(_corpus(1)[0], model, _rng(), fields) is not None

    def test_never_raises_on_garbage(self, model):
        garbage = [
            None,
            42,
            [FieldSpan(-5, 100, "data")],
            [FieldSpan(0, 10**9, "data")],
            [FieldSpan(0, 4, "unknown")],
            [SimpleNamespace(offset=0, width=4, field_type="data")],
            [{"offset": "x", "width": 2, "field_type": "data"}],
        ]
        for fields in garbage:
            out = pca_jitter(b"", model, _rng(), fields)
            assert out is None or isinstance(out, bytes)


class TestExactOutput:
    def test_scripted_draw_is_reproducible(self, model):
        data = _corpus(3)[1]
        first = pca_jitter(data, model, _rng(), FIELDS)
        second = pca_jitter(data, model, _rng(), FIELDS)
        assert first == second

    def test_scale_enum_values(self):
        assert (JitterScale.SMALL.value, JitterScale.MEDIUM.value, JitterScale.LARGE.value) == (
            0.5,
            1.0,
            2.0,
        )

    def test_arithmetic_matches_box_muller(self, model):
        """Expected bytes derived from the Box-Muller formula, not from the op."""
        data = _corpus(3)[1]
        scale = JitterScale.LARGE
        z0 = model.project(data)
        pairs = (z0.size + 1) // 2
        uniforms = [0.25, 0.5] * pairs
        normals = []
        for i in range(pairs):
            u1, u2 = uniforms[2 * i], uniforms[2 * i + 1]
            radius = math.sqrt(-2.0 * math.log1p(-u1))
            normals += [radius * math.cos(2 * math.pi * u2), radius * math.sin(2 * math.pi * u2)]
        expected_z = z0 + scale.value * model.component_sigma() * np.array(normals[: z0.size])
        recon = np.frombuffer(model.reconstruct(expected_z), dtype=np.uint8)
        expected = bytearray(data)
        expected[DATA_LO:DATA_HI] = recon[DATA_LO:DATA_HI].tobytes()
        rng = ScriptedRng(randoms=uniforms)
        assert pca_jitter(data, model, rng, FIELDS, scale) == bytes(expected)


class TestRegistryGate:
    def _f(self, fitted=True, learner=True, data_field=True):
        model = ContentDensity()
        if fitted:
            model.fit(_corpus(48), ScriptedRng())
        hypotheses = [FieldSpan(0, 4, "magic")]
        if data_field:
            hypotheses.append(FieldSpan(8, 16, "data"))
        return SimpleNamespace(
            _content_novelty=SimpleNamespace(model=model),
            _format_learner=SimpleNamespace(hypotheses=hypotheses) if learner else None,
        )

    def test_available_with_model_and_data_field(self):
        from fuzzer_tool.core.operator_registry import _pca_jitter_available

        assert _pca_jitter_available(self._f(), b"\x00" * LENGTH)

    @pytest.mark.parametrize(
        "kwargs",
        [{"fitted": False}, {"learner": False}, {"data_field": False}],
    )
    def test_unavailable_without_model_or_table(self, kwargs):
        from fuzzer_tool.core.operator_registry import _pca_jitter_available

        assert not _pca_jitter_available(self._f(**kwargs), b"\x00" * LENGTH)

    def test_unavailable_on_short_input(self):
        from fuzzer_tool.core.operator_registry import _pca_jitter_available

        assert not _pca_jitter_available(self._f(), b"\x00" * (MIN_LEN - 1))

    def test_registered_under_structural(self):
        from fuzzer_tool.core.operator_registry import REGISTRY

        assert "pca_jitter" in REGISTRY.names()
        spec = next(s for s in REGISTRY.specs() if s.name == "pca_jitter")
        assert spec.category == "structural"
        assert spec.available is not None
