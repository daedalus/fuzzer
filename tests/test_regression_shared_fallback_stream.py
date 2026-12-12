"""Unseeded ``RandPool()`` fallbacks must not mirror each other's stream.

``rng or RandPool()`` seeds every fallback from ``_NO_SEED_FALLBACK``, so
two such consumers draw identical numbers: op pick *i* pairs with seed pick
*i*. Fallbacks use ``get_default_rand_pool()`` (one coordinated stream).
"""

import ast
import pathlib

import pytest

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool, reset_default_rand_pool

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "fuzzer_tool"
WORDS = 64


@pytest.fixture(autouse=True)
def _restore_default_pool():
    """Leave the shared singleton as other tests expect."""
    reset_default_rand_pool()
    yield
    reset_default_rand_pool()


def _is_unseeded_pool(node: ast.AST) -> bool:
    """``RandPool()`` / ``RandPool(seed=None)``: the fixed fallback stream."""
    if not isinstance(node, ast.Call) or ast.unparse(node.func) != "RandPool":
        return False
    args = [*node.args, *(k.value for k in node.keywords)]
    return all(isinstance(a, ast.Constant) and a.value is None for a in args)


def _is_pool_fallback(node: ast.AST) -> bool:
    """``rng or RandPool()`` / ``rng if rng else RandPool()``."""
    if isinstance(node, ast.BoolOp):
        vals = node.values
    elif isinstance(node, ast.IfExp):
        vals = [node.body, node.orelse]
    else:
        return False
    return any(_is_unseeded_pool(v) for v in vals)


def _fallbacks(path: pathlib.Path, root: pathlib.Path = SRC) -> list[str]:
    tree = ast.parse(path.read_text())
    return [
        f"{path.relative_to(root)}:{n.lineno}: {ast.unparse(n)}"
        for n in ast.walk(tree)
        if _is_pool_fallback(n)
    ]


def test_regression_no_unseeded_pool_fallback():
    """Falsification: no ``x or RandPool()`` left in src."""
    hits = [h for p in sorted(SRC.rglob("*.py")) for h in _fallbacks(p)]
    assert hits == []


def test_detector_flags_each_pattern(tmp_path):
    """Adversarial: the scanner catches every fallback form, spares seeded pools."""
    src = (
        "a = rng or RandPool()\n"
        "b = rng if rng else RandPool()\n"
        "c = rng or RandPool(seed=None)\n"
        "d = rng or RandPool(None)\n"
        "e = rng or RandPool(seed)\n"
        "f = rng or RandPool(seed=3)\n"
        "g = RandPool()\n"
    )
    path = tmp_path / "probe.py"
    path.write_text(src)
    lines = sorted({int(h.split(":")[1]) for h in _fallbacks(path, tmp_path)})
    assert lines == [1, 2, 3, 4]  # seeded (5-6) and bare ctor (7) pass


def test_regression_fallback_schedulers_not_mirrored():
    """Two unseeded schedulers must not draw the same words."""
    from fuzzer_tool.core.schedulers.op_uniform import UniformScheduler
    from fuzzer_tool.core.schedulers.seed_uniform import SeedUniformScheduler

    op, seed = UniformScheduler(), SeedUniformScheduler()
    assert op._rng.random_list(WORDS) != seed._rng.random_list(WORDS)


def test_fallback_follows_default_pool():
    """Fallback draws replay under a reseeded default pool (reproducible)."""
    from fuzzer_tool.core.schedulers.seed_diverse import SeedDiverseScheduler

    reset_default_rand_pool(7)
    first = SeedDiverseScheduler()._rng.random_list(WORDS)
    reset_default_rand_pool(7)
    again = SeedDiverseScheduler()._rng.random_list(WORDS)
    assert first == again
    assert SeedDiverseScheduler()._rng is get_default_rand_pool()


def test_explicit_rng_kept():
    """An explicit pool is never replaced by the default."""
    from fuzzer_tool.core.schedulers.seed_uniform import SeedUniformScheduler

    pool = RandPool(seed=3)
    assert SeedUniformScheduler(rng=pool)._rng is pool
