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
    """``RandPool()`` / ``RandPool(seed=None)``: the fixed fallback stream.

    Inspects the *seed* argument only (first positional or ``seed=`` keyword):
    an unseeded pool carrying other options -- ``RandPool(min_entropy=0.5)``,
    ``RandPool(None, min_entropy=0.5)`` -- is still an unseeded fallback.
    Options in any other position never mark the call seeded.
    """
    if not isinstance(node, ast.Call) or ast.unparse(node.func) != "RandPool":
        return False
    if any(k.arg == "seed" for k in node.keywords):
        seed = next(k.value for k in node.keywords if k.arg == "seed")
    elif node.args:
        seed = node.args[0]  # first positional is the seed in every call site
    else:
        return True  # RandPool(): no arguments, unseeded
    return isinstance(seed, ast.Constant) and seed.value is None


def _if_pool_assigns(node: ast.If) -> list[ast.AST]:
    """Values assigned in an ``if`` body: statement-form fallback arms.

    ``if rng is None: x = RandPool()`` (and ``x = y = RandPool()``) are the
    statement equivalents of ``x = rng or RandPool()``; without them a future
    fallback written as an if-statement evaded the detector entirely.
    """
    return [
        stmt.value
        for stmt in node.body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.AST)
    ]


def _fallback_arms(node: ast.AST) -> list[ast.AST]:
    """Sub-expressions a fallback may hide in.

    BoolOp (``rng or RandPool()``), IfExp (``rng if rng else RandPool()``)
    and ast.If (``if rng is None: x = RandPool()``) all count.
    """
    if isinstance(node, ast.BoolOp):
        return list(node.values)
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    if isinstance(node, ast.If):
        return _if_pool_assigns(node)
    return []


def _is_pool_fallback(node: ast.AST) -> bool:
    """True when *node* is an arm holding an unseeded ``RandPool()`` fallback."""
    return any(_is_unseeded_pool(v) for v in _fallback_arms(node))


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
    """Adversarial: the scanner catches every fallback form, spares seeded pools.

    Lines 1-4: the expression forms, as before. Lines 5-6: the statement
    form (``if``-guarded assignment), which used to evade the detector
    because it is an ``ast.If``, not a BoolOp/IfExp. Lines 9-10: unseeded
    pools carrying other options still count (the seed argument is what
    matters, not every argument). Lines 7-8, 11-13: seeded or non-pool
    values must pass.
    """
    src = (
        "a = rng or RandPool()\n"  # 1 BoolOp
        "b = rng if rng else RandPool()\n"  # 2 IfExp
        "c = rng or RandPool(seed=None)\n"  # 3 keyword None
        "d = rng or RandPool(None)\n"  # 4 positional None
        "if rng is None:\n"
        "    e = RandPool()\n"  # 5 statement form
        "if not rng:\n"
        "    f = RandPool(seed=None)\n"  # 6 statement, keyword
        "g = rng or RandPool(seed)\n"  # 7 seeded name
        "h = rng or RandPool(seed=3)\n"  # 8 seeded literal
        "i = RandPool()\n"  # 9 bare ctor, no fallback
        "j = RandPool(min_entropy=0.5)\n"  # 10 options, unseeded (no fallback)
        "k = rng or RandPool(None, min_entropy=0.5)\n"  # 11 unseeded + options, fallback
        "if rng is None:\n"
        "    l = 3\n"  # 12 if without a pool
        "m = rng or RandPool(seed=None, min_hinf=0.5)\n"  # 13 unseeded + options, fallback
    )
    path = tmp_path / "probe.py"
    path.write_text(src)
    lines = sorted({int(h.split(":")[1]) for h in _fallbacks(path, tmp_path)})
    # Source lines 5 and 7 are the if-statements (their bodies are 6 and 8);
    # 13 and 16 are the unseeded-with-options fallbacks. Spared: 9-10
    # (seeded), 11-12 (bare ctor: no fallback arm), 14-15 (if without a pool).
    assert lines == [1, 2, 3, 4, 5, 7, 13, 16], lines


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
