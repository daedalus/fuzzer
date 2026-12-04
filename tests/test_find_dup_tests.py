"""tools/find_dup_tests.py: identical-body test detection."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import find_dup_tests as fdt  # noqa: E402


def _write(root: Path, name: str, src: str) -> Path:
    path = root / name
    path.write_text(textwrap.dedent(src))
    return path


def _names(groups) -> list[set[str]]:
    return [{h.name for h in g} for g in groups]


def test_docstring_and_comment_do_not_split_a_group(tmp_path):
    """Falsification: only the docstring/comments differ -> one group."""
    _write(
        tmp_path,
        "test_a.py",
        '''
        def test_one():
            """Doc A."""
            assert 1 + 1 == 2  # comment

        class TestX:
            def test_two(self):
                """Doc B."""
                assert 1 + 1 == 2
        ''',
    )

    groups = fdt.find_dups([tmp_path])

    assert _names(groups) == [{"test_one", "test_two"}]


def test_different_literal_is_not_a_duplicate(tmp_path):
    """Falsification: one changed constant must split the pair."""
    _write(tmp_path, "test_a.py", "def test_one():\n    assert f(1)\n")
    _write(tmp_path, "test_b.py", "def test_one():\n    assert f(2)\n")

    assert fdt.find_dups([tmp_path]) == []


def test_params_and_decorators_are_part_of_identity(tmp_path):
    """Same body, different fixtures/parametrize -> different tests."""
    _write(
        tmp_path,
        "test_a.py",
        """
        import pytest

        def test_one(tmp_path):
            assert g()

        @pytest.mark.slow
        def test_two():
            assert g()

        def test_three():
            assert g()
        """,
    )

    assert fdt.find_dups([tmp_path]) == []


def test_adversarial_stubs_helpers_and_bad_files(tmp_path):
    """Adversarial: pass-only stubs, non-test helpers and an unparsable file
    produce no groups and no crash."""
    _write(
        tmp_path,
        "test_a.py",
        """
        def test_stub_a():
            '''Stub.'''
            pass

        def test_stub_b():
            pass

        def helper_a():
            return 1

        def helper_b():
            return 1
        """,
    )
    _write(tmp_path, "test_broken.py", "def test_x(:\n")
    _write(tmp_path, "conftest.py", "def test_c():\n    assert h()\n")

    assert fdt.find_dups([tmp_path]) == []


def test_hits_carry_location_and_largest_group_first(tmp_path):
    _write(
        tmp_path,
        "test_a.py",
        """
        def test_small_a():
            assert a()

        def test_small_b():
            assert a()

        def test_big_a():
            x = b()
            assert x

        def test_big_b():
            x = b()
            assert x
        """,
    )

    groups = fdt.find_dups([tmp_path])

    assert _names(groups) == [{"test_big_a", "test_big_b"}, {"test_small_a", "test_small_b"}]
    first = groups[0][0]
    assert first.path.name == "test_a.py"
    assert first.line == 8
    assert first.size == 2


# -- Sourcery review of PR #104 -------------------------------------------------
def test_regression_self_by_cls(tmp_path):
    """Identical `self.helper()` bodies in different classes call different helpers."""
    _write(
        tmp_path,
        "test_a.py",
        """
        class TestA:
            def test_one(self):
                assert self.helper()

        class TestB:
            def test_two(self):
                assert self.helper()
        """,
    )
    assert fdt.find_dups([tmp_path]) == []


def test_regression_async_split(tmp_path):
    _write(
        tmp_path,
        "test_a.py",
        """
        def test_one():
            assert f()

        async def test_two():
            assert f()
        """,
    )
    assert fdt.find_dups([tmp_path]) == []


def test_regression_self_fixture(tmp_path):
    """A module-level `self` parameter is a fixture, not a receiver."""
    _write(
        tmp_path,
        "test_a.py",
        """
        def test_one(self):
            assert f()

        def test_two():
            assert f()
        """,
    )
    assert fdt.find_dups([tmp_path]) == []


def test_regression_enc_cookie(tmp_path):
    (tmp_path / "test_latin.py").write_bytes(
        b"# -*- coding: latin-1 -*-\ndef test_one():\n    assert f('\xe9')\n"
    )
    _write(tmp_path, "test_b.py", "def test_two():\n    assert g()\n")
    assert fdt.find_dups([tmp_path]) == []  # scanned, no abort


def test_regression_uncollected(tmp_path):
    _write(
        tmp_path,
        "test_a.py",
        """
        class Helper:  # not Test*: pytest does not collect it
            def test_one(self):
                assert f()

        def test_two():
            assert f()

        def outer():
            class TestNested:  # inside a function: never collected
                def test_three(self):
                    assert f()
        """,
    )
    assert fdt.find_dups([tmp_path]) == []


def test_regression_test_false(tmp_path):
    """A ``Test*`` class with ``__test__ = False`` is not collected."""
    _write(
        tmp_path,
        "test_a.py",
        """
        class TestOff:
            __test__ = False

            def test_one(self):
                assert f()

        def test_two():
            assert f()
        """,
    )
    assert fdt.find_dups([tmp_path]) == []


def test_regression_init_class(tmp_path):
    """A ``Test*`` class defining ``__init__`` is not collected; nested ones neither."""
    _write(
        tmp_path,
        "test_a.py",
        """
        class TestInit:
            def __init__(self):
                self.x = 1

            def test_one(self):
                assert f()

            class TestInner:
                def test_three(self):
                    assert f()

        class TestOn:
            __test__ = True  # adversarial: explicit True is still collected

            def test_four(self):
                assert g()

        def test_two():
            assert f()

        def test_five():
            assert g()
        """,
    )
    assert _names(fdt.find_dups([tmp_path])) == [{"test_four", "test_five"}]


def test_regression_roots_once(tmp_path):
    path = _write(tmp_path, "test_a.py", "def test_one():\n    assert f()\n")
    assert fdt.find_dups([tmp_path, path, tmp_path]) == []


def test_method_matches_module(tmp_path):
    """Control: a method not using self still matches its module-level copy."""
    _write(
        tmp_path,
        "test_a.py",
        """
        def test_one():
            assert f()

        class TestX:
            def test_two(self):
                assert f()
        """,
    )
    assert _names(fdt.find_dups([tmp_path])) == [{"test_one", "test_two"}]
