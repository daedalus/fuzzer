"""Parametrize ids must not depend on data drawn at import.

gzip.compress(os.urandom(n)) varies in size; with the size in the id, xdist
workers collected different tests and CI aborted.
"""


def _id(config, val):
    return config.hook.pytest_make_parametrize_id(config=config, val=val, argname="data")


def test_regression_long_bytes_id_ignores_size(pytestconfig):
    assert _id(pytestconfig, b"a" * 32796) == _id(pytestconfig, b"a" * 32798)


def test_short_values_keep_the_default_id(pytestconfig):
    assert _id(pytestconfig, b"a" * 32) is None
    assert _id(pytestconfig, "a" * 64) is None
