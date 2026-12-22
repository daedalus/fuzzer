"""tools/corpus_tls.py: seeds must land on the surface they are built for."""

from __future__ import annotations

import base64
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAX_IN = 16 * 1024
SELECTOR_BASE = 0x80
LIBS = ("libressl", "wolfssl")

_spec = importlib.util.spec_from_file_location("corpus_tls", ROOT / "tools/corpus_tls.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

CERT = b"\x30\x03\x02\x01\x01"
KEY = b"\x30\x03\x02\x01\x02"


def _pem(label: str, der: bytes) -> bytes:
    body = base64.encodebytes(der).decode()
    return f"-----BEGIN {label}-----\n{body}-----END {label}-----\n".encode()


@pytest.fixture
def tree(tmp_path):
    for sub in ("tests", "certs"):
        root = tmp_path / sub
        root.mkdir()
        (root / "pair.pem").write_bytes(_pem("PRIVATE KEY", KEY) + _pem("CERTIFICATE", CERT))
        (root / "ok.der").write_bytes(CERT)
        (root / "big.der").write_bytes(b"\x30" + bytes(MAX_IN))
        (root / "raw.der").write_bytes(b"\x04\x01\x00")
    return tmp_path


@pytest.mark.parametrize("lib", LIBS)
class TestSeeds:
    def test_surfaces_match_target_table(self, lib):
        """An index is corpus format: same names, same order."""
        src = (ROOT / "targets" / f"{lib}_read.c").read_text()
        body = re.search(r"g_binary\[\] = \{(.*?)\n\};", src, re.S).group(1)
        assert re.findall(r"^\s+run_(\w+),", body, re.M) == gen.SURFACES[lib]

    def test_every_surface_has_a_seed(self, lib, tree):
        first = {s[0] for s in gen.build_seeds(lib, tree).values()}
        assert {SELECTOR_BASE + i for i in range(len(gen.SURFACES[lib]))} <= first

    def test_pair_becomes_cert_then_key(self, lib, tree):
        assert CERT + KEY in gen.build_seeds(lib, tree).values()

    def test_seeds_unique_and_capped(self, lib, tree):
        """Adversarial: an oversized file and a foreign tag are dropped."""
        seeds = list(gen.build_seeds(lib, tree).values())
        assert len(seeds) == len(set(seeds))
        assert all(0 < len(s) <= MAX_IN for s in seeds)
        assert b"\x04\x01\x00" not in seeds

    def test_missing_tree_is_an_error(self, lib, tmp_path):
        with pytest.raises(FileNotFoundError, match=f"vendor_{lib}"):
            gen.build_seeds(lib, tmp_path / "absent")


def _cert(issuer: bytes, subject: bytes) -> bytes:
    """Just enough of a certificate to carry its two names."""
    name = {n: gen.der(0x30, gen.der(0x31, n)) for n in (issuer, subject)}
    tbs = gen.der(0xA0, gen.integer(2)) + gen.integer(1) + gen.der(0x30, b"")
    tbs += name[issuer] + gen.der(0x30, b"") + name[subject]
    return gen.der(0x30, gen.der(0x30, tbs))


class TestSynthetic:
    def test_chain_runs_leaf_to_root(self):
        root, mid, leaf = _cert(b"r", b"r"), _cert(b"r", b"m"), _cert(b"m", b"l")
        assert leaf + mid + root in gen.chains([root, leaf, mid])

    def test_chain_loop_terminates(self):
        """Adversarial: two certificates that issue each other."""
        a, b = _cert(b"a", b"b"), _cert(b"b", b"a")
        assert set(gen.chains([a, b])) == {a + b, b + a}

    def test_unrelated_certs_make_no_chain(self):
        """Falsification: no issuer in the set, no chain."""
        assert gen.chains([_cert(b"x", b"l"), _cert(b"y", b"m")]) == []

    @pytest.mark.parametrize("junk", [b"", b"\x30", b"\x30\x84\xff\xff\xff\xff", b"\x30\x80\x00"])
    def test_malformed_cert_is_skipped(self, junk):
        assert gen.chains([junk, junk]) == []

    def test_every_cipher_is_selected(self):
        """LibreSSL's list has over 100 entries; kind 0 is the cipher path."""
        picked = {p[1] for p in gen.payloads("sym") if p[0] == 0}
        assert set(range(150)) <= picked

    def test_ts_request_has_whole_length(self):
        for request in gen.ts_requests():
            assert gen.tlv(request) == (0x30, 4 if len(request) > 257 else 2, len(request))
