"""tools/corpus_openssl.py: seeds must land on the surface they are built for."""

from __future__ import annotations

import base64
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "targets" / "openssl_read.c"
MAX_IN = 16 * 1024

_spec = importlib.util.spec_from_file_location("corpus_openssl", ROOT / "tools/corpus_openssl.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

CERT = b"\x30\x03\x02\x01\x01"
KEY = b"\x30\x03\x02\x01\x02"


def _pem(label: str, der: bytes, header: bytes = b"") -> bytes:
    name = label.encode()
    body = header + base64.encodebytes(der)
    return b"-----BEGIN " + name + b"-----\n" + body + b"-----END " + name + b"-----\n"


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "openssl" / "test"
    root.mkdir(parents=True)
    (root / "pair.pem").write_bytes(_pem("PRIVATE KEY", KEY) + _pem("CERTIFICATE", CERT))
    (root / "enc.pem").write_bytes(
        _pem(
            "RSA PRIVATE KEY", b"\x99" * 16, b"Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,00\n\n"
        )
    )
    (root / "ok.der").write_bytes(CERT)
    (root / "big.der").write_bytes(b"\x30" + b"\x00" * MAX_IN)
    (root / "x.cnf").write_bytes(b"[a]\nb=c\n")
    return root.parent


def test_pair_becomes_cert_then_key(tree):
    """The target takes the stream's first cert as leaf, then its key."""
    assert CERT + KEY in gen.build_seeds(tree).values()


def test_selectors_match_target_table():
    """SURFACES mirrors g_binary[] in order: an index is corpus format."""
    body = re.search(r"g_binary\[\] = \{(.*?)\n\};", TARGET.read_text(), re.S).group(1)
    table = re.findall(r"^\s+(?:run_|ossl_h_)(\w+),", body, re.M)
    assert table == gen.SURFACES


def test_every_surface_has_a_seed(tree):
    first = {s[0] for s in gen.build_seeds(tree).values()}
    assert {gen.SELECTOR_BASE + i for i in range(len(gen.SURFACES))} <= first


def test_falsify_no_duplicates(tree):
    seeds = list(gen.build_seeds(tree).values())
    assert len(seeds) == len(set(seeds))


def test_adversarial_oversize_and_encrypted(tree):
    """Past the target's cap: dropped. Ciphertext is not DER: PEM form only."""
    seeds = gen.build_seeds(tree).values()
    assert all(0 < len(s) <= MAX_IN for s in seeds)
    assert b"\x99" * 16 not in seeds
    assert any(b"ENCRYPTED" in s for s in seeds)


def test_adversarial_missing_tree(tmp_path):
    with pytest.raises(FileNotFoundError):
        gen.build_seeds(tmp_path / "absent")


def test_kdf_vector_becomes_text_seed(tmp_path):
    (tmp_path / "evpkdf_x.txt").write_text(
        "KDF = HKDF\nCtrl.digest = digest:SHA256\nCtrl.key = hexkey:00ff\nOutput = aabbcc\n\n# note\n"
    )
    assert gen.kdf_seeds(tmp_path) == [b"\x03\x00\x03HKDF\ndigest:SHA256\nhexkey:00ff"]


def test_tls_record_seeds_parse_as_hellos(tree):
    """Without a parseable hello in the corpus tls_record_mutate has no input."""
    from fuzzer_tool.core.mutations.tls_record import parse_hello, parse_records

    seeds = gen.tls_record_seeds()
    assert set(seeds) <= set(gen.build_seeds(tree).values())
    for seed in seeds:
        recs, tail = parse_records(seed)
        hello = parse_hello(recs[0])
        assert not tail and hello is not None and hello.exts
        assert hello.encode() == recs[0].body
