"""S-box integrity findings in the SARIF log (``fuzz --sarif``)."""

from __future__ import annotations

import json
from argparse import Namespace

from fuzzer_tool.cli.commands import _fuzz_sarif
from fuzzer_tool.core import sarif
from fuzzer_tool.core.sarif import SBOX_RULE, SRCROOT, build_sarif
from fuzzer_tool.core.sbox_integrity import SboxFinding, describe
from fuzzer_tool.services.sarif_export import export_sarif

LIB = "/usr/lib/libfoo.so.1"
SRC = "/work/proj"


def _finding(image: str = LIB, offset: int = 0x1A40, name: str = "aes") -> SboxFinding:
    return SboxFinding(image, name, offset, (0x10,), False, 6, 4)


def _crash(cluster: str) -> dict:
    return {"sanitizer": "AddressSanitizer", "error_type": "SEGV", "cluster_id": cluster}


def _results(doc: dict) -> list[dict]:
    return doc["runs"][0]["results"]


def test_finding_becomes_result():
    f = _finding()

    (res,) = _results(build_sarif([], "", [f]))

    assert res["ruleId"] == SBOX_RULE
    assert res["level"] == "error"
    assert res["message"]["text"] == describe(f)
    phys = res["locations"][0]["physicalLocation"]
    assert phys == {
        "artifactLocation": {"uri": f"file://{LIB}"},
        "region": {"byteOffset": f.offset},
    }
    assert res["properties"] == {
        "table": "aes",
        "entries": [0x10],
        "bijective": False,
        "uniformity": 6,
        "ref_uniformity": 4,
    }


def test_one_rule_findings_before_crashes():
    doc = build_sarif([_crash("c1")], "", [_finding(offset=1), _finding(offset=2)])

    rules = [r["id"] for r in doc["runs"][0]["tool"]["driver"]["rules"]]
    assert rules.count(SBOX_RULE) == 1
    assert [r["ruleId"] for r in _results(doc)] == [SBOX_RULE, SBOX_RULE, "AddressSanitizer/SEGV"]
    assert (
        len({r["partialFingerprints"][sarif.SBOX_FINGERPRINT_KEY] for r in _results(doc)[:2]}) == 2
    )


def test_falsify_no_findings_leaves_log_unchanged():
    crashes = [_crash("c1"), _crash("c2")]
    control = build_sarif(crashes, SRC)

    assert build_sarif(crashes, SRC) == control  # A/A: the builder is deterministic
    assert build_sarif(crashes, SRC, []) == control


def test_adversarial_image_under_src_root_is_relative():
    (res,) = _results(build_sarif([], SRC, [_finding(image=f"{SRC}/build/t")]))

    loc = res["locations"][0]["physicalLocation"]["artifactLocation"]
    assert loc == {"uri": "build/t", "uriBaseId": SRCROOT}


def test_adversarial_findings_share_the_result_cap(monkeypatch):
    monkeypatch.setattr(sarif, "MAX_RESULTS", 2)

    doc = build_sarif([_crash("c1"), _crash("c2"), _crash("c3")], "", [_finding()])

    assert [r["ruleId"] for r in _results(doc)] == [SBOX_RULE, "AddressSanitizer/SEGV"]


def test_export_counts_findings(tmp_path):
    out = tmp_path / "s.sarif"

    assert export_sarif(tmp_path, out, "", [_finding()]) == 1
    assert _results(json.loads(out.read_text()))[0]["ruleId"] == SBOX_RULE


def test_fuzz_sarif_passes_fuzzer_findings(tmp_path, capsys):
    out = tmp_path / "f.sarif"
    args = Namespace(sarif=str(out), sarif_src_root="")
    fuzzer = Namespace(sbox_findings=[_finding()])

    _fuzz_sarif(args, fuzzer, str(tmp_path / "crashes"))

    assert _results(json.loads(out.read_text()))[0]["ruleId"] == SBOX_RULE
    assert "1 result" in capsys.readouterr().out


def test_falsify_fuzz_sarif_without_flag_writes_nothing(tmp_path):
    _fuzz_sarif(Namespace(sarif=None), Namespace(sbox_findings=[_finding()]), str(tmp_path))

    assert list(tmp_path.iterdir()) == []
