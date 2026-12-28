"""prev_loc must be loaded by a plain mov, never folded into an ALU op.

Zen 3+ predictive store forwarding was reported not to apply to a load that
shares its macro op with a calculation (hexrat.cc/pages/blog/2026_12_23).
"""

import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SHIM = Path(__file__).parents[1] / "src/fuzzer_tool/adapters/afl_shim.c"


@pytest.mark.skipif(
    platform.machine() != "x86_64" or not (shutil.which("clang") and shutil.which("objdump")),
    reason="needs x86-64, clang and objdump",
)
def test_prev_loc_is_never_a_memory_operand_of_alu(tmp_path):
    so = tmp_path / "shim.so"
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SHIM), "-o", str(so)], check=True)
    asm = subprocess.run(
        ["objdump", "-d", "-M", "intel", "--no-show-raw-insn", str(so)],
        check=True, capture_output=True, text=True,
    ).stdout
    uses = re.findall(r"\t(\w+) +[^\n]*<__afl_prev_loc>", asm)
    assert uses, "no access to __afl_prev_loc found"
    assert set(uses) <= {"mov", "lea"}, uses
