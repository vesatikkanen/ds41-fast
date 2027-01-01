#!/usr/bin/env python3
"""tests/check_early_reads.py on real machine code: the two kernels that read before their wait must fail, and the
same kernels after the repair must pass. early_reads.sass holds only the instructions that decide this. Hand-written
listings test the kernels that wait only once, only in some threads or not at all, and writes under a condition."""
import contextlib
import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_early_reads as check  # noqa: E402

BUFFER = {"p12": "A_scale", "merge": "kv_win_cur_commit"}


def run(lines, *args):
    old, out = sys.stdin, io.StringIO()
    sys.stdin = lines
    try:
        with contextlib.redirect_stdout(out):
            return check.main(list(args)), out.getvalue()
    finally:
        sys.stdin = old


cases = {}
for line in (Path(__file__).resolve().parent / "early_reads.sass").read_text().splitlines():
    if line.startswith("// "):
        title = line[3:]
        cases[title] = []
    else:
        cases[title].append(line)
assert sorted(cases) == sorted(f"{when} {k}" for when in ("before", "after") for k in BUFFER), sorted(cases)

for title, lines in cases.items():
    when, kernel = title.split()
    rc, out = run(lines)
    assert "1 overlapped copies of 1 listed kernels" in out, out
    if when == "before":
        assert rc == 1 and f"{BUFFER[kernel]} read before the wait" in out, out
    else:
        assert rc == 0 and "PASS" in out, out
        # The read is there, and only the wait in front of it makes this pass.
        read = max(i for i, x in enumerate(lines) if "LDG" in x)
        wait = max(i for i, x in enumerate(lines[:read]) if "ACQBULK" in x)
        rc, out = run(lines[:wait] + [lines[wait].replace("ACQBULK", "NOP")] + lines[wait + 1:])
        assert rc == 1 and f"{BUFFER[kernel]} read before the wait" in out, out
    assert run(lines, "--all")[0] == 1, "--all must miss the other kernels"
assert run([])[0] == 1, "no kernel at all must fail"

# Kernels that do not wait on every path, written by hand in the shape of the compiled ones. A read in the body, far
# behind the "nothing to do: wait and leave" at the start, has to be found.
READ = ["LDC.64 R2, c[0x0][0x380]", "LDG.E.128.CONSTANT R4, desc[UR4][R2.64]"]
LEAVE = ["@P0 BRA body", "ACQBULK", "EXIT", "body: NOP"]
FLAG = "_ZN4ds413z2b29z2b_mxfp8_decode_seq16_kernelILb0EEEvPKhS3_"
WARP = "_ZN4ds413z2b29z2b_mxfp8_decode_coop4_kernelILb0EEEvPKhS3_"


def listing(symbol, *parts):
    code, labels = [], {}
    for text in (x for part in parts for x in part):
        label, _, rest = text.rpartition(": ")
        if label:
            labels[label] = len(code) * 16
        code.append(rest)
    for label, at in labels.items():
        code = [re.sub(rf"\b{label}$", hex(at), x) for x in code]
    return [f"Function : {symbol}"] + [f"/*{i * 16:04x}*/ {x} ;" for i, x in enumerate(code)]


def by_flag(early):
    return listing(FLAG, LEAVE, ["MOV R17, RZ", "loop: NOP"], READ if early else [],
                   ["LOP3.LUT P0, RZ, R17, 0xff, RZ, 0xc0, !PT", "@P0 BRA go", "ACQBULK", "MOV R17, 0x1", "go: NOP"],
                   READ, ["@P1 BRA loop", "EXIT"])


def by_warp(says_other, reads, early=(), between=()):
    # Warp 0 waits first, the others wait at the end. says_other: true for the other warps.
    return listing(WARP, LEAVE, [says_other, "@P5 BRA go", *early, "ACQBULK", "go: NOP", says_other, *between,
                                  f"{reads} BRA end"],
                   READ, ["end: NOP", says_other, "@!P5 BRA out", "ACQBULK", "out: EXIT"])


assert run(by_flag(False))[0] == 0
rc, out = run(by_flag(True))
assert rc == 1 and out.count("A_fp8 read before the wait") == 1, out
for other in ("ISETP.NE.U32.AND P5, PT, R51, RZ, PT", "ISETP.GT.U32.AND P5, PT, R51, 0x1f, PT"):
    assert run(by_warp(other, "@P5"))[0] == 0, other
    assert run(by_warp(other, "@P5", READ))[0] == 1, "warp 0 reads before its wait"
    assert run(by_warp(other, "@!P5"))[0] == 1, "the other warps read before their wait"
    for changes in ("R2P PR, R9, 0x7f", "ISETP.NE.AND P5, PT, R9, RZ, PT"):
        assert run(by_warp(other, "@P5", between=[changes]))[0] == 1, f"P5 says something else after {changes}"
    assert run(by_warp(other, "@P5", between=["ISETP.NE.AND P4, PT, R9, RZ, PT"]))[0] == 0, "P5 is still the same"
    # The other warps are known only as long as R51 is the same.
    changed = by_warp(other, "@P5")
    at = next(i for i, x in enumerate(changed) if x.endswith("NOP ;") and i > 5)
    changed[at] = changed[at].replace("NOP", "MOV R51, R9")
    assert run(changed)[0] == 1, "R51 has changed, so the other warps may read before their wait"

# An address that is written under conditions. The write in front of the read counts, unless it cannot have happened.
P12 = "_ZN4ds4112decode_fused36rt_linear_mxfp8_tc_decode_p12_kernelILb1EEEvPKhS3_"
OTHER, BUFFER_AT = "MOV R2, c[0x0][0x3f0]", "MOV R2, c[0x0][0x380]"  # an unlisted parameter and A_fp8


def early(*code):
    rc, out = run(listing(P12, code, ["ACQBULK", "EXIT"]))
    assert rc == ("FAIL" in out), out
    return rc == 1


LOAD = "LDG.E.CONSTANT R4, desc[UR4][R2.64]"
assert early(f"@P0 {OTHER}", f"@P1 {BUFFER_AT}", f"@P0 {LOAD}"), "the nearer write under another condition is skipped"
assert not early(f"@P0 {OTHER}", f"@!P0 {BUFFER_AT}", f"@P0 {LOAD}")
assert not early(BUFFER_AT, f"@P0 {OTHER}", f"@P0 {LOAD}")
assert early(BUFFER_AT, f"@P0 {OTHER}", LOAD)
for changes in ("ISETP.NE.AND P0, PT, R9, RZ, PT", "R2P PR, R9, 0x7f"):
    assert early(BUFFER_AT, f"@P0 {OTHER}", changes, f"@P0 {LOAD}"), "P0 is another condition now"
    assert early(OTHER, f"@!P0 {BUFFER_AT}", changes, f"@P0 {LOAD}"), "P0 is another condition now"
assert early(BUFFER_AT, "@P0 LEA R2, P0, R8, R9, 0x2", f"@P0 {LOAD}"), "the write has changed its own condition"
# Behind a jump its condition is known.
assert not early(BUFFER_AT, f"@!P5 {OTHER}", "@!P5 BRA go", "EXIT", f"go: {LOAD}")
assert early(BUFFER_AT, f"@P5 {OTHER}", "@!P5 BRA go", "EXIT", f"go: {LOAD}")
assert not early(BUFFER_AT, f"@!UP0 {OTHER}", "BRA.U UP0, out", LOAD, "out: NOP")
assert early(BUFFER_AT, f"@UP0 {OTHER}", "BRA.U UP0, out", LOAD, "out: NOP")

# A kernel that polls: its reads have to be inline asm, wherever they are.
POLL = "_ZN4ds4114decode_moe_lpt36rt_moe_decode_w2_lpt_redasync_kernelILi1EEEvPKhS3_"
for load, rc in ((LOAD, 1), ("LDG.E.128 R4, desc[UR4][R2.64]", 1), ("LDG.E.128.STRONG.GPU R4, desc[UR4][R2.64]", 0),
                 ("LDG.E.NA.128 R4, desc[UR4][R2.64]", 0)):
    assert run(listing(POLL, [BUFFER_AT, load, "ACQBULK", "EXIT"]))[0] == rc, load

# What the check cannot judge is at least counted.
lost = listing(P12, [BUFFER_AT, LOAD, "EXIT"])
lead_nowhere = listing(P12, ["LDG.E.CONSTANT R4, desc[UR4][R6.64]", "ACQBULK", "EXIT"])
rc, out = run(lost + lead_nowhere)
assert rc == 0 and "1 copies of listed kernels without a wait, 1 early loads whose address" in out, out
for cuda, (without, unfollowed) in check.LAST_RELEASE.items():
    assert without and unfollowed
    assert not check.grown(cuda, without, unfollowed)
    assert len(check.grown(cuda, without + 1, unfollowed)) == len(check.grown(cuda, without, unfollowed + 1)) == 1
# A copy in REVIEWED does not count, one more of them does, and so does another copy of the same kernel.
ROUTER = "_ZN4ds4112decode_fused51rt_binv_cosched_shared_w1w3_plus_router_p17e_kernelILi8ELi16ELi2ELb0ELb0ELi%dELi8EJ%sEEEvPKhS5_"
picks = sum((listing(ROUTER % (n, "NS_11router_pred8TilePickE"), ["EXIT"]) for n in range(5)), [])
rc, out = run(picks + lead_nowhere)
assert "4 copies without a wait that are in REVIEWED\n1 copies of listed kernels without a wait" in out, out
rc, out = run(listing(ROUTER % (4, ""), ["EXIT"]) + lead_nowhere)
assert "in REVIEWED" not in out and "\n1 copies of listed kernels without a wait" in out, out
rc, out = run(listing("_Z14unknown_kernelPKf", [BUFFER_AT, "ACQBULK", "EXIT"]), "--all")
assert rc == 1 and "_Z14unknown_kernelPKf waits for its predecessor and is not in the list" in out, out
print("PASS early reads: both old kernels fail, both repaired kernels pass, reads in the body are found, "
      "conditions are followed, what cannot be judged is counted")
