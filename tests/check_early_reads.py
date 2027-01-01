#!/usr/bin/env python3
"""cuobjdump -sass <binary> | python3 tests/check_early_reads.py [--all [13.5|13.0]]

Fails if a kernel that is launched before its predecessor has finished reads a buffer of that predecessor
in front of its own wait. The compiler may move a __ldg over the wait, and also a plain read through a
`const T* __restrict__` parameter. CUDA 13.0 and 13.5 have done that. Use prim::ld_awaited for such a read.

A pass is no proof. It does not see:
- buffers that are not listed in AWAITED or POLLED, and kernels without any wait for their predecessor;
- a missing wait for cp.async inside a kernel. A cp.async that starts too early counts as a read;
- whether a poll of a counter or flag in memory is right and stands in front of the read. Kernels in POLLED have to
  read with inline asm, which the compiler does not move; that the poll comes first is not checked;
- a read whose address it cannot follow: a pointer from shared memory (kv_win_cur in the split attention), from the
  stack or from a table in memory. --all counts them, but not if a parameter is part of the address as well: a pointer
  from shared memory plus an index from a parameter is neither counted nor reported;
- whether the "already waited" flag of the kernels in WAIT_ONCE is right: any `if (x) wait;` counts as its test.
It does not know the launch order: a listed buffer that an earlier kernel has long finished also counts.

The buffers are named like the kernel's parameters; their offsets are computed from the headers.
--all is for the whole library of one CUDA version. Then every listed kernel has to be in it and to read every listed
buffer, a kernel with a wait has to be listed, and the numbers in LAST_RELEASE must not grow.
Copies in REVIEWED do not count.

To do:
- --all should fail if an overlapped copy of the P12 kernel can release its successor before its own wait.
  qtail_place_kernel relies on that order (see NOT_CHECKED);
- LAST_RELEASE should hold the numbers of each kernel, not the sum: one that grows can hide behind one that shrinks.
"""
import functools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRST_ARG = 0x380
SIZES = {"int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "float": 4, "uint64_t": 8, "size_t": 8, "bool": 1}
# Structs passed by value, aligned to 8: size and the pointer fields that AWAITED names as Struct.field.
STRUCTS = {"Rows": (40, {"Rows.x_norms": 0}), "PackedBf16DeviceView": (56, {}),
           "DsparkExpertWait": (112, {"Wait.d_state": 8})}

ACT = ("A_fp8", "A_scale")
EXPERT = ("x_fp8", "x_scale")
ROUTE = ("expert_rows", "pair_rw", "expert_offs", "active_exp", "d_num_active")  # written by the router kernel
W2 = ("act_fp8", "act_scale")
RING = ("ctrl", "ds")  # the state of the ring, written by its previous kernel
AWAITED = {
    "rt_linear_mxfp8_tc_decode_p12_kernel": ACT,
    "rt_fused_qkv_shard_mxfp8_p12_kernel": ACT,
    "rt_fused_qkv_post_norms_pdl_p15i_kernel": ("ag_buf",),
    "z2b_mxfp8_decode_tide_sma_kernel": ACT,
    "z2b_mxfp8_decode_wide_allwarp_kernel": ACT,
    "z2b_mxfp8_decode_woa_atomic_quant_kernel": ACT,
    "z2b_mxfp8_decode_coop4_kernel": ACT,
    "z2b_mxfp8_decode_seq16_kernel": ACT,
    "z2b_rides_idx_wqb_plus_iw_kernel": ("qr_fp8", "qr_sc"),
    "rt_shared_w1w3_swiglu_quant_144cta_p12_kernel": ACT,
    "rt_rides_shared_w1w3_plus_router_kernel": ACT + ("X_bf16",),
    "rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel": ACT + ("X_bf16",),
    "p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel": ACT + ("X_bf16",),
    "rt_router_gemv_p12_kernel": ("X",),
    "rt_router_rides_96cta_fused_kernel": ("X",),
    "rt_router_topk6_csr_pdl_p15i_kernel": ("raw_scores",),
    "rt_router_merge_top6_csr_pdl_p15i_kernel": ("ag_top6",),
    "p20d_cert_router_screen_gemv_96cta_kernel": ("X_bf16",),
    "p20d_cert_router_screen_standalone_kernel": ("X_bf16",),
    "p20d_cert_router_rescore_topk6_csr_kernel": ("d_surv_mask", "d_cand_eids", "d_cand_cnt"),
    "rt_moe_decode_w1w3_p13c_k32pp_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_p15i_k16seq_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_lpt_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w1w3_lpt_redasync_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w2_fast_p13c_kernel": W2,
    "rt_moe_decode_w2_wormhole_p15o_kernel": W2,
    "lctx_csa2_flash_decode_cqsp_splitk_kernel": ("Q_local",),
    "lctx_csa2_flash_split_merge_pdl_kernel": ("split_o", "split_ml", "kv_win_cur_commit"),
    "lctx_resolve_topk_phys_rows_pdl_kernel": ("comp_topk", "comp_topk_n"),
    "rt_mhc_post_update_phase1_96t_p15i_kernel": ("sub_out_ptr",),
    "rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel": ("x_raw_tmp", "sq_h4_8", "sq_x_8"),
    "rt_mhc_post_update_rsqrt_premix_256t_p12_kernel": ("sub_out_ptr",),
    "rt_mhc_pre_mix_rmsnorm_kernel": ("h4",),
    "router_shared_ldg256": ("a", "sa", "x"),
    "rt_moe_decode_lpt_fused_kernel": EXPERT + ROUTE,
    "rt_moe_decode_w2_lpt_lockfree_kernel": W2,
    "rt_idx_weights_proj_cpasync_p12_kernel": ("X",),
    "score_kernel": ("iw",),
    "select_kernel": ("scores",),
    "ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel": ("self_f32",),
    "ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel": ("self_f32",),
    "ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel": ("self_f32",),
    "dspark_router_warp_pdl_kernel": ("x",),
    "dspark_router_topk3_csr_pdl_kernel": ("raw_scores",),
    "dspark_moe_w1w3_fused_pdl_kernel": EXPERT,
    "rt_cert_int8_xnorm_init_kernel": ("X",),
    "g16_seed_kernel": ("X", "cand"),
    "g16_seed_packed12_kernel": ("X", "cand"),
    "g16_stage1_kernel": ("X", "Rows.x_norms"),
    "g16_stage2_kernel": ("X", "Rows.x_norms", "y1", "best_lb", "ids1", "masks1", "n_surv"),
    "g16_exact_kernel": ("X", "ids", "masks", "n_surv"),
    "g16_exact_packed12_kernel": ("X", "ids", "masks", "n_surv"),
    "g16_filter_wide_kernel": ("ub1", "best_lb"),
    "g16_merge_kernel": ("gathered",),
    "g16_final_kernel": ("scores", "ids", "n_surv", "Rows.x_norms"),
    "g16d_select_kernel": ("Y",),
    "g16d_refine_tc_kernel": ("X",),
    "g16d_refine_gemv_kernel": ("X",),
    "p17c_cert_int8_m16_fused_pass1_kernel": ("X",),
    "p17c_cert_int8_bounds_from_yhat_kernel": ("yhat_all",),
    "p17c_cert_filter_f32_m16_kernel": ("coarse_ub_f32", "best_lb"),
    "rt_cert_int8_rescore_part_kernel": ("X", "surv_ids", "surv_masks", "n_surv"),
    "rt_cert_int8_rescore_final_kernel": ("part_score", "part_id"),
    "rt_lm_head_pack_arg_cands_kernel": ("scores", "ids"),
    "dspark_moe_w2_compact_pdl_kernel": W2 + ("expert_offs", "active_exp", "d_num_active", "expert_rows", "pair_slot",
                                              "sh_act_fp8", "sh_act_sc"),
    "dspark_expert_wait_kernel": ("Wait.d_state", "active_exp", "num_active"),
    "rt_capture_last_hidden_kernel": ("h4",),
    "ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel": RING + ("h4_in",),
    "ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel": RING + ("h4_in",),
    "ds41_ring_wormhole_2wave_unpack_kernel": RING,
    "ds41_ring_wormhole_2wave_wait_1warp_kernel": RING,
    "ds41_ring_wormhole_begin_op_kernel": RING,
    "ds41_ring_wormhole_unpack_reduce_kernel": RING,
    "ds41_ring_wormhole_wait_waves_1warp_kernel": RING,
    "qtail_submit_kernel": RING + ("tails",),
}
# These poll a counter for each expert and wait only at their end. The reads of these buffers have to be inline asm,
# everywhere in the kernel. In the machine code that is .STRONG or .NA: a __ldg or a plain read has neither.
POLLED = {"rt_moe_decode_w2_lpt_redasync_kernel": W2}
# Kernels with a wait and nothing to check, and why.
NOT_CHECKED = {
    # Three Sparks. Reads the ring state in front of its wait on purpose: qtail_submit has finished by then, because
    # the wq_b kernel in between releases this one only after its own wait. The wait at the end is for that wq_b.
    "qtail_place_kernel",
}
# (copies of listed kernels without a wait, early loads whose address leads to no parameter) of the last release.
# Copies without a wait are built on purpose. More of them can mean that a copy has lost its wait: look.
# v0.22.0: unfollowed early loads grew solely in POLLED rt_moe_decode_w2_lpt_redasync_kernel (1015 -> 1593 on 13.5,
# +570 on 13.0) from decode_row_scales_24_fast reading immutable W2 weight scale descriptors via computed pointer;
# all awaited act_fp8/act_scale reads in that kernel stay inline-asm .STRONG/.NA (0 early reads).
LAST_RELEASE = {"13.5": (761, 2365), "13.0": (761, 2383)}  # v0.22.0
# Copies without a wait that are newer than LAST_RELEASE and were read one by one: a part of their symbol and how many
# there are. They do not count as grown, one more does. The next release puts them into LAST_RELEASE.
REVIEWED = {
    # The router kernel that corrects its scores and picks the experts of the next layer. It never overlaps: a copy with
    # such a LAST object does not compile with a wait, and its only launcher returns an error if an overlapped start is
    # asked for and has a plain launch otherwise. So the kernel that writes X_bf16 has finished; the part of the
    # kernel that reads A_fp8 and A_scale is not launched. <8 rows, 16 rows> x <4, 5 blocks per SM>.
    "rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel": ("11router_pred8TilePick", 4),
    # Non-overlapped 128-slot twin of the existing 64-slot copy (used only when DS41_MAX_SLOTS > 64 without PDL).
    # The overlapped <true, 128> copy keeps its PDL wait and passes early-read checking.
    "rt_lm_head_pack_arg_cands_kernel": ("ILb0ELi128E", 1),
    # Non-overlapped M-first wide wq_b copies (M > 32, my >= 2, USE_PDL=false, M_FIRST=true in ds41_decode_fused.cuh,
    # instantiated in both engine and tp4_runtime TUs). Launched only with a plain <<<dim3(my, N/16, 1), 256, 0, stream>>>
    # launch (never programmatic stream serialization / PDL), so its predecessor has always completed before reading A_fp8/A_scale.
    "rt_linear_mxfp8_tc_decode_p12_kernel": ("ILb1ELi4ELi2ELi8ELi2ELi1ELi512ELb0ELi64ELNS0_9DenseLoadE0ELb1EE", 2),
    # Non-overlapped M16=true twin of router_shared_ldg256<PDL=false, M16=true> (m > 8, instantiated in both TUs).
    # Launched only through launch_pdl_kernel<false>; the overlapped <true, true> copies keep ACQBULK and pass 0 early reads.
    "router_shared_ldg256": ("ILb0ELb1EE", 2),
}
# These wait at the first use, behind an "already waited" flag. The way around the wait is not followed.
WAIT_ONCE = {
    "z2b_mxfp8_decode_seq16_kernel",
    "rt_moe_decode_w2_fast_p13c_kernel", "rt_moe_decode_w2_wormhole_p15o_kernel",
}
# Here only warp 0 waits in front of the reads, and only warp 0 reads. Both compare the same register.
BY_WARP = {"z2b_mxfp8_decode_coop4_kernel"}

FUNCTION = re.compile(r"Function :\s*(\S+)")
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
PREDICATE = re.compile(r"^@!?U?P\w+\s+")
REGISTER = re.compile(r"(?<!\w)(UR|R)(\d+)")
ARGUMENT = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
LOAD = re.compile(r"(LDG|LD|LDGSTS)(\.|$)")
NO_RESULT = ("ST", "BRA", "BRX", "JMP", "EXIT", "BAR", "MEMBAR", "LDGSTS", "CALL", "RET", "NOP", "BSSY", "BSYNC",
             "BREAK", "WARPSYNC", "ACQBULK", "PREEXIT", "KILL", "BPT", "YIELD", "CCTL", "PLOP", "UPLOP")


@functools.lru_cache(None)
def table_of_offsets():
    sources = [p.read_text(errors="replace") for d in ("include", "src") for p in sorted((ROOT / d).rglob("*.cu*"))]
    return {k: offsets(k, names, sources) for k, names in {**AWAITED, **POLLED}.items()}


def offsets(kernel, names, sources):
    """Byte offsets of the named pointer parameters, from the kernel's definition."""
    for text in sources:
        at = re.search(r"\bvoid\s+(?:__launch_bounds__\([^)]*\)\s*)?" + kernel + r"\s*\(", text)
        if not at:
            continue
        found, off = {}, FIRST_ARG
        for arg in re.sub(r"//[^\n]*", "", text[at.end():at.end() + 6000]).split(","):
            arg = arg.replace("__restrict__", "").replace("const ", "").split("=")[0].strip()
            if "*" in arg:
                off = (off + 7) & ~7
                name = re.match(r"\w+", arg.split("*")[-1].strip())
                if name and name[0] in names:
                    found[off] = name[0]
                off += 8
            elif arg and arg.split()[0].split("::")[-1] in STRUCTS:
                off = (off + 7) & ~7
                size, fields = STRUCTS[arg.split()[0].split("::")[-1]]
                found.update({off + at: field for field, at in fields.items() if field in names})
                off += size
            else:
                size = SIZES.get(arg.split()[0] if arg else "")
                if not size:
                    break
                off = ((off + size - 1) & ~(size - 1)) + size
            if len(found) == len(names):
                return found
        sys.exit(f"FAIL {kernel}: cannot find the parameters {names}, correct AWAITED")
    sys.exit(f"FAIL {kernel}: no definition in the headers, correct AWAITED")


@functools.lru_cache(None)
def kernel_name(symbol):
    # A mangled name is its length and the name. In "N_129rt_..." the length is 29, the 1 belongs to the namespace.
    for m in re.finditer(r"\d+", symbol):
        for first in range(m.start(), m.end()):
            name = symbol[m.end():m.end() + int(symbol[first:m.end()])]
            if name in AWAITED or name in POLLED or name in NOT_CHECKED:
                return name
    return None


def functions(lines, strangers=None):
    """The listed kernels in the listing. Symbols of others that wait go to strangers."""
    name, code, symbol = None, [], None
    for line in lines:
        head = FUNCTION.search(line)
        if head:
            if name:
                yield name, code
            symbol = head[1]
            name, code = symbol if kernel_name(symbol) else None, []
        elif name:
            m = LINE.search(line)
            if m:
                code.append((int(m[1], 16), m[2]))
        elif strangers is not None and "ACQBULK" in line:
            strangers.add(symbol)
    if name:
        yield name, code


def split(text):
    parts = PREDICATE.sub("", text).split(None, 1)
    return parts[0], ([x.strip() for x in re.split(r",(?![^\[]*\])", parts[1])] if len(parts) > 1 else [])


def flow(code):
    index = {addr: i for i, (addr, _) in enumerate(code)}
    after, before = [], [[] for _ in code]
    everywhere = list(range(len(code)))  # for an unknown target
    for i, (_, text) in enumerate(code):
        op = split(text)[0]
        guarded = bool(PREDICATE.match(text))
        ahead = [i + 1] if i + 1 < len(code) else []
        if op.startswith(("BRA", "JMP", "CALL")):
            m = re.findall(r"0x([0-9a-f]+)", text)
            target = index.get(int(m[-1], 16)) if m else None
            both = guarded or op.startswith("CALL") or ".DIV" in op or ".CONV" in op or re.search(r"\bU?P\d", text)
            ahead = everywhere if target is None else [target] + (ahead if both else [])
        elif op.startswith("BRX"):
            ahead = everywhere
        elif op.startswith(("EXIT", "RET", "KILL")):
            ahead = ahead if guarded else []
        after.append(ahead)
    for i, targets in enumerate(after):
        for j in targets:
            before[j].append(i)
    return after, before


def effect(text):
    """(registers written, registers read, arguments read) of an instruction that computes an address."""
    op, args = split(text)
    if not args or op.startswith(NO_RESULT) or "SETP" in op:
        return (), (), ()
    i = 0
    while i < len(args) and re.fullmatch(r"!?U?PT?\d*", args[i]):
        i += 1
    m = re.fullmatch(r"(UR|R)(\d+)", args[i]) if i < len(args) else None
    if not m:
        return (), (), ()
    count = 4 if ".128" in op else 2 if ".64" in op or "WIDE" in op else 1
    written = tuple((m[1], int(m[2]) + j) for j in range(count))
    if re.match(r"(LDG|LD|LDS|LDL|SULD|TLD|SHFL)(\.|$)|ATOM", op):
        return written, (), ()
    rest = " ".join(args[i + 1:])
    return written, tuple((k, int(n)) for k, n in REGISTER.findall(rest)), \
        tuple(int(x, 16) for x in ARGUMENT.findall(rest))


@functools.lru_cache(None)
def conditions(text):
    """(condition of the instruction, condition of its jump, target, the predicates it may write) or None."""
    guard = re.match(r"@(!?U?P\d) ", text)
    op, args = split(text)
    jump = args[0] if op.startswith("BRA") and args and re.fullmatch(r"!?U?P\d", args[0]) else None
    target = int(args[-1], 16) if op.startswith("BRA") and args and args[-1].startswith("0x") else None
    changed = "all" if "R2P" in op or "R2UP" in op else frozenset(a for a in args[:4] if re.fullmatch(r"U?P\d", a))
    return guard and guard[1], jump, target, changed


def opposite(condition):
    return condition[1:] if condition[0] == "!" else "!" + condition


def writers(code, effects, before, user, register):
    """The writes that can have made the value of the register that the user reads.

    known holds the conditions that are true on the way back: those of the user and of the jumps on it, until the
    predicate is written. A write under a known condition has happened, one under its opposite has not, and one under
    any other condition may have.
    """
    guard = conditions(code[user][1])[0]
    found, seen, stack = set(), {}, [(user, frozenset([guard] if guard else []))]
    while stack:
        at, known = stack.pop()
        for k in before[at]:
            guard, jump, target, changed = conditions(code[k][1])
            now = known
            if target is not None and (guard or jump) and not (at == k + 1 and target == code[at][0]):
                here = [c for c in (guard, jump) if c]
                if at != k + 1:
                    now = known.union(here)
                elif len(here) == 1:
                    now = known | {opposite(here[0])}
                if any(opposite(c) in now for c in now):
                    continue  # nobody goes this way
            elif changed:  # before the test below: the instruction's own condition is the one from before
                now = frozenset() if changed == "all" else frozenset(c for c in now if c.lstrip("!") not in changed)
            if register in effects[k][0] and (not guard or opposite(guard) not in now):
                found.add(k)
                if not guard or guard in now:
                    continue
            if any(old <= now for old in seen.get(k, ())):
                continue
            seen.setdefault(k, []).append(now)
            stack.append((k, now))
    return found


def address_arguments(code, effects, before, at, memo):
    """The kernel arguments that the address of the load can be computed from."""
    text = code[at][1]
    address = (re.search(r"desc\[[^\]]*\]\[(.*?)\]", text) or re.search(r"\[(.*)\]", text))
    if split(text)[0].startswith("LDGSTS"):
        address = re.search(r".*\[(.*?)\]", text)
    result = {int(x, 16) for x in ARGUMENT.findall(address[1])}
    todo = [(at, (k, int(n))) for k, n in REGISTER.findall(address[1])]
    done = set(todo)
    while todo:
        user, register = todo.pop()
        if (user, register) not in memo:
            memo[user, register] = writers(code, effects, before, user, register)
        for k in memo[user, register]:
            written, read, arguments = effects[k]
            wide = len(written) > 1 and split(code[k][1])[0].startswith(("LDC", "ULDC"))
            result.update(x + (4 * written.index(register) if wide else 0) for x in arguments)
            for r in read:
                if (k, r) not in done:
                    done.add((k, r))
                    todo.append((k, r))
    return result


COMPARE = re.compile(r"ISETP\.(NE|EQ|GE|GT|LT|LE)\.U32\.AND (P\d), PT, R(\d+)(?:\.reuse)?, (RZ|0x[0-9a-f]+), PT$")
GUARD = re.compile(r"@(!?)(P\d) ")


def threshold(text):
    """(predicate, register, limit, True if the predicate says "register >= limit") of an unsigned comparison."""
    m = COMPARE.match(text)
    if not m or (m[1] in ("NE", "EQ") and m[4] != "RZ"):
        return None
    limit = (0 if m[4] == "RZ" else int(m[4], 16)) + (m[1] in ("NE", "EQ", "GT", "LE"))
    return m[2], int(m[3]), limit, m[1] in ("NE", "GE", "GT")


def before_wait_of(register, limit, tests, code, effects, after, waits):
    """Instructions that can run before the wait in a thread, given that "register >= limit" has the same answer
    each time until the register is written again."""
    seen, reached = set(), set()
    stack = [(0, None, frozenset())]  # instruction, is it above, (predicate, True if it says "above")
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        i, above, says = state
        op, args = split(code[i][1])
        guard = GUARD.match(code[i][1])
        meaning = dict(says).get(guard[2]) if guard else None
        # the answer for which the guarded instruction runs
        runs_if = None if meaning is None else meaning != bool(guard[1])
        runs = True if not guard else None if runs_if is None or above is None else runs_if == above
        if runs is not False:
            reached.add(i)
        if i in waits and runs:
            continue
        if i in tests and tests[i][1:3] == (register, limit) and not guard:
            says = frozenset({x for x in says if x[0] != tests[i][0]} | {(tests[i][0], tests[i][3])})
        elif ("R", register) in effects[i][0] or (op.startswith("CS2R") and args[0] == f"R{register - 1}"):
            above, says = None, frozenset()
        elif not op.startswith("BRA"):
            changed = conditions(code[i][1])[3]
            says = frozenset() if changed == "all" else frozenset(x for x in says if x[0] not in changed)
        for n, j in enumerate(after[i]):
            value = above
            if op.startswith("BRA") and runs_if is not None and len(after[i]) == 2:
                taken = n == 0
                if runs is not None and taken != runs:
                    continue
                value = runs_if == taken
            stack.append((j, value, says))
    return reached


def before_wait_by_warp(code, effects, after, waits):
    tests = {i: t for i, (_, text) in enumerate(code) if (t := threshold(text))}
    asked = [t[1:3] for t in tests.values()]
    # each answer holds on its own, so an instruction has to be in all of them
    return sorted(set.intersection(set(range(len(code))), *(
        before_wait_of(r, limit, tests, code, effects, after, waits)
        for r, limit in set(asked) if asked.count((r, limit)) > 1)))


def before_wait(code, after, before, wait_once):
    waits = {i for i, (_, text) in enumerate(code) if "ACQBULK" in text}
    only = {}
    if wait_once:
        for w in waits:
            first = w
            while len(before[first]) == 1 and len(after[before[first][0]]) == 1:
                first = before[first][0]
            # `if (!waited) { wait; waited = true; }`: the way around ends where the wait's own way goes on. Any other
            # branch to a wait, such as "no rows: wait and leave", is no test of the flag, and both ways count.
            on, i = set(), w
            while len(after[i]) == 1 and after[i][0] not in on:
                i = after[i][0]
                on.add(i)
            for p in before[first]:
                if len(after[p]) == 2 and any(j in on for j in after[p] if j != first):
                    only[p] = [first]
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        if i in waits and not code[i][1].startswith("@"):
            continue
        for j in only.get(i, after[i]):
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return waits, sorted(seen)


def grown(cuda, without, unfollowed):
    """What to say if a number is larger than in the last release (without a version: larger than for both)."""
    old = LAST_RELEASE.get(cuda) or tuple(map(max, *LAST_RELEASE.values()))
    return [f"FAIL {now} {what}, {before} in the last release: look for the new ones and read them, see REVIEWED"
            for now, before, what in ((without, old[0], "copies of listed kernels have no wait"),
                                      (unfollowed, old[1], "early loads have an address that leads to no parameter"))
            if now > before]


def main(argv):
    whole, cuda = argv[:1] == ["--all"], argv[1] if len(argv) == 2 else None
    if argv and (not whole or len(argv) > 2 or (cuda and cuda not in LAST_RELEASE)):
        sys.exit("usage: check_early_reads.py [--all [" + "|".join(LAST_RELEASE) + "]]")
    table = table_of_offsets()
    unread = {k: set(at) for k, at in table.items()}
    kernels, without, unfollowed, bad, found, strangers = 0, 0, 0, 0, set(), set()
    reviewed = dict.fromkeys(REVIEWED, 0)
    for symbol, code in functions(sys.stdin, strangers):
        name = kernel_name(symbol)
        if name in NOT_CHECKED:
            continue
        after, before = flow(code)
        waits, early = before_wait(code, after, before, name in WAIT_ONCE)
        if not waits:
            part, most = REVIEWED.get(name, ("", 0))
            if reviewed.get(name, 0) < most and part in symbol:
                reviewed[name] += 1
            else:
                without += 1
            continue
        effects, memo = [effect(text) for _, text in code], {}
        if name in BY_WARP:
            early = before_wait_by_warp(code, effects, after, waits)
        kernels += 1
        found.add(name)
        early = set(early)
        for i, (_, text) in enumerate(code):
            op = split(text)[0]
            if not LOAD.match(op) or (i not in early and not unread[name]):
                continue
            arguments = address_arguments(code, effects, before, i, memo)
            hit = arguments & table[name].keys()
            unread[name] -= hit
            if i not in early:
                continue
            unfollowed += not arguments
            if hit and not (name in POLLED and {"STRONG", "NA"} & set(op.split("."))):
                bad += 1
                print(f"FAIL {symbol}: {', '.join(table[name][x] for x in sorted(hit))} read "
                      f"{'without inline asm' if name in POLLED else 'before the wait'}: /*{code[i][0]:04x}*/ {code[i][1]}")
    print(f"{kernels} overlapped copies of {len(found)} listed kernels ({len(table)} in the list), {bad} early reads")
    if any(reviewed.values()):
        print(f"{sum(reviewed.values())} copies without a wait that are in REVIEWED")
    print(f"{without} copies of listed kernels without a wait, {unfollowed} early loads whose address leads to no parameter")
    missing = sorted(table.keys() - found)
    if missing:
        print("not in this binary, or without a wait: " + ", ".join(missing))
    if not kernels or (missing and whole):
        print("FAIL listed kernels are missing, correct AWAITED")
        bad += 1
    if whole:
        for symbol in sorted(strangers):
            print(f"FAIL {symbol} waits for its predecessor and is not in the list: add it to AWAITED")
        # A listed buffer that no copy of the kernel reads means a wrong offset: the check would be blind to it.
        blind = [f"FAIL {k}: no read of {', '.join(table[k][x] for x in sorted(unread[k]))} found"
                 for k in sorted(found) if unread[k]]
        for line in blind + grown(cuda, without, unfollowed):
            print(line)
            bad += 1
        bad += len(strangers)
    if bad:
        return 1
    print("PASS SASS: no listed buffer is read before the wait (other kernels and buffers are not checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
