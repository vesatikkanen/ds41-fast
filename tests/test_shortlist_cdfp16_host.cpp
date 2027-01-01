#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"

#include <cassert>
#include <cstdio>
#include <random>

using namespace ds41;
namespace wire = prefill_p16l;

static void patches() {
    constexpr size_t cap = 12u << 20;
    const auto plan = wire::plan_w2_direct_mr_cdfp16(16384, 5120, cap, wire::workspace_q_elems(cap), 9344, 7040);
    assert(plan.valid && plan.q_elems == 1048576 && plan.cdfp16_bands == 18);
    assert(plan.max_slice_bytes == 8519808 && plan.r1_payload_bytes == 2129920);
    const auto pin = prefill_p24a::plan_p24a_l2_pin(
        size_t(16384)*plan.sub_nt*256*sizeof(float), 13u<<20, 32u<<20, 13);
    assert(pin.active && pin.win_bytes == (16u<<20) && pin.hit_ratio == 13.f/16);
    // Exercise partial and full exponent groups with all three scans live.
    for (size_t q : {size_t(256), size_t(91392), plan.q_elems}) {
        constexpr unsigned warps = 16 * 8;
        std::vector<unsigned> seen(q/32);
        for (unsigned w = 0; w < warps; ++w) {
            for (size_t step = 0; ; ++step) {
                const auto base = (w + (step >> 5) * warps) * 32;
                const auto blk = base + (step & 31u);
                if (blk >= seen.size()) break;
                ++seen[blk];
            }
        }
        for (auto n : seen) assert(n == 1);
        const auto end = wire::patch_offsets(3, q);
        std::vector<unsigned> idx(end.index), scan(end.scan), scalars(end.scalar);
        for (int p = 0; p < 3; ++p) {
            auto a = wire::patch_offsets(p, q);
            for (size_t i = 0; i < q; ++i)
                if (i % (p+1) == 0) idx[a.index + scalars[a.scalar]++] = i;
            scan[a.scan + 255] = scalars[a.scalar];
            scalars[a.scalar + 12] = p+1;
        }
        for (int p = 0; p < 3; ++p) {
            auto a = wire::patch_offsets(p, cdfp16::bitmap_words(q)*32);
            assert(scan[a.scan + 255] == (q+p)/(p+1) && scalars[a.scalar+12] == unsigned(p+1));
            for (unsigned u = 0; u < scalars[a.scalar]; ++u) assert(idx[a.index+u] == u*(p+1));
        }
    }
    // Real 20-band wire, split outputs, odd B padding, escapes and cancellation.
    constexpr int m = 259, h = 5120, a = 128;
    const auto cfg = wire::plan_w2_direct_mr_cdfp16(m,h,cap,wire::workspace_q_elems(cap),a,m-a,20);
    assert(cfg.valid);
    std::vector<float> data(4*m*h);
    std::mt19937 rng(142);
    for (auto& x : data) x = float(int(rng()%2049)-1024)/8192.f;
    for (size_t i = 0; i < data.size(); i += 97) data[i] = cdfp16::u32_to_f32(1u);
    for (size_t i = 1; i < data.size(); i += 257) data[i] = INFINITY;
    std::vector<uint16_t> out(4*cfg.q_rows*h);
    const float* in[4];
    uint16_t *oa[4], *ob[4];
    for (int r = 0; r < 4; ++r) {
        in[r] = data.data()+r*m*h;
        oa[r] = out.data()+r*cfg.q_rows*h;
        ob[r] = oa[r]+cfg.split_ma_sp*h;
    }
    wire::P16lSimStats st;
    assert(wire::simulate_p16l_piggyback_4rank_host(in,m,h,cfg,oa,ob,&st));
    assert(st.total_uncert_elems && st.total_uncert_elems < st.total_cdfp16_elems && st.total_extra_entries);
    for (int i = 0; i < m*h; ++i) {
        const auto dst = prefill_p16b::w2_direct_mr_map_token(i/h,0,cfg.q_rows,h,i%h,a,cfg.split_ma_sp,cfg.split_mb_sp);
        const auto want = cdfp16::reduce4_exact_bf16_bits(in[0][i],in[1][i],in[2][i],in[3][i]);
        assert(oa[dst.peer_k+1][dst.elem_off] == want);
    }
}
int main() {
    patches();
    std::puts("PASS split CDFP16 peer scratch and 0 ULP");
}
