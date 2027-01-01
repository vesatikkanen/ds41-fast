// Host verification for direct indexed MXFP8 tap quantization on eager
// DSpark window commits (non-contiguous rows) and miss reseeding (eliminating
// intermediate BF16 gather scratch and duplicate H2D miss_slot copy).
#include "ds41_config.h"
#include "ds41_packed_sp_gather.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Bf16 = uint16_t;

Bf16 float_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<Bf16>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = u + 0x7FFFu + lsb;
    return static_cast<Bf16>(rounded >> 16);
}

float bf16_to_float(Bf16 b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

uint8_t ue8m0_from_amax_fp8_ref(float amax) {
    if (!(amax > 0.0f)) return 1u;
    const float raw = amax / 448.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &raw, sizeof(bits));
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

float ue8m0_to_inv_float_ref(uint8_t s) {
    const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    const uint32_t bits = inv_exp << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// IEEE-like FP8 E4M3FN (bias=7, max finite 448.0, no Inf, 0x7F/0xFF NaN) round-to-nearest-even.
uint8_t float_to_fp8_e4m3fn_ref(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    if (std::isnan(v)) return static_cast<uint8_t>(sign | 0x7Fu);
    const float a = std::fabs(v);
    if (a == 0.0f) return sign;
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    uint32_t au = u & 0x7FFFFFFFu;
    const int exp_unbiased = static_cast<int>((au >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -9) {
        return (a > (1.0f / 1024.0f)) ? static_cast<uint8_t>(sign | 0x01u) : sign;
    }
    if (exp_unbiased < -6) {
        const float scaled = a * 512.0f;
        const float fl = std::floor(scaled);
        const float rem = scaled - fl;
        int m = static_cast<int>(fl);
        if (rem > 0.5f || (rem == 0.5f && (m & 1) != 0)) ++m;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const int e8 = exp_unbiased + 7;
    const uint32_t mant23 = au & 0x7FFFFFu;
    uint32_t m3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++m3;
    }
    int final_e = e8;
    if (m3 == 8u) {
        m3 = 0u;
        ++final_e;
    }
    if (final_e >= 15 && m3 >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(final_e) << 3) | static_cast<uint8_t>(m3));
}

// Reference 2-pass: gather BF16 rows into contiguous temp, then block-32 MXFP8 quantize.
void ref_gather_then_quant(
    const std::vector<Bf16>& pool,
    const std::vector<int32_t>& rows,
    int K,
    std::vector<uint8_t>& out_fp8,
    std::vector<uint8_t>& out_sc
) {
    const int M = static_cast<int>(rows.size());
    const int k_blocks = K >> 5;
    std::vector<Bf16> tmp(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        const int src = rows[static_cast<size_t>(m)];
        assert(src >= 0 && static_cast<size_t>(src + 1) * K <= pool.size());
        std::memcpy(tmp.data() + static_cast<size_t>(m) * K,
                    pool.data() + static_cast<size_t>(src) * K,
                    static_cast<size_t>(K) * sizeof(Bf16));
    }
    out_fp8.assign(static_cast<size_t>(M) * K, 0u);
    out_sc.assign(static_cast<size_t>(M) * k_blocks, 0u);
    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            float lane_amax[8]{};
            float vals[32]{};
            for (int sub = 0; sub < 8; ++sub) {
                const int col = kb * 32 + sub * 4;
                float a = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float f = bf16_to_float(tmp[static_cast<size_t>(m) * K + col + j]);
                    vals[sub * 4 + j] = f;
                    a = std::fmax(a, std::fabs(f));
                }
                lane_amax[sub] = a;
            }
            float s1[8], s2[8], s3[8];
            for (int i = 0; i < 8; ++i) s1[i] = std::fmax(lane_amax[i], lane_amax[i ^ 1]);
            for (int i = 0; i < 8; ++i) s2[i] = std::fmax(s1[i], s1[i ^ 2]);
            for (int i = 0; i < 8; ++i) s3[i] = std::fmax(s2[i], s2[i ^ 4]);
            const uint8_t sc = ue8m0_from_amax_fp8_ref(s3[0]);
            const float inv_s = ue8m0_to_inv_float_ref(sc);
            out_sc[static_cast<size_t>(m) * k_blocks + kb] = sc;
            for (int j = 0; j < 32; ++j) {
                const float clamped = std::fmax(-448.0f, std::fmin(448.0f, vals[j] * inv_s));
                out_fp8[static_cast<size_t>(m) * K + kb * 32 + j] = float_to_fp8_e4m3fn_ref(clamped);
            }
        }
    }
}

// Direct 1-pass: models rt_act_quant_mxfp8_bf16_kernel<true> (launch_gather_quant_taps).
void direct_gather_quant(
    const std::vector<Bf16>& pool,
    const std::vector<int32_t>& rows,
    int K,
    std::vector<uint8_t>& out_fp8,
    std::vector<uint8_t>& out_sc
) {
    const int M = static_cast<int>(rows.size());
    const int k_blocks = K >> 5;
    out_fp8.assign(static_cast<size_t>(M) * K, 0xA5u);
    out_sc.assign(static_cast<size_t>(M) * k_blocks, 0x5Au);
    for (int blk = 0; blk < M * k_blocks; ++blk) {
        const int m = blk / k_blocks;
        const int kb = blk - m * k_blocks;
        const int src = rows[static_cast<size_t>(m)];
        assert(src >= 0 && static_cast<size_t>(src + 1) * K <= pool.size());
        float lane_amax[8]{};
        float vals[32]{};
        for (int sub = 0; sub < 8; ++sub) {
            const int col = kb * 32 + sub * 4;
            float a = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const float f = bf16_to_float(pool[static_cast<size_t>(src) * K + col + j]);
                vals[sub * 4 + j] = f;
                a = std::fmax(a, std::fabs(f));
            }
            lane_amax[sub] = a;
        }
        float s1[8], s2[8], s3[8];
        for (int i = 0; i < 8; ++i) s1[i] = std::fmax(lane_amax[i], lane_amax[i ^ 1]);
        for (int i = 0; i < 8; ++i) s2[i] = std::fmax(s1[i], s1[i ^ 2]);
        for (int i = 0; i < 8; ++i) s3[i] = std::fmax(s2[i], s2[i ^ 4]);
        const uint8_t sc = ue8m0_from_amax_fp8_ref(s3[0]);
        const float inv_s = ue8m0_to_inv_float_ref(sc);
        out_sc[static_cast<size_t>(m) * k_blocks + kb] = sc;
        for (int j = 0; j < 32; ++j) {
            const float clamped = std::fmax(-448.0f, std::fmin(448.0f, vals[j] * inv_s));
            out_fp8[static_cast<size_t>(m) * K + kb * 32 + j] = float_to_fp8_e4m3fn_ref(clamped);
        }
    }
}

void test_bit_exact_gather_quant() {
    std::mt19937 rng(0xD5411D5Eu);
    const Bf16 kPoisonNaN = 0x7FC1u;
    const Bf16 kPoisonInf = 0x7F80u;
    const Bf16 kPoisonNegInf = 0xFF80u;

    for (int num_taps : {1, 2, 3}) {
        const int K = num_taps * 128;
        for (int A : {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64, 95, 96, 127, 128, 129, 130, 192}) {
            const int pool_rows = std::max(A + 19, 200);
            std::vector<Bf16> pool(static_cast<size_t>(pool_rows) * K);
            for (size_t i = 0; i < pool.size(); ++i) {
                pool[i] = (i % 3 == 0) ? kPoisonNaN : ((i % 3 == 1) ? kPoisonInf : kPoisonNegInf);
            }
            std::vector<int32_t> rows(static_cast<size_t>(A));
            for (int i = 0; i < A; ++i) {
                if (i == A - 1 && A > 2) rows[static_cast<size_t>(i)] = rows[0];
                else if (i == A / 2 && A > 4) rows[static_cast<size_t>(i)] = rows[1];
                else rows[static_cast<size_t>(i)] = (pool_rows - 1 - ((i * 11 + 3) % pool_rows));
            }
            for (int r : rows) {
                Bf16* dst = pool.data() + static_cast<size_t>(r) * K;
                for (int d = 0; d < K; ++d) {
                    if (d < 32) {
                        dst[d] = float_to_bf16_rn(0.0f);
                    } else if (d < 64) {
                        dst[d] = (d & 1) ? static_cast<Bf16>(0x8000u) : static_cast<Bf16>(0x0000u);
                    } else if (d < 96) {
                        dst[d] = float_to_bf16_rn((d & 1) ? -448.0f : 448.0f);
                    } else if (d < 128) {
                        dst[d] = float_to_bf16_rn((d & 1) ? -65024.0f : 65024.0f);
                    } else {
                        const float v = static_cast<float>(static_cast<int>(rng() % 16384) - 8192) / 512.0f;
                        dst[d] = float_to_bf16_rn(v);
                    }
                }
            }
            constexpr int kChunk = ds41::kSwaWindow;
            for (int c0 = 0; c0 < A; c0 += kChunk) {
                const int nc = std::min(kChunk, A - c0);
                std::vector<int32_t> chunk_rows(rows.begin() + c0, rows.begin() + c0 + nc);
                std::vector<uint8_t> ref_fp8, ref_sc, got_fp8, got_sc;
                ref_gather_then_quant(pool, chunk_rows, K, ref_fp8, ref_sc);
                direct_gather_quant(pool, chunk_rows, K, got_fp8, got_sc);
                assert(ref_fp8 == got_fp8);
                assert(ref_sc == got_sc);
            }
        }
    }

    // Full production hidden width: 3 * 5120 = 15,360 on boundary chunk sizes (1, 7, 127, 128).
    {
        const int K = 3 * ds41::kHiddenSize;
        const int pool_rows = 140;
        std::vector<Bf16> pool(static_cast<size_t>(pool_rows) * K, kPoisonNaN);
        for (int A : {1, 7, 127, 128}) {
            std::vector<int32_t> rows(static_cast<size_t>(A));
            for (int i = 0; i < A; ++i) rows[static_cast<size_t>(i)] = (i * 17 + 9) % pool_rows;
            if (A >= 7) rows[static_cast<size_t>(A - 1)] = rows[2];
            for (int r : rows) {
                Bf16* dst = pool.data() + static_cast<size_t>(r) * K;
                for (int d = 0; d < K; ++d) {
                    dst[d] = float_to_bf16_rn(static_cast<float>(static_cast<int>(rng() % 8192) - 4096) / 512.0f);
                }
            }
            std::vector<uint8_t> ref_fp8, ref_sc, got_fp8, got_sc;
            ref_gather_then_quant(pool, rows, K, ref_fp8, ref_sc);
            direct_gather_quant(pool, rows, K, got_fp8, got_sc);
            assert(ref_fp8 == got_fp8);
            assert(ref_sc == got_sc);
        }
    }
}

void test_batch_row_validation_contract() {
    ds41::packed_sp::BatchRowValidity validity{};
    validity.set_sparse_taps(16, {4, 10, 15});
    const int32_t good_slots[3] = {3, 0, 2};
    const int32_t good_rows[3]  = {15, 4, 10};
    const int32_t good_pos[3]   = {115, 104, 110};
    assert(ds41::packed_sp::validate_batch_window_rows(
        validity, 16, 16, 8, good_slots, good_rows, good_pos, 3));
    const int32_t bad_rows[3] = {15, -1, 10};
    assert(!ds41::packed_sp::validate_batch_window_rows(
        validity, 16, 16, 8, good_slots, bad_rows, good_pos, 3));
    const int32_t uncaptured_rows[3] = {15, 5, 10};
    assert(!ds41::packed_sp::validate_batch_window_rows(
        validity, 16, 16, 8, good_slots, uncaptured_rows, good_pos, 3));
    const int32_t bad_slots[3] = {3, 8, 2};
    assert(!ds41::packed_sp::validate_batch_window_rows(
        validity, 16, 16, 8, bad_slots, good_rows, good_pos, 3));
}

std::string read_repo_file(const char* rel_path) {
    const std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? std::string("..") : here.substr(0, slash) + "/..";
    std::ifstream f(base + "/" + rel_path);
    assert(f.good());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Strip C/C++ line comments, block comments, and all whitespace (preserving string literals
// verbatim except outside quotes) so wiring assertions cannot be satisfied by comments.
std::string strip_comments_and_ws(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false;
    bool in_chr = false;
    for (size_t i = 0; i < src.size(); ) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(next);
                i += 2;
                continue;
            }
            if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (in_chr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(next);
                i += 2;
                continue;
            }
            if (c == '\'') in_chr = false;
            ++i;
            continue;
        }
        if (c == '/' && next == '/') {
            i += 2;
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && next == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            i = std::min(src.size(), i + 2);
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
            ++i;
            continue;
        }
        if (c == '\'') {
            in_chr = true;
            out.push_back(c);
            ++i;
            continue;
        }
        if (!std::isspace(static_cast<unsigned char>(c))) {
            out.push_back(c);
        }
        ++i;
    }
    return out;
}

size_t count_occurrences(const std::string& hay, const std::string& needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

bool check_runtime_wiring(const std::string& win_code, const std::string& drf_code) {
    // 1. Neither runtime file calls the redundant intermediate BF16 gather kernel.
    if (win_code.find("rt_gather_slot_taps_kernel") != std::string::npos) return false;
    if (drf_code.find("rt_gather_slot_taps_kernel") != std::string::npos) return false;

    // 2. Duplicate pre-seeder H2D copy of miss slots is absent.
    if (drf_code.find("H2D dspark miss_slot") != std::string::npos) return false;

    // 3. Miss reseeding in 32_dspark_draft.cuh passes d_slot_taps_ and d_dspark_seed_slot_.
    if (drf_code.find(
            "seed_dspark_window_from_taps_dev(d_slot_taps_,h_dspark_miss_slots_.data()+c0,"
            "h_dspark_miss_pos_.data()+c0,nc,err_out,false,d_dspark_seed_slot_)") == std::string::npos) {
        return false;
    }

    // 4. project_dspark_seed_main quantizes once via launch_gather_quant_taps / launch_act_quant_mxfp8
    //    and dispatches both sharded and local FP8 main_proj via launch_linear_fp8_prequant with force_seq_k.
    const size_t p_proj = win_code.find("Ds41Tp4Runtime::project_dspark_seed_main(");
    const size_t p_wkv  = win_code.find("Ds41Tp4Runtime::launch_dspark_seed_wkv(");
    if (p_proj == std::string::npos || p_wkv == std::string::npos || p_proj >= p_wkv) return false;
    const std::string proj_body = win_code.substr(p_proj, p_wkv - p_proj);
    if (proj_body.find(
            "if(d_src_rows!=nullptr){launch_gather_quant_taps(d_taps,d_src_rows,"
            "d_dspark_seed_act_fp8_,d_dspark_seed_act_sc_,count,tap_dim,stream_);}"
            "else{launch_act_quant_mxfp8(d_taps,d_dspark_seed_act_fp8_,"
            "d_dspark_seed_act_sc_,count,tap_dim,stream_);}") == std::string::npos) {
        return false;
    }
    if (count_occurrences(proj_body, "launch_linear_fp8_prequant(") != 2u) return false;
    if (count_occurrences(proj_body, "force_seq_k)") != 2u) return false;
    if (proj_body.find("launch_linear_fp8(") != std::string::npos) return false;

    // 5. seed_dspark_window_from_taps_dev has BOTH pinned and unpinned d_dspark_seed_slot_ H2D uploads
    //    strictly before calling project_dspark_seed_main(..., d_src_rows).
    const size_t p_seed = win_code.find("Ds41Tp4Runtime::seed_dspark_window_from_taps_dev(");
    const size_t p_prol = win_code.find("Ds41Tp4Runtime::seed_dspark_window_prologue_graphed(");
    if (p_seed == std::string::npos || p_prol == std::string::npos || p_seed >= p_prol) return false;
    const std::string seed_body = win_code.substr(p_seed, p_prol - p_seed);
    const size_t p_call_proj = seed_body.find(
        "project_dspark_seed_main(d_taps,count,err_out,force_local_main_proj,d_src_rows)");
    if (p_call_proj == std::string::npos) return false;
    const std::string before_proj = seed_body.substr(0, p_call_proj);
    if (count_occurrences(before_proj, "cudaMemcpyAsync(d_dspark_seed_slot_,") != 2u) return false;
    if (count_occurrences(seed_body, "cudaMemcpyAsync(d_dspark_seed_slot_,") != 2u) return false;

    // 6. commit_dspark_window_from_batch_impl sets d_src_taps=d_batch_taps_, d_src_rows=d_dspark_seed_row_
    //    on non-contiguous chunks and forwards d_src_rows to seed_dspark_window_from_taps_dev.
    const size_t p_commit = win_code.find("Ds41Tp4Runtime::commit_dspark_window_from_batch_impl(");
    const size_t p_dbg    = win_code.find("Ds41Tp4Runtime::debug_run_dspark_bidir_attn(");
    if (p_commit == std::string::npos || p_dbg == std::string::npos || p_commit >= p_dbg) return false;
    const std::string commit_body = win_code.substr(p_commit, p_dbg - p_commit);
    if (commit_body.find("d_src_taps=d_batch_taps_;d_src_rows=d_dspark_seed_row_;") == std::string::npos) {
        return false;
    }
    if (commit_body.find(
            "seed_dspark_window_from_taps_dev(d_src_taps,slot_ids+c0,positions+c0,nc,"
            "err_out,force_local_main_proj,d_src_rows)") == std::string::npos) {
        return false;
    }
    return true;
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    return s;
}

void test_runtime_source_contract() {
    const std::string win_code = strip_comments_and_ws(read_repo_file("src/runtime/30_dspark_window.cuh"));
    const std::string drf_code = strip_comments_and_ws(read_repo_file("src/runtime/32_dspark_draft.cuh"));
    assert(check_runtime_wiring(win_code, drf_code));

    // Negative controls (mutants): dropping any critical wiring argument or upload branch MUST fail.
    assert(!check_runtime_wiring(
        win_code,
        replace_once(drf_code, ",false,d_dspark_seed_slot_)", ")")));
    assert(!check_runtime_wiring(
        replace_once(win_code, "d_src_taps=d_batch_taps_;d_src_rows=d_dspark_seed_row_;", "d_src_taps=d_batch_taps_;"),
        drf_code));
    assert(!check_runtime_wiring(
        replace_once(win_code, "force_local_main_proj,d_src_rows)", "force_local_main_proj)"),
        drf_code));
    assert(!check_runtime_wiring(
        replace_once(win_code, "cudaMemcpyAsync(d_dspark_seed_slot_,", "cudaMemcpyAsync(d_other_slot_,"),
        drf_code));
    assert(!check_runtime_wiring(
        replace_once(win_code, "launch_gather_quant_taps(", "launch_act_quant_mxfp8("),
        drf_code));
}

} // namespace

int main() {
    test_bit_exact_gather_quant();
    test_batch_row_validation_contract();
    test_runtime_source_contract();
    std::printf("[ALL PASS] test_dspark_indexed_seed_host\n");
    return 0;
}
