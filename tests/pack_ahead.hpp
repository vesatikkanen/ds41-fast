#pragma once
#include "ds41_sha256.hpp"
#include "ds41_vmm_loader.hpp"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
using namespace ds41::pack;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

struct File {
    char path[40] = "pack_ahead_XXXXXX";
    int fd = ::mkstemp(path);
    void put(size_t at, const void* p, size_t n) {
        CHECK(::pwrite(fd, p, n, at) == static_cast<ssize_t>(n));
    }
    void flip(size_t at) {
        uint8_t c;
        CHECK(::pread(fd, &c, 1, kPackAlign + at) == 1);
        c ^= 1;
        put(kPackAlign + at, &c, 1);
    }
    explicit File(size_t w) {
        CHECK(fd >= 0);
        PackHeader h{};
        std::memcpy(h.magic, kPackMagic, 8);
        h.version = kPackVersion;
        h.world_size = w == (8u << 20) ? 2 : 4;
        h.table_offset = sizeof(h);
        h.data_offset = kPackAlign;
        h.total_file_bytes = h.data_offset + 4*w + kPackAlign;
        CHECK(::ftruncate(fd, h.total_file_bytes) == 0);
        std::vector<TensorEntry> table;
        auto add = [&](const char* name, size_t at, size_t n, bool hybrid = false) {
            TensorEntry e{};
            std::snprintf(e.name, sizeof(e.name), "%s", name);
            e.data_offset = h.data_offset + at;
            e.dtype = hybrid ? DTYPE_SCALE_HYB : DTYPE_F8_E4M3;
            e.section = name[0] == 's' ? SEC_SHARED_FFN : SEC_DENSE_ATTN;
            e.ndim = 2;
            e.shape[0] = hybrid ? 1 : n / 256;
            e.shape[1] = hybrid ? n - 1 : 256;
            e.logical_nbytes = n - hybrid;
            e.data_nbytes = n;
            std::vector<uint8_t> v(n);
            for (size_t i = 1; i < n; i += (1u << 20)) {
                v[i] = static_cast<uint8_t>(table.size() + 1 + (i >> 20));
                put(e.data_offset + i, &v[i], 1);
            }
            ds41::sha256::Hasher sha;
            sha.update(v.data() + hybrid, e.logical_nbytes);
            sha.finish(e.sha256);
            table.push_back(e);
        };
        add("external", 0, w+256);
        for (size_t i = 1; i <= 16; ++i) add(std::to_string(i).c_str(), w+i*256, 256);
        add("hybrid", 2*w-256, 513, true);
        add("cut", 2*w+512, 2*w);
        add("skip", 4*w+512, 256);
        add("empty", 4*w+kPackAlign, 0);
        std::reverse(table.begin(), table.end());
        h.num_tensors = table.size();
        put(0, &h, sizeof(h));
        put(sizeof(h), table.data(), table.size()*sizeof(TensorEntry));
    }
    ~File() { ::close(fd); ::unlink(path); }
};

struct Sink final : ExternalTensorSink {
    std::vector<uint8_t> data;
    int truncate_fd = -1;
    bool reject = false;
    bool wants(const TensorEntry& e) const noexcept override { return std::strcmp(e.name, "external") == 0; }
    bool absorb(const TensorEntry&, uint64_t off, const uint8_t* src, size_t n) override {
        CHECK(off == data.size());
        if (reject) return false;
        if (truncate_fd >= 0 && !off) CHECK(::ftruncate(truncate_fd, kPackAlign + (16u << 20) + 32) == 0);
        data.insert(data.end(), src, src + n);
        return true;
    }
};

void compare(bool split, bool device) {
    const size_t w = (split ? 8u : 32u) << 20;
    File f(w);
    PackVmmLoader old, next;
    PackLoadOptions opts{};
    Sink a, b;
    if (split) {
        opts.skip_section_mask = 1u << SEC_SHARED_FFN;
        opts.external_sink = &a;
        opts.block_of = [](const TensorEntry& e, int, int) noexcept {
            return std::strcmp(e.name, "cut") ? TensorBlock{} : TensorBlock{0, e.shape[0], 0, 128};
        };
    }
    PackLoadTimes t{};
    opts.times = &t;
    CHECK(old.load_file(f.path, opts) && !t.ahead);
    CHECK(old.slab_is_device() == device);
    opts.read_ahead = true;
    if (split) opts.external_sink = &b;
    CHECK(next.load_file(f.path, opts) && t.ahead == 4 && !t.fallback);
    CHECK(next.slab_is_device() == device && old.payload_bytes() == next.payload_bytes());
    CHECK(old.replicated_weights_digest() == next.replicated_weights_digest());
    CHECK(next.skipped_verified_tensors() == (split ? 2u : 0u));
    CHECK(a.data == b.data && b.data.size() == (split ? w+256 : 0));
    for (const auto& e : old.entries()) {
        const auto* p = next.find(e.name);
        CHECK(p && !std::memcmp(&e, p, sizeof(e)));
        if (old.is_tensor_skipped(&e)) { CHECK(next.is_tensor_skipped(p)); continue; }
        std::vector<uint8_t> x, y;
        CHECK(old.copy_tensor_to_host(&e, x) && next.copy_tensor_to_host(p, y) && x == y);
    }
    const auto* saved = next.slab_data();
    for (size_t at : {w+1, w+257, 2*w, 3*w+512+199, 4*w+513}) {
        f.flip(at);
        b.data.clear();
        CHECK(!next.load_file(f.path, opts) && next.slab_data() == saved && t.ahead);
        f.flip(at);
    }
    if (split) {
        b.data.clear();
        b.reject = true;
        CHECK(!next.load_file(f.path, opts) && t.ahead == 1 && next.slab_data() == saved);
        b.reject = false;
        b.truncate_fd = f.fd; // The third read sees a short file after the initial fstat.
        CHECK(!next.load_file(f.path, opts) && t.ahead == 2 && next.slab_data() == saved);
    }
}
} // namespace
