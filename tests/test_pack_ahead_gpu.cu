#include "pack_ahead.hpp"
#include <cuda_runtime.h>

int main() {
    ::unsetenv("DS41_SKIP_BOOT_SHA256");
    ::unsetenv("DS41_FORCE_HOST_SLAB");
    compare(false, true);
    compare(true, true);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::puts("pack ahead GPU OK");
}
