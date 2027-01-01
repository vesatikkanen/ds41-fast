#include "pack_ahead.hpp"

int main() {
    ::unsetenv("DS41_SKIP_BOOT_SHA256");
    compare(true, false);
    std::puts("pack ahead host OK");
}
