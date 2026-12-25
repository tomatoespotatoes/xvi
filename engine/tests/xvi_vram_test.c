/* Windows: gcc -O2 -std=c11 -Wno-unused-function engine/tests/xvi_vram_test.c -o vram-test.exe -ldxgi -lpdh -luuid && ./vram-test.exe */
#include "../src/xvi_vram.h"
#include <assert.h>
int main(void) {
    DXGI_ADAPTER_DESC1 chosen = {0}, amd = {0}, other = {0}, soft = {0}, small = {0};
    int n = 0;
    amd.VendorId = 0x1002;
    amd.DedicatedVideoMemory = (SIZE_T)8 * 1024 * 1024 * 1024;
    other.VendorId = 0x10de;
    soft = amd; soft.Flags = DXGI_ADAPTER_FLAG_SOFTWARE;
    small = amd; small.DedicatedVideoMemory--;
    xvi_vram_note_adapter(&chosen, &n, &other);
    xvi_vram_note_adapter(&chosen, &n, &soft);
    assert(n == 0 && !xvi_vram_adapter_usable(n, &chosen));
    xvi_vram_note_adapter(&chosen, &n, &amd);
    assert(n == 1 && xvi_vram_adapter_usable(n, &chosen));
    xvi_vram_note_adapter(&chosen, &n, &small);
    assert(n == 2 && !xvi_vram_adapter_usable(n, &chosen));
    n = 0; xvi_vram_note_adapter(&chosen, &n, &small);
    assert(n == 1 && !xvi_vram_adapter_usable(n, &chosen));
    xvi_vram_note_adapter(&chosen, &n, &amd);
    assert(n == 2 && !xvi_vram_adapter_usable(n, &chosen));

    const uint64_t base = 10ULL * 1024 * 1024 * 1024;
    const uint64_t draft = 2ULL * 1024 * 1024 * 1024;
    const uint64_t reserve = 1280ULL * 1024 * 1024;
    assert(xvi_muse_resident_need(base, draft, -1, 1) == base + draft + reserve);
    assert(xvi_muse_resident_need(base, draft, 8192, 1) == base + draft + reserve + 8192ULL * 4368);
    assert(xvi_muse_resident_need(base, draft, 8192, 0) == base + draft + reserve + 8192ULL * 7072);
    assert(xvi_muse_resident_need(base, draft, 270336, 1) == xvi_muse_resident_need(base, draft, 65536, 1));
    uint64_t need = xvi_muse_resident_need(base, draft, 8192, 1);
    assert(xvi_muse_budget_ok(need + 100, 100, need));
    assert(!xvi_muse_budget_ok(need + 99, 100, need));
    assert(!xvi_muse_budget_ok(100, 101, 1));
    assert(xvi_muse_resident_need(UINT64_MAX, 1, 0, 1) == UINT64_MAX);
    assert(xvi_muse_resident_need(UINT64_MAX - reserve + 1, 1, 0, 1) == UINT64_MAX);
    assert(xvi_muse_vram_mode(16000, 6000, 9000, 11500) == XVI_MUSE_DIRECT);
    assert(xvi_muse_vram_mode(16000, 4500, 9000, 11500) == XVI_MUSE_DRAFT);
    assert(xvi_muse_vram_mode(16000, 7001, 9000, 11500) == XVI_MUSE_NO_ROOM);
    assert(xvi_muse_vram_mode(16000, 16001, 9000, 11500) == XVI_MUSE_NO_ROOM);
    uint64_t need_direct = xvi_muse_resident_need(base, 0, 8192, 1);
    assert(need_direct > base && need_direct < need);
    assert(xvi_muse_resident_need(base, 0, 8192, 0) > need_direct);
    assert(xvi_muse_resident_need(UINT64_MAX, 0, 8192, 1) == UINT64_MAX);
    assert(xvi_muse_requested_mode(need, need - base, need_direct, need, 0, 0) == XVI_MUSE_NO_ROOM);
    assert(xvi_muse_requested_mode(need, need - need_direct, need_direct, need, -1, 1) == XVI_MUSE_DIRECT);
    assert(xvi_muse_requested_mode(need, need - need_direct, need_direct, need, 1, 1) == XVI_MUSE_NO_ROOM);
    assert(xvi_muse_requested_mode(need, 0, need_direct, need, 1, 1) == XVI_MUSE_DRAFT);
    assert(xvi_muse_requested_mode(need, 0, need_direct, need, 0, 0) == XVI_MUSE_DIRECT);
    assert(xvi_muse_requested_mode(need, 0, need_direct, need, -1, 0) == XVI_MUSE_DIRECT);
    puts("xvi VRAM policy tests passed");
    return 0;
}
