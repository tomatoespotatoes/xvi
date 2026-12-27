/* Windows: gcc -O2 -std=c11 -Wno-unused-function engine/tests/xvi_vram_test.c -o vram-test.exe -ldxgi -lpdh -luuid && ./vram-test.exe */
#include "../src/xvi_vram.h"
#include <assert.h>
#include "../src/vram_guard.h"
int main(void) {
    const uint64_t work = 13u * 1024u * XVI_MIB, budget = work + 128u * XVI_MIB;
    assert(vram_fits(work, budget, work, 0));
    assert(!vram_fits(work, budget - 1, work, 0));
    assert(!vram_fits(work - 1, budget, work, 0));
    assert(!vram_fits(work, work - 1, work, 0));
    assert(!vram_fits(work, budget, 0, 0));
    assert(!vram_fits(work, budget, work, 1));
    assert(vram_fits(work, budget + 1, work, 1));
    assert(!vram_fits(work, UINT64_MAX, work, UINT64_MAX));
    const uint64_t transfer = 90 * XVI_MIB;
    assert(vram_process_fits(work, transfer + 128 * 1024, transfer, work));
    assert(vram_process_fits(work, 0, transfer, work));
    assert(!vram_process_fits(work - 1, transfer, transfer, work));
    assert(!vram_process_fits(work + 160 * XVI_MIB, transfer + 82 * XVI_MIB, transfer, work));
    assert(!vram_process_fits(work, UINT64_MAX, transfer, work));
    assert(!vram_process_fits(0, 0, 0, 0));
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

    for (int muse = 0; muse <= 1; ++muse) {
        for (int q4 = 0; q4 <= 1; ++q4) {
            const int full = 270336;
            const uint64_t direct = xvi_resident_need(muse, 0, q4, full, 512);
            const uint64_t draft = xvi_resident_need(muse, 1, q4, full, 512);
            assert(draft > direct);
            assert(xvi_resident_need(muse, 1, q4, 131072, 512) < draft);
            assert(xvi_resident_need(muse, 1, q4, full, 1024) > draft);
            assert(!xvi_fit(direct - 1, muse, q4, 1, -1, full, full, 0).ctx);
            assert(!xvi_fit(direct - 1, muse, q4, 1, -1, 0, full, 0).ctx);
            assert(xvi_fit(direct, muse, q4, 1, -1, 0, full, 0).ctx == full);
            assert(!xvi_fit(draft - 1, muse, q4, 1, 1, full, full, 0).ctx);
            assert(!xvi_fit(draft, muse, q4, 1, 1, full, full, 1024).ctx);
            assert(!xvi_fit(draft, muse, q4, 0, 1, full, full, 512).ctx);
            xvi_profile p = xvi_fit(draft, muse, q4, 1, -1, full, full, 512);
            assert(p.ctx == full && p.draft && p.need == draft);
            p = xvi_fit(draft - 1, muse, q4, 1, -1, full, full, 512);
            assert(!p.draft && p.ctx == full && p.need == direct);
            p = xvi_fit(draft, muse, q4, 1, 0, 0, full, 512);
            assert(!p.draft && p.ctx == full);
            const uint64_t small = xvi_resident_need(muse, 1, q4, 32768, 512);
            p = xvi_fit(small, muse, q4, 1, -1, 32768, full, 0);
            assert(p.draft && p.ctx == 32768 && p.chunk == 512);
            assert(!xvi_fit(small - 1, muse, q4, 1, -1, 0, full, 0).draft);
            assert(!xvi_fit(0, muse, q4, 0, -1, 0, full, 0).ctx);
            assert(xvi_fit(UINT64_MAX, muse, q4, 1, 1, 0, full, 0).ctx == full);
            for (uint64_t mb = 11000; mb <= 18000; mb += 13) {
                p = xvi_fit(mb * XVI_MIB, muse, q4, 1, -1, 0, full, 0);
                assert((!p.ctx || p.ctx == full) && p.need <= mb * XVI_MIB);
                if (p.ctx) assert(p.need == xvi_resident_need(muse, p.draft, q4, p.ctx, p.chunk));
            }
        }
    }
    assert(xvi_resident_need(1, 0, 1, 65536, 512) < xvi_resident_need(1, 0, 0, 65536, 512));
    /* With 13.55 GiB available, a 512-token direct batch still fits. */
    const xvi_profile tight = xvi_fit(13875 * XVI_MIB, 0, 1, 1, -1, 0, 270336, 0);
    assert(!tight.draft && tight.ctx == 270336 && tight.chunk == 512);
    /* A KV override changes the record size but never the selected weights. */
    for (unsigned ctx = 32768; ctx <= 262144; ctx *= 2)
        assert(xvi_resident_need(0, 0, 0, ctx, 512) - xvi_resident_need(0, 0, 1, ctx, 512)
               == (uint64_t)ctx * 20 * (544 - 320));
    puts("xvi VRAM policy tests passed");
    return 0;
}
