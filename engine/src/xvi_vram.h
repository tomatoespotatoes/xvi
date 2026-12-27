#ifndef XVI_VRAM_H
#define XVI_VRAM_H
/* WDDM residency is not reflected reliably by HIP's process-local free memory. */
#define COBJMACROS
#include <windows.h>
#include <dxgi1_2.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <wchar.h>

static void xvi_vram_note_adapter(DXGI_ADAPTER_DESC1 *selected, int *count, const DXGI_ADAPTER_DESC1 *desc) {
    if (desc->VendorId == 0x1002 && !(desc->Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
        *selected = *desc;
        ++*count;
    }
}

static int xvi_vram_adapter_usable(int count, const DXGI_ADAPTER_DESC1 *selected) {
    return count == 1 && selected->DedicatedVideoMemory >= (uint64_t)8 * 1024 * 1024 * 1024;
}

/* Refuse an ambiguous adapter or missing counters in guarded mode. */
static int xvi_vram_sample(uint64_t *capacity, uint64_t *used, LUID *luid) {
    IDXGIFactory1 *factory = NULL;
    DXGI_ADAPTER_DESC1 selected = {0};
    int adapters = 0, ok = 0;
    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory1, (void **)&factory))) return 0;
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1 *adapter = NULL;
        HRESULT hr = IDXGIFactory1_EnumAdapters1(factory, i, &adapter);
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr)) { adapters = 0; break; }
        DXGI_ADAPTER_DESC1 desc;
        if (FAILED(IDXGIAdapter1_GetDesc1(adapter, &desc))) {
            IDXGIAdapter1_Release(adapter);
            adapters = 0;
            break;
        }
        xvi_vram_note_adapter(&selected, &adapters, &desc);
        IDXGIAdapter1_Release(adapter);
    }
    IDXGIFactory1_Release(factory);
    if (!xvi_vram_adapter_usable(adapters, &selected)) return 0;

    PDH_HQUERY query = NULL;
    PDH_HCOUNTER counter = NULL;
    PDH_FMT_COUNTERVALUE_ITEM_W *items = NULL;
    DWORD size = 0, count = 0;
    if (PdhOpenQueryW(NULL, 0, &query) != ERROR_SUCCESS) return 0;
    if (PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &counter) != ERROR_SUCCESS) goto done;
    if (PdhCollectQueryData(query) != ERROR_SUCCESS) goto done;
    if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &size, &count, NULL) != (PDH_STATUS)PDH_MORE_DATA || !size) goto done;
    items = (PDH_FMT_COUNTERVALUE_ITEM_W *)malloc(size);
    if (!items || PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &size, &count, items) != ERROR_SUCCESS) goto done;
    wchar_t prefix[80];
    swprintf(prefix, 80, L"luid_0x%08x_0x%08x_phys_", (unsigned)selected.AdapterLuid.HighPart, (unsigned)selected.AdapterLuid.LowPart);
    uint64_t sum = 0;
    int found = 0;
    for (DWORD i = 0; i < count; ++i) {
        PDH_FMT_COUNTERVALUE *v = &items[i].FmtValue;
        if (_wcsnicmp(items[i].szName, prefix, wcslen(prefix)) != 0) continue;
        if (v->CStatus != PDH_CSTATUS_VALID_DATA && v->CStatus != PDH_CSTATUS_NEW_DATA) continue;
        if (v->largeValue < 0) continue;
        sum += (uint64_t)v->largeValue;
        ++found;
    }
    if (found) {
        *luid = selected.AdapterLuid;
        *capacity = (uint64_t)selected.DedicatedVideoMemory;
        *used = sum > *capacity ? *capacity : sum;
        ok = 1;
    }
done:
    free(items);
    PdhCloseQuery(query);
    return ok;
}

/* The bundled GGUFs have fixed tensor layouts. Use measured RX 9070 XT
 * working sets INCLUDING the native input embedding, SWA rings, scratch,
 * and the selected draft head. GGUF file sizes also include unused tensors
 * and omit some of these allocations. All units below are bytes or MiB. */
#define XVI_MIB 1048576ULL
/* A small direct batch has neither speculative verification nor the
 * transient memory of the larger prefill batches. Live checks still
 * enforce the same DXGI reserve and process counters for every profile. */
static uint64_t xvi_margin(int draft, unsigned chunk) {
    return (!draft && chunk <= 512 ? 640 : 928) * XVI_MIB;
}
typedef struct {
    int draft, ctx, chunk;
    uint64_t need;
} xvi_profile;

static uint64_t xvi_resident_need(int muse, int draft, int q4, unsigned ctx, unsigned chunk) {
    /* Long Qwen uses Swift IQ2_XXS with a packed IQ4_NL lookup. Short
     * Qwen uses RCO IQ2_S with Q8 KV and its native BF16 lookup. */
    /* In the guarded Muse profile the ten draft convolution projections
     * use Q8_0 (112 MiB) instead of expanded FP32 (422 MiB). */
    uint64_t fixed = muse ? (draft ? 13130 : 11180) : (draft ? 13416 : 12960);
    if (!muse && ctx > 65536u) fixed -= 1520;
    if (muse && !q4) fixed += 36;  /* 39 sliding-window layers */
    if (chunk > 512) fixed += ((uint64_t)(chunk - 512) * (muse ? 480 : 400) + 1023) / 1024;
    if (muse && chunk > 2048) fixed += q4 ? 49 : 83; /* 4096 -> 8192 ring */
    /* 13 global Muse layers, or 10 Qwen layers plus QSA keys and scores.
     * QSA is allocated to the final capacity on the resident path. */
    const uint64_t per_token = muse ? 26u * (q4 ? 160u : 272u) : 20u * (q4 ? 320u : 544u) + 330u + 64u;
    return fixed * XVI_MIB + per_token * ctx + xvi_margin(draft, chunk);
}

/* The context is a contract. Reduce the prefill batch or drop speculative
 * decoding before refusing a request that cannot stay within the budget. */
static xvi_profile xvi_fit(uint64_t available, int muse, int q4, int allow_draft,
                           int requested, int ctx, int max_ctx, int chunk) {
    const int first = allow_draft && requested != 0;
    const int last = requested > 0;
    const int window = ctx ? ctx : max_ctx;
    const int min_chunk = chunk ? chunk : 512;
    for (int draft = first; draft >= last; --draft) {
        const int preferred = chunk ? chunk : (muse && !draft ? 2048 : 1024);
        for (int c = preferred; c >= min_chunk; c /= 2) {
            if (draft && c < 16) continue;
            const uint64_t need = xvi_resident_need(muse, draft, q4, window, c);
            if (need <= available) return (xvi_profile){draft, window, c, need};
        }
    }
    return (xvi_profile){0};
}
#endif
