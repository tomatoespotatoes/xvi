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

/* Sample the sole non-software AMD adapter with at least 8 GiB; leave defaults unchanged if ambiguous. */
static int xvi_vram_sample(uint64_t *capacity, uint64_t *used) {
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
        *capacity = (uint64_t)selected.DedicatedVideoMemory;
        *used = sum > *capacity ? *capacity : sum;
        ok = 1;
    }
done:
    free(items);
    PdhCloseQuery(query);
    return ok;
}
/* Estimate resident needs; a failed or ambiguous sample preserves the old default. */
static int xvi_file_bytes(const wchar_t *path, uint64_t *size) {
    WIN32_FILE_ATTRIBUTE_DATA data;
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &data)) return 0;
    if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return 0;
    *size = ((uint64_t)data.nFileSizeHigh << 32) | data.nFileSizeLow;
    return 1;
}
static uint64_t xvi_muse_resident_need(uint64_t base, uint64_t draft, int ctx, int q4) {
    uint64_t tokens = ctx > 65536 ? 65536 : (ctx > 0 ? (uint64_t)ctx : 0);
    /* Model & drafter files, runtime/workspace headroom, plus up to 64K KV. */
    uint64_t reserve = (uint64_t)(draft ? 1280 : 768) * 1024 * 1024 + tokens * (q4 ? 4368 : 7072);
    if (base > UINT64_MAX - draft) return UINT64_MAX;
    uint64_t files = base + draft;
    if (files > UINT64_MAX - reserve) return UINT64_MAX;
    return files + reserve;
}
static int xvi_muse_budget_ok(uint64_t cap, uint64_t used, uint64_t need) {
    return used <= cap && cap - used >= need;
}

enum { XVI_MUSE_NO_ROOM = -1, XVI_MUSE_DIRECT = 0, XVI_MUSE_DRAFT = 1 };

static int xvi_muse_vram_mode(uint64_t cap, uint64_t used, uint64_t base, uint64_t draft_need) {
    if (!xvi_muse_budget_ok(cap, used, base)) return XVI_MUSE_NO_ROOM;
    return xvi_muse_budget_ok(cap, used, draft_need) ? XVI_MUSE_DRAFT : XVI_MUSE_DIRECT;
}

static int xvi_muse_requested_mode(uint64_t cap, uint64_t used, uint64_t direct_need,
                                   uint64_t draft_need, int requested, int known_draft) {
    if (requested > 0)
        return known_draft && xvi_muse_budget_ok(cap, used, draft_need) ? XVI_MUSE_DRAFT : XVI_MUSE_NO_ROOM;
    if (requested == 0 || !known_draft)
        return xvi_muse_budget_ok(cap, used, direct_need) ? XVI_MUSE_DIRECT : XVI_MUSE_NO_ROOM;
    return xvi_muse_vram_mode(cap, used, direct_need, draft_need);
}
static int xvi_muse_launch_mode(const wchar_t *base_path, const wchar_t *draft_path, int ctx, int q4,
                                int requested, int gpu_override, int allow_paging) {
    const int fallback = draft_path ? XVI_MUSE_DRAFT : XVI_MUSE_DIRECT;
    if (allow_paging) {
        fprintf(stderr, "xvi: Muse VRAM admission bypassed by --allow-vram-paging.\n");
        return fallback;
    }
    uint64_t cap, used, base, draft;
    if (gpu_override || !xvi_vram_sample(&cap, &used) || !xvi_file_bytes(base_path, &base)) {
        fprintf(stderr, "xvi: Muse VRAM admission unavailable for this configuration; paging is possible.\n");
        return fallback;
    }
    const uint64_t available = used <= cap ? cap - used : 0;
    const double gib = 1073741824.0;
    const int known_draft = draft_path && xvi_file_bytes(draft_path, &draft);
    const uint64_t direct_need = xvi_muse_resident_need(base, 0, ctx, q4);
    const uint64_t draft_need = known_draft ? xvi_muse_resident_need(base, draft, ctx, q4) : UINT64_MAX;
    const int mode = xvi_muse_requested_mode(cap, used, direct_need, draft_need, requested, known_draft);
    fprintf(stderr, "xvi: WDDM free %.2f GiB; Muse direct needs about %.2f GiB",
            (double)available / gib, (double)direct_need / gib);
    if (known_draft) fprintf(stderr, "; DFlash needs about %.2f GiB", (double)draft_need / gib);
    fputs(".\n", stderr);
    if (mode == XVI_MUSE_NO_ROOM)
        fprintf(stderr, "xvi: this Muse profile risks paging. Free VRAM%s or explicitly pass --allow-vram-paging.\n",
                requested > 0 && xvi_muse_budget_ok(cap, used, direct_need) ? " or use --draft off" : "");
    else if (known_draft && mode == XVI_MUSE_DIRECT)
        fprintf(stderr, "xvi: low VRAM headroom; using direct decode.\n");
    return mode;
}

#endif
