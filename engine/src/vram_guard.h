#ifndef IE_VRAM_GUARD_H
#define IE_VRAM_GUARD_H
#include <stdint.h>

/* Leave room for small lazy allocations and fluctuations between samples.
 * The DXGI budget and usage include the driver's allocation overhead.
 * Compare by subtraction to avoid wrapping on invalid samples. */
static inline int vram_fits(uint64_t local, uint64_t budget, uint64_t required, uint64_t extra) {
    const uint64_t reserve = 128u << 20;
    return required && local >= required && budget >= local &&
           budget - local >= reserve && budget - local - reserve >= extra;
}

/* PDH counts driver allocations as well as HIP buffers. A small difference
 * in shared usage is normal (alignment and counter sampling). A displaced
 * layer can hide inside that driver overhead on the dedicated side. */
static inline int vram_process_fits(uint64_t dedicated, uint64_t shared, uint64_t nonlocal, uint64_t required) {
    return required && dedicated >= required &&
           (shared <= nonlocal || shared - nonlocal <= (8u << 20));
}
#endif
