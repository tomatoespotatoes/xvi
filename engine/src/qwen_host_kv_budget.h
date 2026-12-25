#ifndef IE_QWEN_HOST_KV_BUDGET_H
#define IE_QWEN_HOST_KV_BUDGET_H
#include <stdint.h>

/* Common 32K-64K prompts need only the first tier. One later allocation
 * retains the full advertised context without repeatedly moving the cache. */
static inline uint32_t qwen_host_kv_target(uint32_t context, uint32_t need) {
    return need <= 65536u && context > 65536u ? 65536u : context;
}
#endif
