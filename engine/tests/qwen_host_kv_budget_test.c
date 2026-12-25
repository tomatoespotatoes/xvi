#include "../src/qwen_host_kv_budget.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const uint32_t ctx = 270336u;
    assert(qwen_host_kv_target(ctx, 45271u) == 65536u);
    assert(qwen_host_kv_target(ctx, 65536u) == 65536u);
    assert(qwen_host_kv_target(ctx, 65537u) == ctx);
    assert(qwen_host_kv_target(ctx, ctx) == ctx);
    assert(qwen_host_kv_target(32768u, 30000u) == 32768u);
    puts("Qwen host KV allocation bounds passed");
    return 0;
}
