/* Address and stride parity across batches and speculative branches. */
#include "../src/common.h"
#include "../src/model.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { HEADS = 30, WIDTH = 4, ROWS = 19, STRIDE = HEADS * WIDTH + 3, COUNT = 75 };
static float table[HEADS * ROWS][WIDTH], out[COUNT][STRIDE];
static model m;

static void check(uint32_t t, uint32_t current, uint32_t prev, uint32_t older) {
  uint64_t key = current * m.ple_mult[0] ^ prev * m.ple_mult[1];
  for (unsigned h = 0; h < HEADS; ++h) {
    if (h == HEADS / 2) key ^= older * m.ple_mult[2];
    const unsigned row = h * ROWS + key % ROWS;
    assert(!memcmp(&out[t][h * WIDTH], table[row], WIDTH * sizeof(float)));
  }
  for (unsigned j = HEADS * WIDTH; j < STRIDE; ++j) assert(out[t][j] == -1);
}

int main(void) {
  m.n_ple = 1;
  m.ple_type = GGML_F32;
  m.ple_data = (const uint8_t *)table;
  m.ple_row_bytes = sizeof table[0];
  m.ple_hd = WIDTH;
  m.ple_n_heads = HEADS;
  m.ple_ngram = 3;
  m.ple_hpn = HEADS / 2;
  m.ple_mult[0] = 17; m.ple_mult[1] = 71; m.ple_mult[2] = 13;
  m.ple_eos = 0;
  for (unsigned h = 0; h < HEADS; ++h) {
    m.ple_head_vocab[h] = ROWS;
    m.ple_head_off[h] = h * ROWS;
  }
  for (unsigned r = 0; r < HEADS * ROWS; ++r)
    for (unsigned j = 0; j < WIDTH; ++j) table[r][j] = (float)(r * WIDTH + j);
  uint32_t toks[COUNT + 2];
  for (unsigned i = 0; i < COUNT + 2; ++i) toks[i] = i + 1;
  toks[35] = m.ple_eos;
  for (unsigned i = 0; i < COUNT; ++i)
    for (unsigned j = 0; j < STRIDE; ++j) out[i][j] = -1;
  model_ple_gather(&m, toks, 2, COUNT, out[0], STRIDE);
  for (unsigned i = 0; i < COUNT; ++i)
    check(i, toks[i + 2], toks[i + 1], toks[i + 1] ? toks[i] : m.ple_eos);

  /* First two children share a parent. The grandchild follows child 1. */
  uint32_t branch[] = {7, 9, 11, 13};
  unsigned char paths[16 + 16 * 16] = {0, 1, 1, 2};
  paths[16 + 3 * 16 + 1] = 1;
  model_ple_gather_tree(&m, toks, branch, paths, 2, 4, out[0], STRIDE);
  check(0, 7, 2, 1);
  check(1, 9, 7, 2);
  check(2, 11, 7, 2);
  check(3, 13, 9, 7);
  puts("PLE prompt and tree gather tests passed");
  return 0;
}
