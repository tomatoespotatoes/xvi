/* muse_pattern_test.c -- compare Muse-Glimmer vision output with llama-mtmd-debug
 * synthetic inputs (red/cb/rainbow) fed directly as preprocessed CHW values. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common.h"
#include "../src/backend.h"
#include "../src/gen.h"
#include "../src/vision.h"

static float *make_pattern(const char *name, uint32_t N) {
  float *chw = calloc((size_t)3u * N * N, 4u);
  if (!chw) exit(2);
  const size_t plane = (size_t)N * N;
  if (!strcmp(name, "red")) {
    for (size_t i = 0; i < plane; i++) chw[0 * plane + i] = 1.0f;
  } else if (!strcmp(name, "cb")) {
    for (uint32_t y = 0; y < N; y++) {
      for (uint32_t x = 0; x < N; x++) {
        const float v = ((x + y) % 2u) ? 0.0f : 1.0f;
        chw[0 * plane + (size_t)y * N + x] = v;
        chw[1 * plane + (size_t)y * N + x] = v;
        chw[2 * plane + (size_t)y * N + x] = v;
      }
    }
  } else if (!strcmp(name, "rainbow")) {
    const float cx = N / 2.0f, cy = N / 2.0f;
    const float max_dist = sqrtf(cx * cx + cy * cy);
    for (uint32_t y = 0; y < N; y++) {
      for (uint32_t x = 0; x < N; x++) {
        float dx = (float)x - cx, dy = (float)y - cy;
        float hue = atan2f(dy, dx) / (2.0f * 3.14159265f);
        if (hue < 0.0f) hue += 1.0f;
        float sat = sqrtf(dx * dx + dy * dy) / max_dist;
        if (sat > 1.0f) sat = 1.0f;
        float h6 = hue * 6.0f;
        int i6 = (int)h6;
        float f = h6 - (float)i6;
        float p = 1.0f - sat;
        float q = 1.0f - sat * f;
        float t = 1.0f - sat * (1.0f - f);
        float r, g, b;
        switch (i6 % 6) {
          case 0: r = 1; g = t; b = p; break;
          case 1: r = q; g = 1; b = p; break;
          case 2: r = p; g = 1; b = t; break;
          case 3: r = p; g = q; b = 1; break;
          case 4: r = t; g = p; b = 1; break;
          default: r = 1; g = p; b = q; break;
        }
        const size_t i = (size_t)y * N + x;
        chw[0 * plane + i] = r;
        chw[1 * plane + i] = g;
        chw[2 * plane + i] = b;
      }
    }
  } else {
    fprintf(stderr, "unknown pattern %s\n", name);
    exit(2);
  }
  return chw;
}

int main(int argc, char **argv) {
  const char *mmproj = argc > 1 ? argv[1] : "../models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf";
  const char *hsaco = argc > 2 ? argv[2] : "build/ie_kernels_q8.hsaco";
  const char *pat = argc > 3 ? argv[3] : "red";
  const uint32_t N = argc > 4 ? (uint32_t)atoi(argv[4]) : 28u;
  const int use_gpu = argc > 5 ? atoi(argv[5]) : 0;
  float *img = make_pattern(pat, N);

  vision_ctx *vc;
  if (use_gpu) {
    gpu_stream_init();
    vc = vision_open(mmproj, hsaco, 0);
  } else {
    vc = vision_open(mmproj, NULL, 0);
  }
  vision_emb e = {0};
  double t0 = now_ms();
  if (!vision_encode_f32(vc, img, N, N, &e)) {
    fprintf(stderr, "FAIL encode\n");
    return 1;
  }
  printf("%s %ux%u %s: n_tok=%u (%ux%u) dim=%u in %.1f ms\n", pat, N, N,
         use_gpu ? "GPU" : "CPU", e.n_tok, e.nx, e.ny, e.proj_dim, now_ms() - t0);
  double sum = 0.0;
  const size_t nt = (size_t)e.n_tok * e.proj_dim;
  for (size_t i = 0; i < nt; i++) sum += e.embd[i];
  printf("sum = %.6f\n", sum);
  for (uint32_t t = 0; t < e.n_tok; t++) {
    const float *r = e.embd + (size_t)t * e.proj_dim;
    printf("tok%u: [ %.4f %.4f %.4f ... %.4f %.4f %.4f ]\n", t,
           r[0], r[1], r[2], r[e.proj_dim - 3], r[e.proj_dim - 2], r[e.proj_dim - 1]);
  }
  const char *out = getenv("IE_MUSE_PATTERN_DUMP");
  if (out && out[0]) {
    FILE *f = fopen(out, "wb");
    if (f) { fwrite(e.embd, 4, nt, f); fclose(f); }
  }
  vision_emb_free(&e);
  vision_close(vc);
  free(img);
  return 0;
}
