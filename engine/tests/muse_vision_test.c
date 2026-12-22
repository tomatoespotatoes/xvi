/* muse_vision_test.c -- Muse-Glimmer vision encoder CPU vs GPU parity + timing. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common.h"
#include "../src/backend.h"
#include "../src/gen.h"
#include "../src/vision.h"

static float *make_image(uint32_t W, uint32_t H) {
  float *chw = calloc((size_t)3u * W * H, 4u);
  const uint32_t ph = H / 2u, pw = W / 2u;
  for (uint32_t y = 0; y < H; y++) {
    for (uint32_t x = 0; x < W; x++) {
      const size_t i = (size_t)y * W + x;
      const int top = y < ph, left = x < pw;
      if (top && left) { chw[0 * W * H + i] = 1.0f; chw[1 * W * H + i] = -1.0f; chw[2 * W * H + i] = -1.0f; }
      else if (top && !left) { chw[0 * W * H + i] = -1.0f; chw[1 * W * H + i] = -1.0f; chw[2 * W * H + i] = 1.0f; }
      else if (!top && left) { chw[0 * W * H + i] = -1.0f; chw[1 * W * H + i] = 1.0f; chw[2 * W * H + i] = -1.0f; }
      else { chw[0 * W * H + i] = 1.0f; chw[1 * W * H + i] = 1.0f; chw[2 * W * H + i] = 1.0f; }
    }
  }
  return chw;
}

int main(int argc, char **argv) {
  const char *mmproj = argc > 1 ? argv[1] : "../../models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf";
  const char *hsaco = argc > 2 ? argv[2] : "build/ie_kernels_q8.hsaco";
  const uint32_t W = 28u, H = 28u;
  float *img = make_image(W, H);

  vision_ctx *vcpu = vision_open(mmproj, NULL, 0);
  vision_emb e_cpu = {0};
  double t0 = now_ms();
  if (!vision_encode_f32(vcpu, img, W, H, &e_cpu)) { fprintf(stderr, "FAIL cpu encode\n"); return 1; }
  printf("CPU 28x28: n_tok=%u (%ux%u, dim=%u) in %.1f ms\n", e_cpu.n_tok, e_cpu.nx, e_cpu.ny, e_cpu.proj_dim, now_ms() - t0);
  vision_close(vcpu);

  gpu_stream_init();
  vision_ctx *vgpu = vision_open(mmproj, hsaco, e_cpu.proj_dim);
  vision_emb e_gpu = {0};
  t0 = now_ms();
  if (!vision_encode_f32(vgpu, img, W, H, &e_gpu)) { fprintf(stderr, "FAIL gpu encode\n"); return 1; }
  printf("GPU 28x28: n_tok=%u (%ux%u) in %.1f ms\n", e_gpu.n_tok, e_gpu.nx, e_gpu.ny, now_ms() - t0);

  const size_t ntot = (size_t)e_gpu.n_tok * e_gpu.proj_dim;
  double max_diff = 0.0, mean_diff = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
  for (size_t i = 0; i < ntot; i++) {
    const double a = e_gpu.embd[i], b = e_cpu.embd[i];
    const double d = fabs(a - b);
    if (d > max_diff) max_diff = d;
    mean_diff += d;
    dot += a * b; n1 += a * a; n2 += b * b;
  }
  mean_diff /= (double)ntot;
  const double cos_sim = dot / (sqrt(n1) * sqrt(n2) + 1e-30);
  printf("GPU vs CPU: max_abs_diff=%.6g mean=%.6g cos_sim=%.9f\n", max_diff, mean_diff, cos_sim);
  printf("GPU row0[:4] = [%.5f, %.5f, %.5f, %.5f]\n", e_gpu.embd[0], e_gpu.embd[1], e_gpu.embd[2], e_gpu.embd[3]);
  printf("CPU row0[:4] = [%.5f, %.5f, %.5f, %.5f]\n", e_cpu.embd[0], e_cpu.embd[1], e_cpu.embd[2], e_cpu.embd[3]);
  vision_emb_free(&e_cpu);
  vision_emb_free(&e_gpu);
  vision_close(vgpu);
  free(img);
  return (max_diff > 5e-2 || cos_sim < 0.999) ? 1 : 0;
}
