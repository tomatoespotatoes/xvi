/* ============================================================================
 * Muse-Glimmer-1.5 Vision Encoder RDNA4 WMMA kernels (included after
 * ie_vision_wmma_r14.inc; reuses its WMMA helpers and exact erf GELU).
 *
 * Muse geometry: patch 14, temporal 2 (folded into patch weights), 50 layers,
 * dim 1536, ffn 8960, 16 heads x 96, merge 2, pos table 32x32 F32, no biases
 * in the 3-layer projector, exact erf GELU, 32x32-patch sparse windows
 * (every 4th layer + last are global).
 * ========================================================================== */

/* Patch embedding + learned bilinear position embedding -> pre_ln in one
 * launch, in-place residual stream x_out[token, D]:
 *   x = LN(patch_out + pos_emb)   (pre_ln, matching MuseGlimmerVisionModel)
 * patch_out may alias x_out. Grid: (N, 1, 1), Block: (256, 1, 1). */
KERNEL ie_vis_muse_prep_f16(
    const G float *patch_out, const G float *pos_emb,
    const G float *ln_w, const G float *ln_b, G float *x_out,
    u32 N, u32 D, float eps) {
  const u32 n = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (n >= N || D == 0u) return;
  const u32 t = tid();

  if (D <= 2048u && (D & 3u) == 0u) {
    const u32 nv4 = D >> 2u;
    const u32 i0 = t, i1 = t + NT;
    const int has0 = i0 < nv4;
    const int has1 = i1 < nv4;
    const G float *po = patch_out + (vis_r14_u64)n * (vis_r14_u64)D;
    const G float *pe = pos_emb + (vis_r14_u64)n * (vis_r14_u64)D;
    vis_r14_f4 v0 = (vis_r14_f4)(0.0f), v1 = (vis_r14_f4)(0.0f);
    if (has0) {
      const vis_r14_f4 a = ((const G vis_r14_f4 *)po)[i0];
      const vis_r14_f4 b = ((const G vis_r14_f4 *)pe)[i0];
      v0 = a + b;
    }
    if (has1) {
      const vis_r14_f4 a = ((const G vis_r14_f4 *)po)[i1];
      const vis_r14_f4 b = ((const G vis_r14_f4 *)pe)[i1];
      v1 = a + b;
    }
    float s = 0.0f;
    if (has0) s += (v0.x + v0.y) + (v0.z + v0.w);
    if (has1) s += (v1.x + v1.y) + (v1.z + v1.w);
    const float mu = wg_sum(s) / (float)D;
    vis_r14_f4 d0 = (vis_r14_f4)(0.0f), d1 = (vis_r14_f4)(0.0f);
    float vv = 0.0f;
    if (has0) {
      d0 = v0 - mu;
      vv += (d0.x * d0.x + d0.y * d0.y) + (d0.z * d0.z + d0.w * d0.w);
    }
    if (has1) {
      d1 = v1 - mu;
      vv += (d1.x * d1.x + d1.y * d1.y) + (d1.z * d1.z + d1.w * d1.w);
    }
    const float inv = 1.0f / __builtin_sqrtf(wg_sum(vv) / (float)D + eps);
    const G vis_r14_f4 *w4 = (const G vis_r14_f4 *)ln_w;
    const G vis_r14_f4 *b4 = (const G vis_r14_f4 *)ln_b;
    G vis_r14_f4 *xo = (G vis_r14_f4 *)(x_out + (vis_r14_u64)n * (vis_r14_u64)D);
    if (has0) xo[i0] = d0 * (inv * w4[i0]) + b4[i0];
    if (has1) xo[i1] = d1 * (inv * w4[i1]) + b4[i1];
    return;
  }

  const G float *po = patch_out + (vis_r14_u64)n * (vis_r14_u64)D;
  const G float *pe = pos_emb + (vis_r14_u64)n * (vis_r14_u64)D;
  float s = 0.0f;
  for (u32 i = t; i < D; i += NT) s += po[i] + pe[i];
  const float mu = wg_sum(s) / (float)D;
  float vv = 0.0f;
  for (u32 i = t; i < D; i += NT) {
    const float df = (po[i] + pe[i]) - mu;
    vv = __builtin_fmaf(df, df, vv);
  }
  const float inv = 1.0f / __builtin_sqrtf(wg_sum(vv) / (float)D + eps);
  G float *xo = x_out + (vis_r14_u64)n * (vis_r14_u64)D;
  for (u32 i = t; i < D; i += NT)
    xo[i] = __builtin_fmaf(((po[i] + pe[i]) - mu) * inv, ln_w[i], ln_b[i]);
}

/* 2D axial RoPE on separate q[N, D] and k[N, D] f16 buffers, matching
 * llama.cpp build_rope_2d (GGML_ROPE_TYPE_NORMAL, two 48-dim halves):
 * each 48-dim half rotates interleaved pairs (2j, 2j+1); [0,half) uses the
 * width position (px+1) freqs, [half,hd) uses the height position (py+1).
 * Grid: (N, 1, 1), Block: (256, 1, 1). */
KERNEL ie_vis_muse_rope_f16(
    G f16 *q, G f16 *k, const G float *rcos, const G float *rsin,
    u32 N, u32 nh, u32 hd) {
  const u32 n = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (n >= N || hd == 0u) return;
  const u32 half = hd >> 1u;
  const u32 qtr = half >> 1u;
  const u32 D = nh * hd;
  const u32 total = nh * (half >> 1u);
  const G float *cs = rcos + (vis_r14_u64)n * (vis_r14_u64)half;
  const G float *sn = rsin + (vis_r14_u64)n * (vis_r14_u64)half;
  G f16 *qn = q + (vis_r14_u64)n * (vis_r14_u64)D;
  G f16 *kn = k + (vis_r14_u64)n * (vis_r14_u64)D;
  for (u32 idx = tid(); idx < total; idx += NT) {
    const u32 h = idx / qtr;
    const u32 j = idx - h * qtr;
    const float cw = cs[j], sw = sn[j];
    u32 o0 = h * hd + 2u * j, o1 = o0 + 1u;
    float q0 = (float)qn[o0], q1 = (float)qn[o1];
    qn[o0] = (f16)(q0 * cw - q1 * sw);
    qn[o1] = (f16)(q0 * sw + q1 * cw);
    float k0 = (float)kn[o0], k1 = (float)kn[o1];
    kn[o0] = (f16)(k0 * cw - k1 * sw);
    kn[o1] = (f16)(k0 * sw + k1 * cw);
    const float ch = cs[qtr + j], sh = sn[qtr + j];
    o0 = h * hd + half + 2u * j; o1 = o0 + 1u;
    q0 = (float)qn[o0]; q1 = (float)qn[o1];
    qn[o0] = (f16)(q0 * ch - q1 * sh);
    qn[o1] = (f16)(q0 * sh + q1 * ch);
    k0 = (float)kn[o0]; k1 = (float)kn[o1];
    kn[o0] = (f16)(k0 * ch - k1 * sh);
    kn[o1] = (f16)(k0 * sh + k1 * ch);
  }
}

#define VIS_MUSE_LDS __attribute__((address_space(3)))

/* Bidirectional WMMA FlashAttention for Muse (hd=96, 16 heads, separate q/k/v).
 * Query block table `blocks` is triples (q_base, k_start, k_len): all 128
 * queries in a workgroup attend the same contiguous key segment [k_start,
 * k_start + k_len), allowing both full attention and per-window attention.
 * Grid: (n_blocks, nh, 1), Block: (256, 1, 1).
 * LDS: 14,336 B per workgroup. */
typedef struct {
  f16 k[32u * 128u];  /* 32 keys x 96 dims, chunks of 8, XOR-swizzled */
  f16 vt[96u * 32u];  /* 96 dims x 32 keys, key chunks of 8, XOR-swizzled */
} vis_muse_attn_lds_t;

static LDS vis_muse_attn_lds_t vis_muse_attn_lds __attribute__((aligned(16)));

static inline __attribute__((always_inline)) u32 vis_muse_k_off(u32 r, u32 c8) {
  return (r << 7u) + ((c8 ^ (r & 7u)) << 3u);
}

static inline __attribute__((always_inline)) u32 vis_muse_vt_off(u32 d, u32 c8) {
  return (d << 5u) + ((c8 ^ (d & 3u)) << 3u);
}

static inline __attribute__((always_inline)) void vis_muse_attn_load_kv(
    const G f16 *k, const G f16 *v, u32 k_start, u32 k_row_base, u32 bk,
    u32 D, u32 hoff) {
  const u32 t = tid();
  /* K[32, 96]: 32 * 12 chunks of 8 f16 */
#pragma unroll
  for (u32 pass = 0u; pass < 2u; pass++) {
    const u32 ci = t + pass * NT;
    if (ci < 32u * 12u) {
      const u32 r = ci / 12u;
      const u32 c8 = ci - r * 12u;
      vis_r14_h8 val = (vis_r14_h8)(0.0f);
      if (r < bk) {
        const u32 gk = k_start + k_row_base + r;
        const G f16 *kp = k + (vis_r14_u64)gk * (vis_r14_u64)D + hoff + (c8 << 3u);
        val = *(const G vis_r14_h8 *)kp;
      }
      *(VIS_MUSE_LDS vis_r14_h8 *)(vis_muse_attn_lds.k + vis_muse_k_off(r, c8)) = val;
    }
  }
  /* V[32, 96] -> V^T[96, 32] */
#pragma unroll
  for (u32 pass = 0u; pass < 12u; pass++) {
    const u32 e = t + pass * NT;
    if (e < 32u * 96u) {
      const u32 r = e / 96u;
      const u32 d = e - r * 96u;
      f16 vv = (f16)0.0f;
      if (r < bk) {
        const u32 gk = k_start + k_row_base + r;
        vv = v[(vis_r14_u64)gk * (vis_r14_u64)D + hoff + d];
      }
      const u32 off = vis_muse_vt_off(d, r >> 3u) + (r & 7u);
      *(VIS_MUSE_LDS f16 *)(vis_muse_attn_lds.vt + off) = vv;
    }
  }
}

static inline __attribute__((always_inline)) vis_r14_f8 vis_muse_qk16(
    const vis_r14_h8 qa[6], u32 kb16) {
  const u32 l = vis_r14_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 r = (kb16 << 4u) + rl;
  vis_r14_f8 s = (vis_r14_f8)(0.0f);
#pragma unroll
  for (u32 ks = 0u; ks < 6u; ks++) {
    const vis_r14_h8 kf = *(const VIS_MUSE_LDS vis_r14_h8 *)(
        vis_muse_attn_lds.k + vis_muse_k_off(r, (ks << 1u) + hl));
    s = IE_WMMA_F16(kf, qa[ks], s);
  }
  __builtin_amdgcn_sched_barrier(0);
  return s;
}

static inline __attribute__((always_inline)) void vis_muse_pv16(
    vis_r14_h8 pb, vis_r14_f8 o[6], u32 kb16) {
  const u32 l = vis_r14_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 c8 = (kb16 << 1u) + hl;
#pragma unroll
  for (u32 nt = 0u; nt < 6u; nt++) {
    const vis_r14_h8 vf = *(const VIS_MUSE_LDS vis_r14_h8 *)(
        vis_muse_attn_lds.vt + vis_muse_vt_off((nt << 4u) + rl, c8));
    o[nt] = IE_WMMA_F16(vf, pb, o[nt]);
  }
  __builtin_amdgcn_sched_barrier(0);
}

KERNEL ie_vis_muse_attn_f16(
    const G f16 *q, const G f16 *k, const G f16 *v, G f16 *out,
    const G int *blocks, u32 nh, float qscale_log2e) {
  const u32 blk = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  const u32 h = (u32)__builtin_amdgcn_readfirstlane((int)wgid_y());
  if (h >= nh) return;
  const G int *bp = blocks + (vis_r14_u64)blk * 3ull;
  const u32 q_base = (u32)bp[0];
  const u32 k_start = (u32)bp[1];
  const u32 k_len = (u32)bp[2];
  if (k_len == 0u) return;
  const u32 seg_end = k_start + k_len;
  u32 q_count = seg_end - q_base;
  if (q_count > 128u) q_count = 128u;
  if (q_count == 0u) return;

  const u32 D = nh * 96u;
  const u32 hoff = h * 96u;
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 l = vis_r14_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 q_local = (w << 4u) + rl;
  u32 q_ld = q_base + q_local;
  if (q_local >= q_count) q_ld = q_base + q_count - 1u;
  const G f16 *qp = q + (vis_r14_u64)q_ld * (vis_r14_u64)D + hoff;

  vis_r14_h8 qa[6];
#pragma unroll
  for (u32 ks = 0u; ks < 6u; ks++) {
    qa[ks] = *(const G vis_r14_h8 *)(qp + (ks << 4u) + (hl << 3u));
  }

  vis_r14_f8 o[6];
  o[0] = (vis_r14_f8)(0.0f);
  o[1] = (vis_r14_f8)(0.0f);
  o[2] = (vis_r14_f8)(0.0f);
  o[3] = (vis_r14_f8)(0.0f);
  o[4] = (vis_r14_f8)(0.0f);
  o[5] = (vis_r14_f8)(0.0f);
  float m = -__builtin_inff();
  float ls = 0.0f;

  for (u32 k0 = 0u; k0 < k_len; k0 += 32u) {
    const u32 bk = (k_len - k0 < 32u) ? (k_len - k0) : 32u;
    vis_muse_attn_load_kv(k, v, k_start, k0, bk, D, hoff);
    lbarrier();

#pragma unroll
    for (u32 kb16 = 0u; kb16 < 2u; kb16++) {
      const u32 tile_key0 = k0 + (kb16 << 4u);
      if (tile_key0 >= k_len) break;
      vis_r14_f8 s = vis_muse_qk16(qa, kb16);
      const u32 key_base = tile_key0 + (hl << 3u);
#pragma unroll
      for (u32 vv = 0u; vv < 8u; vv++) {
        if (key_base + vv >= k_len) s[vv] = -__builtin_inff();
        else s[vv] *= qscale_log2e;
      }
      float mx = s[0];
#pragma unroll
      for (u32 vv = 1u; vv < 8u; vv++) mx = __builtin_fmaxf(mx, s[vv]);
      mx = __builtin_fmaxf(mx, vis_r14_xrow_f(mx));
      const float mn = __builtin_fmaxf(m, mx);
      if (mn != -__builtin_inff()) {
        if (mn != m) {
          const float rsc = (m == -__builtin_inff()) ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
          o[0] *= rsc; o[1] *= rsc; o[2] *= rsc;
          o[3] *= rsc; o[4] *= rsc; o[5] *= rsc;
          ls *= rsc;
          m = mn;
        }
        vis_r14_h8 pb;
#pragma unroll
        for (u32 vv = 0u; vv < 8u; vv++) {
          const float e = __builtin_amdgcn_exp2f(s[vv] - mn);
          ls += e;
          pb[vv] = (f16)e;
        }
        vis_muse_pv16(pb, o, kb16);
      }
    }
    lbarrier();
  }

  if (q_local < q_count) {
    const float inv = 1.0f / (ls + vis_r14_xrow_f(ls));
    G f16 *op = out + (vis_r14_u64)(q_base + q_local) * (vis_r14_u64)D + hoff + (hl << 3u);
#pragma unroll
    for (u32 nt = 0u; nt < 6u; nt++) {
      const vis_r14_f8 ov = o[nt] * inv;
      *(G vis_r14_h8 *)(op + (nt << 4u)) = (vis_r14_h8){
          (f16)ov[0], (f16)ov[1], (f16)ov[2], (f16)ov[3],
          (f16)ov[4], (f16)ov[5], (f16)ov[6], (f16)ov[7]};
    }
  }
}

/* Un-permute + post_ln (already applied to x in permuted order) + pixel
 * shuffle 2x2 into f16 [n_tok, 4*D] in HF channel-outer order:
 *   out[tok, d*4 + q] = x[inv_perm[raster(2*my+ry, 2*mx+rx)], d]
 *   q = 0..3 -> (r00,r01,r10,r11).
 * Grid: (n_tok, 1, 1), Block: (256, 1, 1). */
KERNEL ie_vis_muse_shuffle_f16(
    const G float *x, const G int *inv_perm, G f16 *out,
    u32 gh, u32 gw, u32 D) {
  const u32 ny = gh >> 1u, nx = gw >> 1u;
  const u32 n_tok = ny * nx;
  const u32 tok = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (tok >= n_tok || D == 0u) return;
  const u32 my = tok / nx;
  const u32 mx = tok - my * nx;
  const u32 t = tid();

  const u32 r00 = (2u * my + 0u) * gw + (2u * mx + 0u);
  const u32 r01 = (2u * my + 0u) * gw + (2u * mx + 1u);
  const u32 r10 = (2u * my + 1u) * gw + (2u * mx + 0u);
  const u32 r11 = (2u * my + 1u) * gw + (2u * mx + 1u);
  const G float *s0 = x + (vis_r14_u64)(u32)inv_perm[r00] * (vis_r14_u64)D;
  const G float *s1 = x + (vis_r14_u64)(u32)inv_perm[r01] * (vis_r14_u64)D;
  const G float *s2 = x + (vis_r14_u64)(u32)inv_perm[r10] * (vis_r14_u64)D;
  const G float *s3 = x + (vis_r14_u64)(u32)inv_perm[r11] * (vis_r14_u64)D;
  G f16 *dp = out + (vis_r14_u64)tok * 4ull * (vis_r14_u64)D;

  if ((D & 3u) == 0u) {
    const u32 nv4 = D >> 2u;
    const G vis_r14_f4 *a0 = (const G vis_r14_f4 *)s0;
    const G vis_r14_f4 *a1 = (const G vis_r14_f4 *)s1;
    const G vis_r14_f4 *a2 = (const G vis_r14_f4 *)s2;
    const G vis_r14_f4 *a3 = (const G vis_r14_f4 *)s3;
    G vis_r14_h4 *dh = (G vis_r14_h4 *)dp;
    for (u32 i = t; i < nv4; i += NT) {
      const vis_r14_f4 v0 = a0[i], v1 = a1[i], v2 = a2[i], v3 = a3[i];
      dh[i * 4u + 0u] = (vis_r14_h4){(f16)v0.x, (f16)v1.x, (f16)v2.x, (f16)v3.x};
      dh[i * 4u + 1u] = (vis_r14_h4){(f16)v0.y, (f16)v1.y, (f16)v2.y, (f16)v3.y};
      dh[i * 4u + 2u] = (vis_r14_h4){(f16)v0.z, (f16)v1.z, (f16)v2.z, (f16)v3.z};
      dh[i * 4u + 3u] = (vis_r14_h4){(f16)v0.w, (f16)v1.w, (f16)v2.w, (f16)v3.w};
    }
    return;
  }
  for (u32 d = t; d < D; d += NT) {
    dp[(vis_r14_u64)d * 4ull + 0ull] = (f16)s0[d];
    dp[(vis_r14_u64)d * 4ull + 1ull] = (f16)s1[d];
    dp[(vis_r14_u64)d * 4ull + 2ull] = (f16)s2[d];
    dp[(vis_r14_u64)d * 4ull + 3ull] = (f16)s3[d];
  }
}
