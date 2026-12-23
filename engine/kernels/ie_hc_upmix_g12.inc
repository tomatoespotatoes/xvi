/* ie_hc_upmix_g12.inc -- Qwen4 HC w_up GEMM + ie_hc_mix for prompt chunks on gfx12.
 *
 * Same tiling and math as the gfx11 ie_hc_upmix_t: grid x = n / 32 dim blocks, grid y = windows of 32 tokens.
 * A workgroup's 8 waves cover the 4 streams x 2 16-row halves of one 32-dim block; each wave computes 16 rows
 * x 32 tokens with the native 16x16x16 i8 WMMA (same accumulation order and scales as ie_gemm_q8r), then the
 * gate values are mixed with xn and quantized exactly as ie_hc_mix. */
#if defined(__GFX12__) && !defined(IE_MEGA)
static LDS union {
  struct {
    u8 x[32u][272u] __attribute__((aligned(16)));
    float sx[32u][8u];
    float ws[8u][128u];
  } s;
  float gate[32u][128u];
} hc_upmix_lds __attribute__((aligned(16)));

KERNEL ie_hc_upmix_t(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *xn, u32 as, G float *out,
                     u32 bs, G u8 *qo, u32 qstr, u32 n, float escale, u32 T) {
  const u32 d0 = wgid() * 32u, p0 = tokid() * 32u;
  if (p0 >= T) return;
  const u32 np = T - p0 < 32u ? T - p0 : 32u;
  const u32 t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;

  /* Stage the 32 tokens' Q8 rows and scales in LDS once. */
  for (u32 i = t0; i < 32u * 16u; i += NT) {
    const u32 pj = i >> 4u, o = i & 15u;
    u32x4 qv = (u32x4)(0u);
    if (pj < np) qv = *(const G u32x4 *)(xq + (unsigned long)(p0 + pj) * xs + o * 16u);
    *(LDSP u32x4 *)(hc_upmix_lds.s.x[pj] + o * 16u) = qv;
  }
  for (u32 i = t0; i < 32u * 8u; i += NT) {
    const u32 pj = i >> 3u, k = i & 7u;
    float dv = 0.0f;
    if (pj < np) dv = ((const G float *)(xq + (unsigned long)(p0 + pj) * xs + 256u))[k];
    hc_upmix_lds.s.sx[pj][k] = dv;
  }
  for (u32 i = t0; i < 8u * 128u; i += NT) {
    const u32 k = i >> 7u, row = i & 127u, wv = row >> 4u, r16 = row & 15u;
    const u32 grow = (wv >> 1u) * n + d0 + ((wv & 1u) * 16u) + r16;
    hc_upmix_lds.s.ws[k][row] = (float)qs[(unsigned long)grow * 8u + k];
  }
  lbarrier();

  const u32 rw = (w >> 1u) * n + d0 + ((w & 1u) * 16u);
  const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 256ul;
  f8 acc[2];
  acc[0] = (f8)(0.0f), acc[1] = (f8)(0.0f);
  const v8i zm = (v8i)(0x4B400000);
  for (u32 k = 0; k < 8u; k++) {
    const u32x4 wv = *(const G u32x4 *)(wrow + k * 32u + 16u * h);
    const v2i a0 = {(int)wv.x, (int)wv.y}, a1 = {(int)wv.z, (int)wv.w};
    const f8 sw = *(const LDSP f8 *)&hc_upmix_lds.s.ws[k][w * 16u + 8u * h];
#pragma unroll
    for (u32 j = 0; j < 2u; j++) {
      const LDSP u8 *pb = hc_upmix_lds.s.x[16u * j + c] + k * 32u + 16u * h;
      const u32x4 bv = *(const LDSP u32x4 *)pb;
      const v2i b0 = {(int)bv.x, (int)bv.y}, b1 = {(int)bv.z, (int)bv.w};
      const float dx = hc_upmix_lds.s.sx[16u * j + c][k];
      v8i cc = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      cc = IE_WMMA_IU8(1, a1, 1, b1, cc, 0);
      acc[j] += (sw * dx) * (__builtin_bit_cast(f8, cc) - 12582912.0f);
    }
  }
  lbarrier();
#pragma unroll
  for (u32 j = 0; j < 2u; j++) {
    const u32 pj = 16u * j + c;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) hc_upmix_lds.gate[pj][w * 16u + 8u * h + v] = acc[j][v];
  }
  lbarrier();

  const u32 d = d0 + l;
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 pj = w + 8u * i;
    if (pj >= np) break;
    const u32 tt = p0 + pj;
    const G float *ap = (const G float *)((const G u8 *)xn + (unsigned long)tt * as) + d;
    float accm = 0.0f;
#pragma unroll
    for (u32 s = 0; s < 4u; s++) accm += ap[s * n] * sigmoidf(hc_upmix_lds.gate[pj][s * 32u + l]);
    const float yv = accm * escale;
    ((G float *)((G u8 *)out + (unsigned long)tt * bs))[d] = yv;
    if (qo) quant_wave(yv, d >> 5u, qo + (unsigned long)tt * qstr, n >> 5u);
  }
}

/* The RN variant: xn = (combined_res * inv_rms) * nw is recomputed from the norm_rn outputs, so the norm pass
 * skips the xn float write. Handles the 64-token grid of the gfx11 launcher as two 32-token windows. */
KERNEL ie_hc_upmix_rn_t(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G float *rn, u32 rns,
                        const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                        u32 n, float escale, u32 T) {
  const u32 d0 = wgid() * 32u, t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];
  for (u32 sub = 0; sub < 2u; sub++) {
    const u32 p0 = tokid() * 64u + sub * 32u;
    if (p0 >= T) break;
    const u32 np = T - p0 < 32u ? T - p0 : 32u;
    for (u32 i = t0; i < 32u * 16u; i += NT) {
      const u32 pj = i >> 4u, o = i & 15u;
      u32x4 qv = (u32x4)(0u);
      if (pj < np) qv = *(const G u32x4 *)(xq + (unsigned long)(p0 + pj) * xs + o * 16u);
      *(LDSP u32x4 *)(hc_upmix_lds.s.x[pj] + o * 16u) = qv;
    }
    for (u32 i = t0; i < 32u * 8u; i += NT) {
      const u32 pj = i >> 3u, k = i & 7u;
      float dv = 0.0f;
      if (pj < np) dv = ((const G float *)(xq + (unsigned long)(p0 + pj) * xs + 256u))[k];
      hc_upmix_lds.s.sx[pj][k] = dv;
    }
    for (u32 i = t0; i < 8u * 128u; i += NT) {
      const u32 k = i >> 7u, row = i & 127u, wv = row >> 4u, r16 = row & 15u;
      const u32 grow = (wv >> 1u) * n + d0 + ((wv & 1u) * 16u) + r16;
      hc_upmix_lds.s.ws[k][row] = (float)qs[(unsigned long)grow * 8u + k];
    }
    lbarrier();

    const u32 rw = (w >> 1u) * n + d0 + ((w & 1u) * 16u);
    const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 256ul;
    f8 acc[2];
    acc[0] = (f8)(0.0f), acc[1] = (f8)(0.0f);
    const v8i zm = (v8i)(0x4B400000);
    for (u32 k = 0; k < 8u; k++) {
      const u32x4 wv = *(const G u32x4 *)(wrow + k * 32u + 16u * h);
      const v2i a0 = {(int)wv.x, (int)wv.y}, a1 = {(int)wv.z, (int)wv.w};
      const f8 sw = *(const LDSP f8 *)&hc_upmix_lds.s.ws[k][w * 16u + 8u * h];
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
        const LDSP u8 *pb = hc_upmix_lds.s.x[16u * j + c] + k * 32u + 16u * h;
        const u32x4 bv = *(const LDSP u32x4 *)pb;
        const v2i b0 = {(int)bv.x, (int)bv.y}, b1 = {(int)bv.z, (int)bv.w};
        const float dx = hc_upmix_lds.s.sx[16u * j + c][k];
        v8i cc = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        cc = IE_WMMA_IU8(1, a1, 1, b1, cc, 0);
        acc[j] += (sw * dx) * (__builtin_bit_cast(f8, cc) - 12582912.0f);
      }
    }
    lbarrier();
#pragma unroll
    for (u32 j = 0; j < 2u; j++) {
      const u32 pj = 16u * j + c;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) hc_upmix_lds.gate[pj][w * 16u + 8u * h + v] = acc[j][v];
    }
    lbarrier();

    const u32 d = d0 + l;
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = w + 8u * i;
      if (pj >= np) break;
      const u32 tt = p0 + pj;
      const G float *rp = (const G float *)((const G u8 *)rn + (unsigned long)tt * rns) + d;
      const G float *rip = (const G float *)((const G u8 *)rs_inv + (unsigned long)tt * rsis);
      float accm = 0.0f;
#pragma unroll
      for (u32 s = 0; s < 4u; s++)
        accm += (rp[s * n] * rip[s] * nwv[s]) * sigmoidf(hc_upmix_lds.gate[pj][s * 32u + l]);
      const float yv = accm * escale;
      ((G float *)((G u8 *)out + (unsigned long)tt * bs))[d] = yv;
      if (qo) quant_wave(yv, d >> 5u, qo + (unsigned long)tt * qstr, n >> 5u);
    }
    lbarrier();
  }
}

/* BF16 half-precision RN variant (Patch 12B port to gfx12): RN is read as BF16 (half the bytes of the f32 RN),
 * same tiling and math as ie_hc_upmix_rn_t, plus an optional NULL out (dead OP_HC_MIX result) and NT output store. */
static inline __attribute__((always_inline)) void hc_upmix_rn_bf16_t_body(
    const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
    const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
    u32 n, float escale, u32 T, const int nt_out) {
  const u32 d0 = wgid() * 32u, t0 = tid(), w = t0 >> 5u, l = lane(), h = l >> 4u, c = l & 15u;
  float nwv[4];
#pragma unroll
  for (u32 s = 0; s < 4u; s++) nwv[s] = nw[s * n + d0 + l];
  for (u32 sub = 0; sub < 2u; sub++) {
    const u32 p0 = tokid() * 64u + sub * 32u;
    if (p0 >= T) break;
    const u32 np = T - p0 < 32u ? T - p0 : 32u;
    for (u32 i = t0; i < 32u * 16u; i += NT) {
      const u32 pj = i >> 4u, o = i & 15u;
      u32x4 qv = (u32x4)(0u);
      if (pj < np) qv = *(const G u32x4 *)(xq + (unsigned long)(p0 + pj) * xs + o * 16u);
      *(LDSP u32x4 *)(hc_upmix_lds.s.x[pj] + o * 16u) = qv;
    }
    for (u32 i = t0; i < 32u * 8u; i += NT) {
      const u32 pj = i >> 3u, k = i & 7u;
      float dv = 0.0f;
      if (pj < np) dv = ((const G float *)(xq + (unsigned long)(p0 + pj) * xs + 256u))[k];
      hc_upmix_lds.s.sx[pj][k] = dv;
    }
    for (u32 i = t0; i < 8u * 128u; i += NT) {
      const u32 k = i >> 7u, row = i & 127u, wv = row >> 4u, r16 = row & 15u;
      const u32 grow = (wv >> 1u) * n + d0 + ((wv & 1u) * 16u) + r16;
      hc_upmix_lds.s.ws[k][row] = (float)qs[(unsigned long)grow * 8u + k];
    }
    lbarrier();

    const u32 rw = (w >> 1u) * n + d0 + ((w & 1u) * 16u);
    const G u8 *wrow = (const G u8 *)qw + (unsigned long)(rw + c) * 256ul;
    f8 acc[2];
    acc[0] = (f8)(0.0f), acc[1] = (f8)(0.0f);
    const v8i zm = (v8i)(0x4B400000);
    for (u32 k = 0; k < 8u; k++) {
      const u32x4 wv = *(const G u32x4 *)(wrow + k * 32u + 16u * h);
      const v2i a0 = {(int)wv.x, (int)wv.y}, a1 = {(int)wv.z, (int)wv.w};
      const f8 sw = *(const LDSP f8 *)&hc_upmix_lds.s.ws[k][w * 16u + 8u * h];
#pragma unroll
      for (u32 j = 0; j < 2u; j++) {
        const LDSP u8 *pb = hc_upmix_lds.s.x[16u * j + c] + k * 32u + 16u * h;
        const u32x4 bv = *(const LDSP u32x4 *)pb;
        const v2i b0 = {(int)bv.x, (int)bv.y}, b1 = {(int)bv.z, (int)bv.w};
        const float dx = hc_upmix_lds.s.sx[16u * j + c][k];
        v8i cc = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        cc = IE_WMMA_IU8(1, a1, 1, b1, cc, 0);
        acc[j] += (sw * dx) * (__builtin_bit_cast(f8, cc) - 12582912.0f);
      }
    }
    lbarrier();
#pragma unroll
    for (u32 j = 0; j < 2u; j++) {
      const u32 pj = 16u * j + c;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) hc_upmix_lds.gate[pj][w * 16u + 8u * h + v] = acc[j][v];
    }
    lbarrier();

    const u32 d = d0 + l;
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
      const u32 pj = w + 8u * i;
      if (pj >= np) break;
      const u32 tt = p0 + pj;
      const G u16 *rp = (const G u16 *)((const G u8 *)rn + (unsigned long)tt * rns_h) + d0 + l;
      const G float *rip = (const G float *)((const G u8 *)rs_inv + (unsigned long)tt * rsis);
      float accm = 0.0f;
#pragma unroll
      for (u32 s = 0; s < 4u; s++) {
        const float rv = __builtin_bit_cast(float, ((u32)rp[(unsigned long)s * n]) << 16);
        accm += (rv * rip[s] * nwv[s]) * sigmoidf(hc_upmix_lds.gate[pj][s * 32u + l]);
      }
      const float yv = accm * escale;
      if (out) {
        G float *odst = (G float *)((G u8 *)out + (unsigned long)tt * bs) + d;
        if (nt_out) __builtin_nontemporal_store(yv, odst);
        else *odst = yv;
      }
      if (qo) quant_wave(yv, d >> 5u, qo + (unsigned long)tt * qstr, n >> 5u);
    }
    lbarrier();
  }
}

KERNEL ie_hc_upmix_rn_bf16(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                           const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                           u32 n, float escale, u32 T) {
  hc_upmix_rn_bf16_t_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 0);
}
KERNEL ie_hc_upmix_rn_bf16_nt(const G u32 *qw, const G f16 *qs, const G u8 *xq, u32 xs, const G u16 *rn, u32 rns_h,
                              const G float *nw, const G float *rs_inv, u32 rsis, G float *out, u32 bs, G u8 *qo, u32 qstr,
                              u32 n, float escale, u32 T) {
  hc_upmix_rn_bf16_t_body(qw, qs, xq, xs, rn, rns_h, nw, rs_inv, rsis, out, bs, qo, qstr, n, escale, T, 1);
}
#endif /* __GFX12__ && !IE_MEGA */
