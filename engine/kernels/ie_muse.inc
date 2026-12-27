/* Muse Glimmer 1.5 on gfx1201. A workgroup expands one 256-element
 * superblock from the original GGUF token table. Keeping Q2_K saves
 * 942 MiB compared to a Q8_0 lookup copy of the 202048 x 6656 table. */
KERNEL ie_muse_embed_q2k(G float *out, const G u8 *table, u32 cols, u32 tok,
                         const G u32 *tokens, u32 os) {
  const u32 t = tokid(), row = tokens ? tokens[t] : tok, lane_id = tid();
  const u32 i = wgid() * 256u + lane_id;
  if (i >= cols) return;
  const G u8 *b = table + ((unsigned long)row * (cols >> 8u) + wgid()) * 84u;
  const u32 scale = b[lane_id >> 4u];
  const float d = (float)((const G f16 *)b)[40] * (float)(scale & 15u);
  const float m = (float)((const G f16 *)b)[41] * (float)(scale >> 4u);
  const u32 packed = b[16u + (lane_id >> 7u) * 32u + (lane_id & 31u)];
  const u32 q = (packed >> ((lane_id >> 4u) & 6u)) & 3u;
  ((G float *)((G u8 *)out + (unsigned long)t * os))[i] = d * (float)q - m;
}

/* Exact lookup from the original GGUF Q4_K blocks (144 bytes / 256 weights).
 * Grid (cols / 256, T): one workgroup expands one super-block per token. */
KERNEL ie_muse_embed_q4k(G float *out, const G u8 *table, u32 cols, u32 tok,
                         const G u32 *tokens, u32 os) {
  const u32 t = tokid(), row = tokens ? tokens[t] : tok, lane_id = tid();
  const u32 i = wgid() * 256u + lane_id;
  if (i >= cols) return;
  const u32 sb = wgid(), nsb = cols >> 8u;
  const G u8 *blk = table + ((unsigned long)row * nsb + sb) * 144u;
  const float d = (float)((const G f16 *)blk)[0];
  const float dmin = (float)((const G f16 *)blk)[1];
  const G u8 *sc = blk + 4u;
  const u32 s = lane_id >> 5u, l = lane_id & 31u, g = s >> 1u, odd = s & 1u;
  u32 scv, mnv;
  if (s < 4u) {
    scv = sc[s] & 63u;
    mnv = sc[s + 4u] & 63u;
  } else {
    scv = (sc[s + 4u] & 15u) | ((sc[s - 4u] >> 6u) << 4u);
    mnv = (sc[s + 4u] >> 4u) | ((sc[s] >> 6u) << 4u);
  }
  const u32 qv = (blk[16u + 32u * g + l] >> (odd * 4u)) & 15u;
  ((G float *)((G u8 *)out + (unsigned long)t * os))[i] =
      (d * (float)scv) * (float)qv - dmin * (float)mnv;
}

#if defined(__GFX12__) && (defined(IE_KV_Q8) || defined(IE_KV_Q4))
/* Each wave processes all 16 query heads of one token for a single KV
 * head. A 16 by 16 WMMA tile holds K Q^T (keys x heads). V^T P then
 * accumulates output channels x heads in the same column layout. This
 * keeps the softmax reduction inside a pair of lanes, without a transpose
 * of the probabilities or shuffles of the output rescale factor. */
static LDS f16 muse_k[2][16][136] __attribute__((aligned(16)));
/* Store V transposed by column within each eight-wide load. Each
 * subarray holds 16 columns at a 24-half pitch plus eight pad halves.
 * This spreads both the stores and WMMA vector loads across LDS banks. */
static LDS f16 muse_v[2][8][392] __attribute__((aligned(16)));

#ifdef IE_KV_Q4
typedef struct { u32 k, v, kdm, vdm; } muse_slot;
static inline muse_slot muse_load(const G u8 *kc, const G u8 *vc, u32 kb, u32 kh, u32 row,
                                  u32 col, u32 kend, u32 mask) {
  const u32 p = kb + row < kend ? kb + row : kend - 1u;
  const u32 off = ((p & mask) * 2u + kh) * 80u;
  const u32 b = col >> 1u, dm = 64u + 4u * (col >> 5u);
  return (muse_slot){ *(const G u32 *)(kc + off + b), *(const G u32 *)(vc + off + b),
                      *(const G u32 *)(kc + off + dm), *(const G u32 *)(vc + off + dm) };
}
static inline __attribute__((always_inline)) h8 muse_deq8_q4(u32 w, u32 dm) {
  const f16 dh = __builtin_bit_cast(f16, (u16)dm);
  const f16 mh = __builtin_bit_cast(f16, (u16)(dm >> 16));
  const float d = (float)dh, m = (float)mh;
  h8 r;
#pragma unroll
  for (u32 i = 0; i < 8u; ++i) {
    const u32 q = (w >> (4u * i)) & 15u;
    r[i] = (f16)__builtin_fmaf((float)q, d, m);
  }
  return r;
}
#define MUSE_DEQ_K(s) muse_deq8_q4((s).k, (s).kdm)
#define MUSE_DEQ_V(s) muse_deq8_q4((s).v, (s).vdm)
#else
typedef struct { pl_u2 k, v; u16 ks, vs; } muse_slot;
static inline muse_slot muse_load(const G u8 *kc, const G u8 *vc, u32 kb, u32 kh, u32 row,
                                  u32 col, u32 kend, u32 mask) {
  const u32 p = kb + row < kend ? kb + row : kend - 1u;
  const u32 off = ((p & mask) * 2u + kh) * 136u;
  return (muse_slot){ *(const G pl_u2 *)(kc + off + col), *(const G pl_u2 *)(vc + off + col),
                     ((const G u16 *)(kc + off + 128u))[col >> 5u], ((const G u16 *)(vc + off + 128u))[col >> 5u] };
}
#define MUSE_DEQ_K(s) pl_deq8((s).k.x, (s).k.y, (s).ks)
#define MUSE_DEQ_V(s) pl_deq8((s).v.x, (s).v.y, (s).vs)
#endif
/* Grid: 2 * ceil(T/8). mask = ring length - 1, or UINT32_MAX for
 * linear storage. All rows share a tile staged into alternating LDS banks. */
#define MUSE_PART 132u
static inline __attribute__((always_inline)) float muse_sig(float x) {
  return 1.0f / (1.0f + __builtin_expf(-x));
}
static inline __attribute__((always_inline)) void muse_store_token(
    v8f o[8], float sum, u32 t, u32 T, u32 h, u32 hl,
    const G float *gate, G u8 *oq, u32 oqs, u32 gst, u32 gstride, u32 nbq,
    G float *out, u32 os) {
  if (t >= T) return;
  const float inv = 1.0f / sum;
  G float *dst = out ? (G float *)((G u8 *)out + (unsigned long)t * os) + h * 128u : (G float *)0;
  const G float *gx = gate ? (const G float *)((const G u8 *)gate + (unsigned long)t * gst) + (unsigned long)h * gstride : gate;
  G u8 *qt = oq ? oq + (unsigned long)t * oqs : oq;
#pragma unroll
  for (u32 j = 0; j < 8u; ++j) {
    for (u32 i = 0; i < 8u; ++i) {
      float yv = o[j][i] * inv;
      const u32 ch = 16u * j + hl * 8u + i;
      if (gx) yv = yv * muse_sig(gx[ch]);
      o[j][i] = yv;
      if (dst) dst[ch] = yv;
    }
  }
  if (qt) {
    const u32 nb = nbq;
    G float *qa = (G float *)(qt + 32u * nb);
    G u32 *qs = (G u32 *)(qt + 36u * nb);
#pragma unroll
    for (u32 kb = 0; kb < 4u; ++kb) {
      const u32 j0 = 2u * kb, j1 = j0 + 1u, blk = h * 4u + kb;
      float am = 0.0f;
#pragma unroll
      for (u32 i = 0; i < 8u; ++i)
        am = __builtin_fmaxf(am, __builtin_fmaxf(__builtin_fabsf(o[j0][i]),
                                                 __builtin_fabsf(o[j1][i])));
      am = __builtin_fmaxf(am, I2F(xrow_i(F2I(am))));
      const float d = am / 127.0f;
      u32 ssum = 0u;
#pragma unroll
      for (u32 seg = 0; seg < 2u; ++seg) {
        const u32 j = seg ? j1 : j0;
        u32 w0 = 0u, w1 = 0u;
#pragma unroll
        for (u32 i = 0; i < 8u; ++i) {
          const float v = o[j][i];
          const int qi = d != 0.0f ? (int)__builtin_roundf(v / d) : 0;
          ssum += (u32)qi;
          const u32 byte = (u32)(u8)(i8)qi;
          if (i < 4u) w0 |= byte << (8u * i);
          else w1 |= byte << (8u * (i - 4u));
        }
        G u8 *qp = qt + blk * 32u + 16u * seg + hl * 8u;
        *(G u32 *)qp = w0;
        *(G u32 *)(qp + 4u) = w1;
      }
      ssum += (u32)xrow_i((int)ssum);
      if (hl == 0u) qa[blk] = d;
      if (hl == 1u) qs[blk] = ssum;
    }
  }
}
static inline __attribute__((always_inline)) void muse_attn(const G float *q, const G u8 *kc, const G u8 *vc, G float *out,
                       u32 pos, u32 qs, u32 os, u32 T, u32 win, u32 mask, u32 ns, int split,
                       const G float *gate, G u8 *oq, u32 oqs, u32 gst, u32 gstride, u32 nbq) {
  const u32 kh = wgid() & 1u, t0 = ((wgid() >> 1u) / ns) * 8u, t = t0 + (tid() >> 5u);
  const u32 rl = lane() & 15u, hl = lane() >> 4u, h = kh * 16u + rl;
  const u32 tq = t < T ? t : T - 1u, tp = pos + tq;
  const u32 kbeg = win && pos + t0 + 1u > win ? pos + t0 + 1u - win : 0u;
  const u32 kend = pos + (t0 + 8u < T ? t0 + 8u : T);
  const u32 col = 8u * (tid() & 15u), row = tid() >> 4;
  const G float *qr = (const G float *)((const G u8 *)q + (unsigned long)tq * qs) + h * 128u;
  h8 qa[8];
  v8f o[8];
#pragma unroll
  for (u32 j = 0; j < 8u; ++j) {
    o[j] = (v8f)0.0f;
    for (u32 v = 0; v < 8u; ++v) qa[j][v] = (f16)qr[j * 16u + 8u * hl + v];
  }
  float mx = -__builtin_inff(), sum = 0.0f;
  const u32 span = (kend - kbeg + 15u) / 16u, sid = (wgid() >> 1u) % ns;
  const u32 begin = kbeg + (span * sid / ns) * 16u;
  const u32 end = kbeg + (span * (sid + 1u) / ns) * 16u;
  /* Issue the next packed load before dequantizing this tile. */
  muse_slot next_kv = muse_load(kc, vc, begin, kh, row, col, kend, mask);
  u32 bank = 0;
  for (u32 kb = begin; kb < end; kb += 16u, bank ^= 1u) {
    const muse_slot now = next_kv;
    /* A short split often spans just one tile. Avoid fetching the next
     * split's first K/V rows when no iteration will consume them. */
    if (!split || kb + 16u < end)
      next_kv = muse_load(kc, vc, kb + 16u, kh, row, col, kend, mask);
    const h8 k = MUSE_DEQ_K(now);
    const h8 v = MUSE_DEQ_V(now);
    *(LDSP h8 *)&muse_k[bank][row][col] = k;
#pragma unroll
    for (u32 j = 0; j < 8u; ++j) muse_v[bank][j][(col >> 3u) * 24u + row] = v[j];
    lbarrier();

    if (split && (t >= T || kb > tp)) continue;
    const h8 k0 = *(const LDSP h8 *)&muse_k[bank][rl][8u * hl];
    const h8 k1 = *(const LDSP h8 *)&muse_k[bank][rl][16u + 8u * hl];
    const h8 k2 = *(const LDSP h8 *)&muse_k[bank][rl][32u + 8u * hl];
    const h8 k3 = *(const LDSP h8 *)&muse_k[bank][rl][48u + 8u * hl];
    const h8 k4 = *(const LDSP h8 *)&muse_k[bank][rl][64u + 8u * hl];
    const h8 k5 = *(const LDSP h8 *)&muse_k[bank][rl][80u + 8u * hl];
    const h8 k6 = *(const LDSP h8 *)&muse_k[bank][rl][96u + 8u * hl];
    const h8 k7 = *(const LDSP h8 *)&muse_k[bank][rl][112u + 8u * hl];
    v8f s = IE_WMMA_F16(k0, qa[0], (v8f)0.0f);
    s = IE_WMMA_F16(k1, qa[1], s);
    s = IE_WMMA_F16(k2, qa[2], s);
    s = IE_WMMA_F16(k3, qa[3], s);
    s = IE_WMMA_F16(k4, qa[4], s);
    s = IE_WMMA_F16(k5, qa[5], s);
    s = IE_WMMA_F16(k6, qa[6], s);
    s = IE_WMMA_F16(k7, qa[7], s);
    s *= 0.12751743082459868f; /* log2(e) / sqrt(128) */
    if (kb + 15u > tp || (win && kb + win <= tp)) {
#pragma unroll
      for (u32 j = 0; j < 8u; ++j) {
        const u32 i = kb + hl * 8u + j;
        if (i > tp || (win && i + win <= tp)) s[j] = -__builtin_inff();
      }
    }
    /* Three independent max3 operations feed a fourth, avoiding a
     * serial dependency through the eight logits and running maximum. */
    const float m0 = __builtin_fmaxf(__builtin_fmaxf(s[0], s[1]), s[2]);
    const float m1 = __builtin_fmaxf(__builtin_fmaxf(s[3], s[4]), s[5]);
    const float m2 = __builtin_fmaxf(__builtin_fmaxf(s[6], s[7]), mx);
    float next = __builtin_fmaxf(__builtin_fmaxf(m0, m1), m2);
    next = __builtin_fmaxf(next, I2F(xrow_i(F2I(next))));
    if (__builtin_amdgcn_ballot_w32(next != mx)) {
      const float r = __builtin_exp2f(mx - next);
      sum *= r;
#pragma unroll
      for (u32 j = 0; j < 8u; ++j) o[j] *= r;
      mx = next;
    }
    h8 prob;
    float part = 0.0f;
#pragma unroll
    for (u32 j = 0; j < 8u; ++j) {
      const float a = __builtin_exp2f(s[j] - mx);
      prob[j] = (f16)a;
      part += a;
    }
    sum += part;
    const h8 v0 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(0u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v1 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(2u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v2 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(4u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v3 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(6u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v4 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(8u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v5 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(10u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v6 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(12u + (rl >> 3u)) * 24u + 8u * hl];
    const h8 v7 = *(const LDSP h8 *)&muse_v[bank][rl & 7u][(14u + (rl >> 3u)) * 24u + 8u * hl];
    o[0] = IE_WMMA_F16(v0, prob, o[0]);
    o[1] = IE_WMMA_F16(v1, prob, o[1]);
    o[2] = IE_WMMA_F16(v2, prob, o[2]);
    o[3] = IE_WMMA_F16(v3, prob, o[3]);
    o[4] = IE_WMMA_F16(v4, prob, o[4]);
    o[5] = IE_WMMA_F16(v5, prob, o[5]);
    o[6] = IE_WMMA_F16(v6, prob, o[6]);
    o[7] = IE_WMMA_F16(v7, prob, o[7]);
  }
  if (t < T) {
    sum += I2F(xrow_i(F2I(sum)));
    if (split) {
      const float inv = 1.0f;
      G float *dst = out + ((t * 32u + h) * ns + sid) * MUSE_PART;
      if (!hl) dst[128] = mx, dst[129] = sum;
#pragma unroll
      for (u32 j = 0; j < 8u; ++j) {
        const v8f y = o[j] * inv;
        for (u32 i = 0; i < 8u; ++i) dst[16u * j + hl * 8u + i] = y[i];
      }
    } else {
      muse_store_token(o, sum, t, T, h, hl, gate, oq, oqs, gst, gstride, nbq, out, os);
    }
  }
}

/* A partial row is 128 weighted values followed by log2 maximum and
 * probability sum. Two padding floats keep the vector loads aligned. */
KERNEL ie_muse_attn_q8(const G float *q, const G u8 *kc, const G u8 *vc, G float *out,
                       u32 pos, u32 qs, u32 os, u32 T, u32 win, u32 mask,
                       const G float *gate, G u8 *oq, u32 oqs, u32 gst, u32 gstride, u32 nbq) {
  muse_attn(q, kc, vc, out, pos, qs, os, T, win, mask, 1u, 0, gate, oq, oqs, gst, gstride, nbq);
}

KERNEL ie_muse_attn_split(const G float *q, const G u8 *kc, const G u8 *vc, G float *part,
                          u32 pos, u32 qs, u32 T, u32 win, u32 mask, u32 ns) {
  muse_attn(q, kc, vc, part, pos, qs, 0u, T, win, mask, ns, 1, 0, 0, 0, 0, 0, 0);
}

static LDS f32x4 muse_partial[8][32];
static LDS float muse_norm[128];
static LDS float muse_den[8];

/* One workgroup per token and head. One lane per four output channels,
 * eight strided reductions over the splits. Optional fused attention gate
 * and Q8 copy for the following wo GEMV. */
KERNEL ie_muse_attn_merge(const G float *part, G float *out, u32 os, u32 ns,
                          const G float *gate, G u8 *oq, u32 oqs, u32 gst, u32 gstride, u32 nbq) {
  const u32 l = lane(), w = tid() >> 5, h = wgid() & 31u, t = wgid() >> 5;
  const G float *p = part + wgid() * ns * MUSE_PART;
  float m = -__builtin_inff(), a[4], b[4];
  if (!w) {
#pragma unroll
    for (u32 i = 0; i < 4; ++i) {
      const u32 s = 32u * i + l;
      a[i] = s < ns ? p[s * MUSE_PART + 128u] : -__builtin_inff();
      b[i] = s < ns ? p[s * MUSE_PART + 129u] : 0.0f;
      m = __builtin_fmaxf(m, a[i]);
    }
    m = wave_max_any(m);
    float den = 0.0f;
#pragma unroll
    for (u32 i = 0; i < 4; ++i) {
      const float f = __builtin_exp2f(a[i] - m);
      muse_norm[32u * i + l] = f;
      den += b[i] * f;
    }
    /* Only lane zero consumes the denominator. DPP keeps its original
     * 16,8,4,2,1 reduction order without issuing LDS permutes. */
    den = wave_tree_f(den);
    if (l == 0) muse_den[0] = 1.0f / den;
  }
  lbarrier();
  f32x4 sum = (f32x4)0.0f;
#pragma unroll 4
  for (u32 i = w; i < ns; i += 8u)
    sum += *(const G f32x4 *)(p + MUSE_PART * i + 4u * l) * muse_norm[i];
  muse_partial[w][l] = sum;
  lbarrier();
  if (!w) {
#pragma unroll
    for (u32 i = 1; i < 8u; ++i) sum += muse_partial[i][l];
    const float inv = muse_den[0];
    f32x4 y = sum * inv;
    const G float *gx = gate ? (const G float *)((const G u8 *)gate + (unsigned long)t * gst) + (unsigned long)h * gstride : gate;
    if (gx) {
      const G f32x4 *gv = (const G f32x4 *)gx;
      const f32x4 g4 = gv[l];
      y.x *= muse_sig(g4.x), y.y *= muse_sig(g4.y), y.z *= muse_sig(g4.z), y.w *= muse_sig(g4.w);
    }
    G u8 *qt = oq ? oq + (unsigned long)t * oqs : oq;
    if (qt) {
      const u32 nb = nbq, blk = h * 4u + (l >> 3u);
      G float *qa = (G float *)(qt + 32u * nb);
      G u32 *qs = (G u32 *)(qt + 36u * nb);
      const u32 ii = l & 7u;
      float am = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(y.x), __builtin_fabsf(y.y)),
                                 __builtin_fmaxf(__builtin_fabsf(y.z), __builtin_fabsf(y.w)));
      am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_ds_swizzle(F2I(am), 0x041F)));
      am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_ds_swizzle(F2I(am), 0x081F)));
      am = __builtin_fmaxf(am, I2F(__builtin_amdgcn_ds_swizzle(F2I(am), 0x101F)));
      const float d = am / 127.0f;
      const int q0 = d != 0.0f ? (int)__builtin_roundf(y.x / d) : 0;
      const int q1 = d != 0.0f ? (int)__builtin_roundf(y.y / d) : 0;
      const int q2 = d != 0.0f ? (int)__builtin_roundf(y.z / d) : 0;
      const int q3 = d != 0.0f ? (int)__builtin_roundf(y.w / d) : 0;
      *(G u32 *)(qt + blk * 32u + 4u * ii) =
          (u32)(u8)(i8)q0 | ((u32)(u8)(i8)q1 << 8) | ((u32)(u8)(i8)q2 << 16) | ((u32)(u8)(i8)q3 << 24);
      u32 s = (u32)(q0 + q1 + q2 + q3);
      s += (u32)__builtin_amdgcn_ds_swizzle((int)s, 0x041F);
      s += (u32)__builtin_amdgcn_ds_swizzle((int)s, 0x081F);
      s += (u32)__builtin_amdgcn_ds_swizzle((int)s, 0x101F);
      if (ii == 0u) qa[blk] = d;
      if (ii == 1u) qs[blk] = s;
    }
    G f32x4 *dst = out ? (G f32x4 *)((G u8 *)out + (unsigned long)t * os) : (G f32x4 *)0;
    if (dst) dst[h * 32u + l] = y;
  }
}
#undef MUSE_PART
#endif

#if defined(__GFX12__)
/* Q4_0 DFlash2 projections. Read the 32-element block once for a whole
 * draft and share the eight activations across four output rows.
 * Activation sums in Q8 let dot4 work directly on unsigned nibbles. */
#define MUSE_ROWS 4u
KERNEL ie_muse_q4_draft(const G u32x4 *qw, const G f16 *qs, const G u8 *xq, G u8 *y,
                        u32 rows, u32 nb, u32 T, u32 xs, u32 ys) {
  const u32 r0 = (wgid() * 8u + (tid() >> 5u)) * MUSE_ROWS, l = lane();
  if (r0 >= rows) return;
  float acc[MUSE_ROWS][8] = {0};
  for (u32 b = l; b < nb; b += 32u) {
    u32x4 lo[MUSE_ROWS], hi[MUSE_ROWS];
    float sc[MUSE_ROWS];
#pragma unroll
    for (u32 r = 0; r < MUSE_ROWS; ++r) {
      const u32 off = (r0 + r) * nb + b;
      const u32x4 x = qw[off];
      lo[r] = x & 0x0f0f0f0fu;
      hi[r] = (x >> 4u) & 0x0f0f0f0fu;
      sc[r] = (float)qs[off];
    }
#pragma unroll
    for (u32 j = 0; j < 8u; ++j) {
      if (j >= T) continue;
      const G u8 *x = xq + (unsigned long)j * xs;
      const u32x4 a = ((const G u32x4 *)x)[2u * b], c = ((const G u32x4 *)x)[2u * b + 1u];
      const float d = ((const G float *)(x + 32u * nb))[b];
      const u32 correction = 0u - (((const G u32 *)(x + 36u * nb))[b] << 3u);
#pragma unroll
      for (u32 r = 0; r < MUSE_ROWS; ++r) {
        u32 dot = correction;
#pragma unroll
        for (u32 k = 0; k < 4u; ++k) dot = ie_dot4_us(dot, lo[r][k], a[k]);
#pragma unroll
        for (u32 k = 0; k < 4u; ++k) dot = ie_dot4_us(dot, hi[r][k], c[k]);
        acc[r][j] += sc[r] * d * (float)(int)dot;
      }
    }
  }
#pragma unroll
  for (u32 r = 0; r < MUSE_ROWS; ++r) {
#pragma unroll
    for (u32 j = 0; j < 8u; ++j) {
      if (j >= T) continue;
      const float sum = wave_tree_f(acc[r][j]);
      if (!l) ((G float *)(y + (unsigned long)j * ys))[r0 + r] = sum;
    }
  }
}
#undef MUSE_ROWS
#endif
