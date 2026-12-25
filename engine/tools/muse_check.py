"""RDNA4 Muse kernel checks. Run from the repository root with the ROCm Python environment."""
import argparse
import time

import numpy as np

from attn_long_bench import Args, Buf, H, Module, ck, launch, sync


def upload(a):
    buf = Buf(a.nbytes)
    buf.put(a)
    return buf


def embedding(mod, rng):
    cols = 6656
    tokens = np.array([3, 0, 2, 1, 0], dtype=np.uint32)
    raw = rng.integers(0, 256, size=(4, cols // 256, 84), dtype=np.uint8)
    raw[..., 80:].view(np.float16)[:] = rng.uniform(.001, .1, size=(*raw.shape[:2], 2))
    d, m = raw[..., 80:].view(np.float16).astype(np.float32).transpose(2, 0, 1)
    scale = raw[..., :16].astype(np.float32)
    vals = raw[..., 16:80].reshape(*d.shape, 2, 32)
    q = np.stack([(vals >> (2 * i)) & 3 for i in range(4)], axis=-2).reshape(*d.shape, 16, 16)
    ref = ((d[..., None] * (scale % 16))[..., None] * q -
           (m[..., None] * (scale // 16))[..., None]).reshape(4, cols)
    table, ids = upload(raw), upload(tokens)
    stride = cols + 64
    out = Buf(tokens.size * stride * 4)
    for batch in (False, True):
        count = tokens.size if batch else 1
        launch(mod, "ie_muse_embed_q2k", cols // 256, count,
               Args(out, table, cols, tokens[0], ids if batch else None, stride * 4))
        sync()
        y = out.get(np.float32, (count, stride))
        np.testing.assert_allclose(y[:, :cols], ref[tokens[:count]], atol=1e-6, rtol=1e-6)
        assert np.isnan(y[:, cols:]).all()
    print("Muse Q2_K embedding: scalar and batched OK")


def kv_cache(n, rng):
    a = rng.integers(-127, 128, size=(n, 2, 136), dtype=np.int8)
    a[..., 128:].view(np.float16)[:] = rng.uniform(.002, .021, size=(n, 2, 4))
    return a


def dequant(a):
    scales = a[..., 128:].view(np.float16).astype(np.float32)
    values = a[..., :128].reshape(*a.shape[:-1], 4, 32) * scales[..., None]
    return values.reshape(-1, 128)


def q4_draft(mod, rng):
    for cols, count in ((6656, 8), (19968, 4), (33280, 3)):
        rows, blocks = 68, cols // 32
        w = rng.integers(0, 256, size=(rows, blocks, 16), dtype=np.uint8)
        d = rng.uniform(-.001, .001, (rows, blocks)).astype(np.float16)
        a = rng.integers(-127, 128, size=(count, blocks, 32), dtype=np.int8)
        s = rng.uniform(.002, .01, size=(count, blocks)).astype(np.float32)
        x = np.concatenate([a.reshape(count, -1), s.view('i1'), a.sum(axis=-1, dtype='i4').view('i1')], axis=1)
        wbuf, dbuf, xbuf = upload(w), upload(d), upload(x)
        out = Buf(count * rows * 4)
        launch(mod, 'ie_muse_q4_draft', (rows + 31) // 32, 1,
               Args(wbuf, dbuf, xbuf, out, rows, blocks, count, blocks * 40, rows * 4))
        sync()
        w32 = (np.concatenate([w & 15, w >> 4], axis=2).astype(np.float32) - 8) * d[..., None]
        x32 = a * s[..., None]
        ref = x32.reshape(count, -1) @ w32.reshape(rows, -1).T
        np.testing.assert_allclose(out.get('f4', (count, rows)), ref, rtol=1e-4, atol=1e-5)
    print("Muse DFlash2 Q4_0 projections: OK")


def rope_ring(mod, rng):
    # Position is absolute, cos/sin rows are chunk-local, storage is a ring.
    pos, count, length, eps = 262141, 8, 4096, 1e-5
    data = rng.normal(size=(count, 36, 128)).astype('f4')
    table = rng.uniform(-3, 3, (count, 64)).astype('f4')
    cs, sn = np.cos(table), np.sin(table)
    scale = rng.uniform(.2, 2, (2, 128)).astype('f4')
    x, cos, sin, qw, kw = map(upload, (data, cs, sn, *scale))
    for rotate in (False, True):
        qb = Buf(count * 32 * 128 * 4)
        kb, vb = Buf(length * 272), Buf(length * 272)
        args = Args(x, qb, kb, vb, qw, kw, cos, sin, 32, 2, 128, 128 if rotate else 0,
                    np.float32(eps).view(np.uint32), 128, 36*128*4, 32*128*4, pos, length, 64, 1)
        launch(mod, "ie_qkn_rope_kv2", 36, count, args)
        sync()
        norm = data[:, :34] / np.sqrt(np.mean(data[:, :34]**2, axis=-1, keepdims=True) + eps)
        norm[:, :32] *= scale[0]
        norm[:, 32:] *= scale[1]
        if rotate:
            even, odd = norm[..., ::2].copy(), norm[..., 1::2].copy()
            norm[..., ::2] = even * cs[:, None] - odd * sn[:, None]
            norm[..., 1::2] = even * sn[:, None] + odd * cs[:, None]
        np.testing.assert_allclose(qb.get('f4', (count, 32, 128)), norm[:, :32], atol=4e-6, rtol=2e-6)
        slots = np.arange(pos, pos + count) % length
        for buf, expected in ((kb, norm[:, 32:]), (vb, data[:, 34:])):
            packed = buf.get('i1', (length, 2, 136))
            assert np.all(np.delete(packed, slots, axis=0) == -1)
            values = dequant(packed[slots]).reshape(expected.shape)
            assert np.linalg.norm(values - expected) / np.linalg.norm(expected) < .009
    print("Muse interleaved RoPE, global NoPE and Q8 K/V across ring wrap: OK")


def attention(mod, rng, pos, count, win, bench=False):
    # Give input and output different, padded strides. All padding stays untouched.
    qs, os = 32 * 128 + 8, 32 * 128 + 16
    length = 4096 if win else pos + count
    mask = length - 1 if win else 0xffffffff
    k, v = kv_cache(length, rng), kv_cache(length, rng)
    q = rng.standard_normal((count, qs), dtype=np.float32)
    qbuf, kbuf, vbuf = upload(q), upload(k), upload(v)
    out = Buf(count * os * 4)
    args = Args(qbuf, kbuf, vbuf, out, pos, qs * 4, os * 4, count, win, mask)
    kernel = (mod, "ie_muse_attn_q8", 2 * ((count + 7) // 8), 1, args)
    launch(*kernel)
    sync()
    y = out.get(np.float32, (count, os))
    assert np.isnan(y[:, 4096:]).all()
    assert np.isfinite(y[:, :4096]).all()
    if count <= 35:
        splits = min(80, ((win or pos + 1) + 15) // 16)
        part = Buf(132 * 4 * count * 32 * splits)
        split_out = Buf(count * os * 4)
        sa = Args(qbuf, kbuf, vbuf, part, pos, qs * 4, count, win, mask, splits)
        launch(mod, "ie_muse_attn_split", 2 * ((count + 7) // 8) * splits, 1, sa)
        launch(mod, "ie_muse_attn_merge", count * 32, 1, Args(part, split_out, os * 4, splits))
        sync()
        z = split_out.get(np.float32, (count, os))
        assert np.isnan(z[:, 4096:]).all()
        a, b = (arr[:, :4096].reshape(-1, 128) for arr in (y, z))
        assert np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)) < .003
    error = 0.0
    for i in sorted({0, count // 2, count - 1}):
        lo = max(pos + i + 1 - win, 0) if win else 0
        index = np.arange(lo, pos + i + 1) & mask
        for head in ([0, 5, 15, 16, 30, 31] if len(index) < 50000 else [0, 31]):
            sl = slice(128 * head, 128 * (head + 1))
            s = dequant(k[index, head // 16]) @ q[i, sl] / np.sqrt(128.0)
            p = np.exp(s - s.max())
            ref = (p / p.sum()) @ dequant(v[index, head // 16])
            diff = np.linalg.norm(y[i, sl] - ref) / np.linalg.norm(ref)
            error = max(diff, error)
            assert diff < .004, (pos, count, win, i, head, diff)
    print(f"Q8 attention pos={pos:6} T={count:4} window={win:4} max relative L2={error:.3g}", flush=True)
    if bench:
        std = Args(qbuf, kbuf, vbuf, out, pos, 128, 32, 2, qs * 4, os * 4, count, win, length, None)
        original = (mod, "ie_attn_fa_sw", 4 * ((count + 15) // 16), 1, std)
        times = []
        for case in (original, kernel):
            launch(*case)
            sync()
            runs = 8 if pos < 50000 else 3
            start = time.perf_counter()
            for _ in range(runs):
                launch(*case)
            sync()
            times.append((time.perf_counter() - start) * 1000 / runs)
        print(f"  generic {times[0]:.3f} ms, Muse {times[1]:.3f} ms ({times[0]/times[1]:.2f}x)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", default="engine/build/ie_kernels_q8.hsaco")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    ck(H.hipInit(0), "hipInit")
    mod = Module(args.module)
    rng = np.random.default_rng(42)
    embedding(mod, rng)
    q4_draft(mod, rng)
    rope_ring(mod, rng)
    for pos, count, win in ((0, 1, 0), (0, 35, 2048), (2046, 16, 2048),
                            (4089, 19, 2048), (262147, 33, 2048), (262144, 13, 0)):
        attention(mod, rng, pos, count, win)
    if args.bench:
        for pos, count, win in ((8100, 1024, 2048), (22389, 1024, 0),
                                (65536, 1024, 0), (262144, 256, 0)):
            attention(mod, rng, pos, count, win, True)


if __name__ == "__main__":
    main()
