"""Compare RDNA4 Q8 sparse attention, index scoring and selection with NumPy."""

import argparse
from pathlib import Path

import numpy as np

from attn_long_bench import Args, Buf, H, Module, ck, launch, sync


def upload(a):
    b = Buf(a.nbytes)
    b.put(a)
    return b


def check_embedding(mod):
    rng = np.random.default_rng(17)
    cols, stride = 2048, 2056
    weight = rng.standard_normal((47, cols), dtype=np.float32)
    bf16 = (weight.view(np.uint32) >> 16).astype(np.uint16)
    wdev = upload(bf16)
    for t in (1, 7, 4096):
        ids = rng.integers(0, len(weight), t, dtype=np.uint32)
        tokens = upload(ids) if t > 1 else None
        scale = np.float32(0.625)
        out = Buf(t * stride * 4, 0)
        launch(mod, "ie_embed_bf16_qwen4", (cols + 255) // 256, t,
               Args(out, wdev, cols, ids[0], scale.view(np.uint32), tokens, stride * 4))
        sync()
        expected = (bf16[ids].astype(np.uint32) << 16).view(np.float32) * scale
        actual = out.get(np.float32, (t, stride))
        np.testing.assert_array_equal(actual[:, :cols], expected)
        assert not actual[:, cols:].any()
    print("BF16 embedding lookup OK, T=1/7/4096", flush=True)


def check_projection(mod, rng, pos, t, k_only=False):
    # Exercise a wrap and a partial 16-token tile with a nontrivial stride.
    dim = 2048
    x = rng.standard_normal((t, dim + 4), dtype=np.float32)
    w = rng.standard_normal((640, dim), dtype=np.float32) / np.float32(np.sqrt(dim))
    bits = (w.view(np.uint32) >> 16).astype(np.uint16)
    xdev, wdev = upload(x), upload(bits)
    qdev, kdev = Buf(t * 512 * 4), Buf(8192 * 128 * 2)
    launch(mod, "ie_qsa_qk_proj_bf16", 8 if k_only else 40, (t + 15) // 16,
           Args(xdev, wdev, None if k_only else qdev, kdev, dim, t, pos, x.strides[0]))
    sync()
    ref = x[:, :dim] @ (bits.astype(np.uint32) << 16).view(np.float32).T
    ring = (pos + np.arange(t)) % 8192
    k = (kdev.get(np.uint16, (8192, 128))[ring].astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(k, ref[:, 512:], atol=4e-6, rtol=0.004)
    if k_only:
        return
    q = qdev.get(np.float32, (t, 4, 128))
    np.testing.assert_allclose(q.reshape(t, 512), ref[:, :512], atol=4e-6, rtol=1e-5)
    eps = np.float32(1e-6)
    eps_arg = eps.view(np.uint32)
    inv = 1000000.0 ** (-np.arange(32) / 32.0)
    norm = rng.uniform(0.4, 1.6, 128).astype(np.float32)
    nd, freq = upload(norm), upload(inv)
    b0, nb = pos // 4, t // 4
    assert pos % 4 == 0
    for query in (True, False):
        if query:
            rows = q.reshape(-1, 128)
            start, positions = 0, np.repeat(np.arange(pos, pos + t), 4)
        else:
            rows = k[:nb * 4].reshape(nb, 4, 128).mean(axis=1)
            start, positions = b0, pos + 4 * np.arange(nb)
        end = start + len(rows)
        raw, scales = Buf(end * 128), Buf(end * 4)
        if query:
            launch(mod, "ie_qsa_q_norm_rope_i8", (t * 4 + 7) // 8, 1,
                   Args(qdev, nd, freq, raw, scales, t, pos, eps_arg, None))
        else:
            launch(mod, "ie_qsa_kpool_norm_rope_i8", (nb + 7) // 8, 1,
                   Args(kdev, nd, freq, raw, scales, b0, nb, eps_arg))
        sync()
        y = rows * norm / np.sqrt((rows * rows).mean(axis=1, keepdims=True) + eps)
        angles = positions[:, None] * inv
        c, s = np.cos(angles), np.sin(angles)
        a, b = y[:, :32].copy(), y[:, 32:64].copy()
        y[:, :32], y[:, 32:64] = a * c - b * s, a * s + b * c
        scale = np.max(np.abs(y), axis=1) / 127
        expect = np.rint(y / scale[:, None])
        np.testing.assert_allclose(raw.get(np.int8, (end, 128))[start:], expect, rtol=0, atol=1)
        np.testing.assert_allclose(scales.get(np.float32, end)[start:], scale / (np.sqrt(128) if query else 1),
                                   rtol=1e-5, atol=1e-7)
    print(f"Q/K projection, pool + rotary OK, T={t}, pos={pos}", flush=True)


def check_index(mod, rng, t, pos, nw, splits=8):
    pools = (pos + t) // 4
    stride = (pools + 127) & ~127
    top = 512
    q = rng.integers(-127, 128, (t, 4, 128), dtype=np.int8)
    k = rng.integers(-127, 128, (pools, 128), dtype=np.int8)
    qs = rng.random((t, 4), dtype=np.float32) / 256
    ks = rng.random(pools, dtype=np.float32) / 64
    inputs = list(map(upload, (q, qs, k, ks)))
    scores = Buf(t * stride * 2)
    hist, meta, count = (Buf(n * t * 4, 0) for n in (2048, 4, 1))
    sel, cand, ids = (Buf(n * t * 4) for n in (top, 2048, 4096))
    if t == 1:
        launch(mod, "ie_qsa_score_t1_i8", nw, 1,
               Args(*inputs, scores, hist, meta, count, pools, top, nw))
    else:
        tiles = (t + 31) // 32
        launch(mod, "ie_qsa_score_mt_i8", splits * tiles, 1,
               Args(*inputs, scores, t, pos, stride, pools, splits, 0))
        launch(mod, "ie_qsa_topk_p1_cut1_u16", t * nw, 1,
               Args(scores, hist, meta, count, t, pos, stride, top, nw, 0))
    launch(mod, "ie_qsa_topk_gfin_u16", t * nw, 1,
           Args(scores, hist, meta, sel, cand, ids, count, t, pos, stride, top, nw, 0))
    sync()
    idx = sel.get(np.uint32, (t, top))
    got = scores.get(np.uint16, (t, stride))
    for i in range(t):
        n = (pos + i + 1) // 4
        dots = q[i].astype(np.float32) @ k[:n].astype(np.float32).T
        ref = np.maximum(dots, 0).T @ qs[i] * ks[:n]
        raw = ref.view(np.uint32)
        bf16 = (raw + 0x7fff + ((raw >> 16) & 1)) >> 16
        # Different FMA orders may round the last BF16 bit differently.
        np.testing.assert_allclose(got[i, :n], bf16, rtol=0, atol=1)
        selected = idx[i, :min(top, n)]
        assert len(np.unique(selected)) == len(selected) and np.all(selected < n)
        np.testing.assert_array_equal(np.sort(got[i, selected]), np.sort(got[i, :n])[-top:])
    assert not count.get(np.uint32, t).any()
    print(f"score + top-{top} OK, T={t}, pos={pos}, groups={nw}", flush=True)


def check_gather(mod, rng, t, pos, splits):
    top, heads, kv_heads = 512, 16, 2
    q = rng.standard_normal((t, heads, 256), dtype=np.float32)
    gate = rng.standard_normal(q.shape, dtype=np.float32)
    sel = np.stack([rng.choice((pos + i + 1) // 4, top, replace=False) for i in range(t)]).astype(np.uint32)
    if (pos + 1) // 4 > 65536:
        for row in sel:
            if 65536 not in row:
                row[0] = 65536
    cache = []
    for _ in range(2):
        raw = rng.integers(-127, 128, (pos + t, kv_heads, 272), dtype=np.int8)
        raw[:, :, 256:].view(np.float16)[:] = rng.uniform(0.002, 0.025, (pos + t, kv_heads, 8))
        cache.append(raw)
    inputs = list(map(upload, (q, *cache, sel)))
    out = Buf(q.nbytes)
    counts = Buf(t * kv_heads * 4, 0)
    part = Buf(t * heads * splits * 260 * 4)
    gate_buf = upload(gate)
    launch(mod, "ie_attn_dsa_tok_v2", t * kv_heads * splits, 1,
           Args(*inputs, part, out, pos, heads, kv_heads, t, top, splits, counts, None, gate_buf, 256,
                q.strides[0], q.strides[0], 0, gate.strides[0], None, None, None, None))
    sync()
    y = out.get(np.float32, q.shape)
    # Two independent query tiles share a bitset. Some blocks are selected
    # many times, others should never be touched. Exercise a partial last WG.
    pk, pv = (Buf(a.nbytes, 0) for a in cache)
    seen = Buf(((pos + t + 127) // 128) * 4, 0)
    for tile in np.split(sel.ravel(), [top - 1]):
        tile_buf = upload(tile)
        launch(mod, "ie_qsa_sparse_q8", (tile.size + 255) // 256, 1,
               Args(*inputs[1:3], pk, pv, tile_buf, seen, tile.size))
        sync()
    launch(mod, "ie_attn_dsa_tok_v2", t * kv_heads * splits, 1,
           Args(*inputs, part, out, pos, heads, kv_heads, t, top, splits, counts, None, gate_buf, 256,
                q.strides[0], q.strides[0], 0, gate.strides[0], None, None, pk, pv))
    sync()
    np.testing.assert_allclose(out.get(np.float32, q.shape), y, rtol=1e-6, atol=1e-7)
    used = np.zeros(pos + t, dtype=bool)
    used[sel[:, :, None] * 4 + np.arange(4)] = True
    for host, dev in zip(cache, (pk, pv)):
        staged = dev.get(np.int8, host.shape)
        np.testing.assert_array_equal(staged[used], host[used])
        assert not staged[~used].any()
    # Full-prefix copy must include the partial tile at the end.
    nv = cache[0].nbytes // 16
    launch(mod, "ie_qsa_stage_q8", (nv + 1023) // 1024, 1, Args(*inputs[1:3], pk, pv, nv))
    sync()
    for host, dev in zip(cache, (pk, pv)):
        np.testing.assert_array_equal(dev.get(np.int8, host.shape), host)
    if t <= 16:
        # First force many collisions, then exercise the reuse case. A retained
        # block cannot alias an incomplete block containing uncommitted rows.
        for slots in (5, 5801):
            first = t * top
            tags = Buf(slots * 8, 0)
            pk, pv = [Buf((first + slots) * 4 * kv_heads * 272) for _ in range(2)]
            for epoch in (1, 2):
                inputs[3].put(sel)
                launch(mod, "ie_qsa_cache_q8", t * top, 1,
                       Args(*inputs[1:3], pk, pv, inputs[3], tags, pos, epoch, first, slots))
                launch(mod, "ie_attn_dsa_tok_v2", t * kv_heads * splits, 1,
                       Args(*inputs, part, out, pos, heads, kv_heads, t, top, splits, counts, None, gate_buf,
                            256, q.strides[0], q.strides[0], 0, gate.strides[0], None, None, pk, pv))
                sync()
                np.testing.assert_allclose(out.get(np.float32, q.shape), y, rtol=1e-6, atol=1e-7)
                remap = inputs[3].get(np.uint32, sel.shape)
                assert np.all(remap < first + slots)
                for host, dev in zip(cache, (pk, pv)):
                    packed = dev.get(np.int8, (first + slots, 4, kv_heads, 272))
                    rows = sel[:, :, None] * 4 + np.arange(4)
                    np.testing.assert_array_equal(packed[remap], host[rows])
    for i in range(t):
        tail = np.arange(((pos + i + 1) // 4) * 4, pos + i + 1)
        rows = np.concatenate(((4 * sel[i, :, None] + np.arange(4)).ravel(), tail))
        for h in range(kv_heads):
            def decode(a):
                r = a[rows, h]
                return r[:, :256].astype(np.float32) * r[:, 256:].view(np.float16).repeat(32, axis=1)
            k, v = map(decode, cache)
            group = (i, slice(8 * h, 8 * h + 8))
            scores = q[group] @ k.T / 16
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            ref = (weights / weights.sum(axis=1, keepdims=True)) @ v / (1 + np.exp(-gate[group]))
            np.testing.assert_allclose(y[group], ref, atol=3e-6, rtol=1e-4)
    assert not counts.get(np.uint32, t * kv_heads).any()
    print(f"Q8 gather OK, T={t}, pos={pos}, splits={splits}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", nargs="?", type=Path, default=Path("build/ie_kernels_q8.hsaco"))
    args = parser.parse_args()
    ck(H.hipInit(0), "init")
    mod = Module(args.module)
    rng = np.random.default_rng(9521)
    check_embedding(mod)
    check_projection(mod, rng, 8188, 19, k_only=True)
    check_projection(mod, rng, 8188, 31)
    check_projection(mod, rng, 262136, 16)
    for t, pos, groups in [(1, 262131, 40), (7, 32513, 8), (39, 8191, 2), (128, 16257, 1)]:
        check_index(mod, rng, t, pos, groups)
    for t, pos, splits in [(1, 8225, 32), (7, 8269, 5), (16, 8189, 2), (33, 9054, 1)]:
        check_gather(mod, rng, t, pos, splits)
    # Cross block 65535 and exercise the release profile's long-prompt tiling.
    check_index(mod, rng, 128, 262144, 2, splits=32)
    check_gather(mod, rng, 7, 262151, 12)


if __name__ == "__main__":
    main()
