"""Compare RDNA4 mixed-IQ expert kernels to the generic grouped implementation."""

import argparse
from pathlib import Path

import numpy as np

from attn_long_bench import Args, Buf, H, Module, ck, launch, sync
from requant_dflash_q4k import TYPE_INFO, parse_gguf


def upload(a):
    b = Buf(a.nbytes)
    b.put(a)
    return b


def check(mod, rng, f, offset, typ, nb, tokens, xdiv):
    name, block, size = TYPE_INFO[typ]
    suffix = name.lower().replace("_", "")
    k, experts, rows = 8, 13, 160
    slots = tokens * k
    qbytes = rows * nb * 32 // block * size
    f.seek(offset)
    weights = upload(np.frombuffer(f.read(qbytes * experts), np.uint8))
    # Use padded strides and deliberately leave the final expert idle.
    routes = np.zeros((tokens, k + 4), dtype=np.uint32)
    for row in routes:
        row[:k] = rng.choice(experts - 1, k, replace=False)
    ids = routes[:, :k].ravel()
    order = np.argsort(ids, kind="stable").astype(np.uint32)
    offs = np.searchsorted(ids[order], np.arange(experts + 1)).astype(np.uint32)
    x = rng.integers(-127, 128, (slots // xdiv, nb * 40 + 16), dtype=np.int8)
    x[:, nb * 32:nb * 36].view(np.float32)[:] = rng.uniform(0.001, 0.03, (len(x), nb))
    x[:, nb * 36:nb * 40].view(np.int32)[:] = x[:, :nb * 32].reshape(-1, nb, 32).sum(axis=2)
    r, pairs, offsets, xp = map(upload, (routes, order, offs, x))
    shape = (slots, rows + 4)
    ref, slot, gemm = [Buf(slots * (rows + 4) * 4, 0) for _ in range(3)]
    tail = (qbytes, x.strides[0], shape[1] * 4, xdiv)
    sorted_args = (rows, nb, pairs, offsets, 0, *tail)
    launch(mod, "ie_gexp_raw_t", (rows + 15) // 16, experts,
           Args(weights, xp, ref, *sorted_args, typ, None, 0))
    launch(mod, "ie_gexp_slot_" + suffix, (rows + 7) // 8, slots,
           Args(weights, xp, slot, rows, nb, r, routes.strides[0], k, *tail))
    launch(mod, "ie_gemm_rq_exp_" + suffix, (rows + 127) // 128, experts,
           Args(weights, xp, gemm, *sorted_args, None, 0))
    sync()
    expected = ref.get(np.float32, shape)
    assert np.isfinite(expected).all() and np.any(expected)
    np.testing.assert_allclose(slot.get(np.float32, shape), expected, rtol=1e-6, atol=1e-6)
    out = gemm.get(np.float32, shape)
    np.testing.assert_allclose(out, expected, rtol=5e-5, atol=2e-6)
    print(f"{name} nb={nb} tokens={tokens} xdiv={xdiv} OK, max error {np.max(abs(expected-out)):.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Qwen4-35B IQ2_S first GGUF shard")
    parser.add_argument("--module", type=Path, default=Path("build/ie_kernels_q8.hsaco"))
    args = parser.parse_args()
    ck(H.hipInit(0), "init")
    mod = Module(args.module)
    rng = np.random.default_rng(123)
    info = parse_gguf(args.model)
    with args.model.open("rb") as f:
        for typ in (16, 17, 18, 19, 21, 22, 29):
            tensor = next(t for t in info["tensors"] if t["type"] == typ and t["n_dims"] == 3)
            offset = info["data_off"] + tensor["offset"]
            for nb, tokens, xdiv in [(16, 1, 1), (64, 7, 8), (16, 101, 1), (64, 101, 8)]:
                check(mod, rng, f, offset, typ, nb, tokens, xdiv)


if __name__ == "__main__":
    main()
