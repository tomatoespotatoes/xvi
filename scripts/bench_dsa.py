r"""Compare Q4 ie_attn_dsa_tok_v2 with the native Qwen4 launch shape.

From the repository root in PowerShell:
    . .\scripts\env-rocm.ps1
    python scripts\bench_dsa.py baseline_q4.hsaco candidate_q4.hsaco
"""

import argparse
import ctypes as C
from pathlib import Path
from statistics import median
import sys

import numpy as np

POS, TMAX, TOP, NH, NK, HD = 262144, 128, 512, 16, 2, 256
ROW, STRIDE, PSZ = 160, NH * HD * 4, 260
KERNEL = "ie_attn_dsa_tok_v2"
CASES = ((128, 1), (1, 32))


def selected_rows(sel, t):
    # Each selected index names four complete consecutive positions. The
    # final incomplete block is always included separately by the kernel.
    end = POS + t + 1
    rows = (sel[t, :, None] * 4 + np.arange(4, dtype=np.uint32)).ravel()
    return np.concatenate((rows, np.arange(end & ~3, end, dtype=np.uint32)))


def fill_cache(rng, upload, sample_rows):
    """Stream Q4 records in small chunks and retain two queries for CPU checks."""
    sample = np.empty((sample_rows.size, NK, ROW), np.uint8)
    for lo in range(0, POS + TMAX, 4096):
        hi = min(POS + TMAX, lo + 4096)
        chunk = rng.integers(0, 256, (hi - lo, NK, ROW), dtype=np.uint8)
        # Each 256-wide head stores 128 packed nibble bytes, then eight
        # little-endian (scale, minimum) pairs of finite FP16 values.
        dm = chunk[:, :, 128:].view("<f2").reshape(hi - lo, NK, 8, 2)
        dm[..., 0] = rng.uniform(0.06, 0.34, dm.shape[:-1])
        dm[..., 1] = rng.uniform(-0.2, 0.2, dm.shape[:-1]) - 7.5 * dm[..., 0]
        take = (sample_rows >= lo) & (sample_rows < hi)
        sample[take] = chunk[sample_rows[take] - lo]
        upload(lo * NK * ROW, chunk)
    return sample


def unpack(records):
    # One KV head. The lower nibble precedes the higher nibble.
    data = records[:, :128]
    x = np.empty((len(records), HD), dtype=np.float32)
    x[:, 0::2], x[:, 1::2] = data & 15, data >> 4
    d = records[:, 128:].view("<f2").reshape(-1, 8, 2).astype(np.float32)
    z = x.reshape(-1, 8, 32)
    z *= d[:, :, 0, None]
    z += d[:, :, 1, None]
    return x


def cpu_attention(query, k, v):
    ref = np.empty((NH, HD), np.float64)
    for kh in range(NK):
        sl = slice(kh * 8, kh * 8 + 8)
        scores = np.einsum("hd,rd->hr", query[sl], unpack(k[:, kh]), dtype=np.float64) / 16
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        ref[sl] = np.einsum("hr,rd->hd", weights, unpack(v[:, kh]), dtype=np.float64)
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=20, help="launches per timing sample")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2512)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    opt = parser.parse_args()
    if min(opt.rounds, opt.iters) < 1 or min(opt.warmup, opt.atol, opt.rtol) < 0:
        parser.error("rounds and iters must be positive, warmup and tolerances nonnegative")
    for f in (opt.baseline, opt.candidate):
        if not f.is_file():
            parser.error(f"missing Q4 code object {f}")

    # Reuse the repository's ctypes HIP bindings, including Windows DLL
    # search paths, the 256-thread launch and 1 MiB buffer guards.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "tools"))
    from attn_long_bench import Args, Buf, H, Module, PAD, ck, launch, sync

    ck(H.hipInit(0), "hipInit")
    modules = [Module(str(path)) for path in (opt.baseline, opt.candidate)]
    for mod in modules:
        mod.get(KERNEL)
    rng = np.random.default_rng(opt.seed)
    query = rng.standard_normal((TMAX, NH, HD), dtype=np.float32)
    sel = np.stack([rng.choice(POS // 4, TOP, replace=False) for _ in range(TMAX)]).astype(np.uint32)
    check_rows = [selected_rows(sel, t) for t in (0, TMAX - 1)]
    sample_rows = np.concatenate(check_rows)
    cache_size = (POS + TMAX) * NK * ROW
    k, v = Buf(cache_size), Buf(cache_size)
    q, selected, out = Buf(query.nbytes), Buf(sel.nbytes), Buf(query.nbytes)
    part = Buf(max(t * ns for t, ns in CASES) * NH * PSZ * 4)
    count = Buf(TMAX * NK * 4, fill=0)
    allocated = sum(b.size + PAD for b in (q, k, v, selected, out, part, count))
    print(f"Q4 pos={POS} heads={NH}/{NK} top_b={TOP} seed={opt.seed} "
          f"device buffers={allocated / 2**20:.2f} MiB", flush=True)
    q.put(query)
    selected.put(sel)

    def initialize(buf):
        def upload(offset, a):
            if offset + a.nbytes > buf.size:
                raise ValueError("KV upload exceeds buffer")
            ck(H.hipMemcpy(C.c_void_p(buf.addr + offset), a.ctypes.data_as(C.c_void_p),
                           C.c_size_t(a.nbytes), 1), "KV upload")
        return fill_cache(rng, upload, sample_rows)

    ks, vs = initialize(k), initialize(v)
    split = len(check_rows[0])
    ref = {0: cpu_attention(query[0], ks[:split], vs[:split]),
           TMAX - 1: cpu_attention(query[-1], ks[split:], vs[split:])}
    del ks, vs
    start, stop = C.c_void_p(), C.c_void_p()
    for ev in (start, stop):
        ck(H.hipEventCreate(C.byref(ev)), "hipEventCreate")

    def run_case(t, ns):
        # hip.c's da[] has 24 arguments for IE_QSA_QUANT. Strides are
        # bytes, optional gate, Q8 output, tree and packed caches are NULL.
        args = Args(q, k, v, selected, part, out, POS, NH, NK, t, TOP, ns,
                    count, None, None, 0, STRIDE, STRIDE, 0, 0, None, None, None, None)
        groups = t * NK * ns
        print(f"T={t} nsplit={ns} grid={groups}x256", flush=True)

        def invoke(j):
            launch(modules[j], KERNEL, groups, 1, args)

        def time_us(j):
            ck(H.hipEventRecord(start, None), "start")
            for _ in range(opt.iters):
                invoke(j)
            ck(H.hipEventRecord(stop, None), "stop")
            ck(H.hipEventSynchronize(stop), "wait")
            ms = C.c_float()
            ck(H.hipEventElapsedTime(C.byref(ms), start, stop), "elapsed time")
            return 1000.0 * ms.value / opt.iters

        results = []
        good = True
        for j, label in enumerate(("baseline", "candidate")):
            count.zero()
            for buf in (out, part):
                ck(H.hipMemset(buf.ptr, 255, C.c_size_t(buf.size)), "seed NaNs")
            invoke(j)
            sync()
            got = out.get(np.float32, t * NH * HD).reshape(t, NH, HD)
            if not np.isfinite(got).all() or count.get(np.uint32, t * NK).any():
                raise RuntimeError(f"{label} left nonfinite outputs or uncleared split counters")
            results.append(got)
            err = max(np.max(np.abs(got[i] - expected)) for i, expected in ref.items() if i < t)
            print(f"  {label}: CPU sample max_abs={err:.8g} RMS={np.sqrt(np.mean(got**2)):.6g}")
            good &= all(np.allclose(got[i], expected, atol=opt.atol, rtol=opt.rtol)
                        for i, expected in ref.items() if i < t)
        a, b = results
        diff = np.abs(a - b)
        bad = np.count_nonzero(~np.isclose(b, a, atol=opt.atol, rtol=opt.rtol))
        good &= bad == 0
        print(f"  A/B max_abs={diff.max():.8g} rms={np.sqrt(np.mean(diff**2)):.8g} "
              f"changed={np.count_nonzero(diff)} out_of_tolerance={bad}/{a.size}", flush=True)
        for _ in range(opt.warmup):
            invoke(0)
            invoke(1)
        sync()
        samples = [[], []]
        for r in range(opt.rounds):
            for j in (r % 2, 1 - r % 2):
                samples[j].append(time_us(j))
        base_us, cand_us = map(median, samples)
        print(f"  medians over {opt.rounds} x {opt.iters}: baseline={base_us:.2f} us "
              f"candidate={cand_us:.2f} us speedup={base_us/cand_us:.3f}x "
              f"numerics={'PASS' if good else 'FAIL'}", flush=True)
        return good

    try:
        passed = [run_case(*shape) for shape in CASES]
        return 0 if all(passed) else 1
    finally:
        for ev in (start, stop):
            H.hipEventDestroy(ev)
        for mod in modules:
            H.hipModuleUnload(mod.mod)


if __name__ == "__main__":
    sys.exit(main())
