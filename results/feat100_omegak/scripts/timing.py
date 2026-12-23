"""Timings: FastSAR's omega-k and RDA as released (0.5.0: float64 phases in NumPy on
the host, JAX on its default device) and on the backends of 1.0, on the T-RS timing problem
(trs_analyses/omegak/timing_l4.py: a straight-track Capella-like stripmap, 9.65 GHz, 200 MHz sampled at 256 MHz, PRF
10,124 Hz, 7,301 m/s, 644 km, Hann over the processed band 0.012, random range-compressed echoes, the full P x N
zero-Doppler grid), host memory to host memory. Each configuration runs in its own process: one call to compile and
warm up, then REPEAT timed calls; the minimum is reported with every call and the peak host memory.

    python -I timing.py --out out.json --configs base:omegak,base:rda,new:omegak:cpu,new:rda:cuda,...
                        [--sizes 16384x512,16384x2048,16384x4096] [--repeat 3]
A config is TREE:ALGO[:BACKEND] with TREE base or new (--base, --new paths); BACKEND as stripmap.omegak's.
"""
import argparse, json, os, platform, resource, subprocess, sys, tempfile, time, datetime

C = 299792458.0
FC, B, FS, PRF, V, R0, D = 9.65e9, 200e6, 256e6, 10124.19, 7300.98, 644035.2, 0.0120
LAM = C / FC
S = os.path.expandvars('$FASTSAR_050')


def child(a):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    tree, alg, *rest = a.config.split(':')
    sys.path.insert(0, a.base if tree == 'base' else a.new)
    import numpy as np
    import fastsar
    from fastsar import stripmap as sm
    P, N = (int(v) for v in a.size.split('x'))
    t0 = 2 * (R0 - (N / 2) * C / (2 * FS)) / C
    p = sm.StripParams(fc=FC, B=B, Tp=1e-12, fs=FS, prf=PRF, v=V, r0=R0, La=2 * LAM / D, squint=0.0, na=P, nr=N, t0=t0,
                       eta0=-(P // 2) / PRF)
    rng = np.random.default_rng(0)
    data = ((rng.standard_normal((P, N), np.float32) + 1j * rng.standard_normal((P, N), np.float32)) / np.sqrt(2)).astype(np.complex64)
    kw = dict(compressed=True, awin='hann', umax=1.0)
    if alg == 'rda':
        kw['src'] = True
    if rest:
        kw['backend'] = rest[0]
    fn = getattr(sm, alg)
    row = dict(config=a.config, pulses=P, samples=N, pixels=P * N, fastsar=fastsar.__version__,
               jax_platforms=os.environ.get('JAX_PLATFORMS', ''), threads=len(os.sched_getaffinity(0)))
    try:
        import jax
        row['jax_default_backend'] = jax.default_backend()
    except Exception as e:                                         # noqa: BLE001
        row['jax_default_backend'] = f'unavailable: {e}'
    try:
        t = time.perf_counter()
        img = fn(data, p, **kw)[0]
        row['first_call_s'] = time.perf_counter() - t
        row['finite'] = bool(np.isfinite(img).all())
        img = None
        calls = []
        for _ in range(a.repeat):
            t = time.perf_counter()
            img = fn(data, p, **kw)[0]
            calls.append(time.perf_counter() - t)
            img = None
        row.update(calls_s=calls, seconds=min(calls), mpixel_per_s=P * N / min(calls) / 1e6)
    except Exception as e:                                         # noqa: BLE001
        row['error'] = f'{type(e).__name__}: {e}'
    row['peak_host_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(row, open(a.out, 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--configs', required=True)
    ap.add_argument('--sizes', default='16384x512,16384x2048,16384x4096')
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--base', default=S)
    ap.add_argument('--new', default=os.path.expandvars('$FASTSAR_NEW'))
    ap.add_argument('--config', help=argparse.SUPPRESS)
    ap.add_argument('--size', help=argparse.SUPPRESS)
    ap.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    out = dict(date=datetime.datetime.utcnow().isoformat() + 'Z', host=platform.node(), note=__doc__, runs=[],
               env={k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES', 'XLA_PYTHON_CLIENT_MEM_FRACTION',
                                                    'CUPY_GPU_MEMORY_LIMIT', 'OMP_NUM_THREADS')})
    try:
        out['nvidia_smi'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                                           capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                         # noqa: BLE001
        out['nvidia_smi'] = f'unavailable: {e}'
    for size in a.sizes.split(','):
        for cfg in a.configs.split(','):
            tmp = tempfile.mktemp(suffix='.json')
            cmd = [sys.executable, '-I', os.path.abspath(__file__), '--out', tmp, '--configs', cfg, '--config', cfg,
                   '--size', size, '--repeat', str(a.repeat), '--base', a.base, '--new', a.new, '--child']
            t = time.perf_counter()
            pr = subprocess.run(cmd, capture_output=True, text=True)
            if os.path.exists(tmp):
                row = json.load(open(tmp))
                os.remove(tmp)
            else:
                row = dict(config=cfg, size=size, error=f'child exited {pr.returncode}', stderr=pr.stderr[-2000:])
            row['wall_s'] = time.perf_counter() - t
            out['runs'].append(row)
            print(json.dumps({k: row.get(k) for k in ('config', 'pulses', 'samples', 'seconds', 'first_call_s', 'peak_host_rss_gb', 'error')}), flush=True)
            json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
