#!/usr/bin/env python3
"""Self-contained timing of FastSAR's wavenumber-domain stripmap algorithms against its factorized backprojection on
equal-size problems. It generates its own input, so nothing is uploaded.

Problem: a straight-track stripmap with Capella-like parameters (X band 9.65 GHz, 200 MHz, range sampling 256 MHz,
PRF 10,124 Hz, speed 7,301 m/s, slant range 644 km, Hann azimuth window over a processed band of 0.012 in
sin(look angle), the 2021 Capella stripmap's), P pulses x N range samples of range-compressed echoes (random complex
Gaussian samples: the content does not change the work), and the full zero-Doppler grid of P x N pixels as output.
  omegak      fastsar.stripmap.omegak as released (JAX float32 transforms and interpolation; its phase arrays and
              interpolation positions are computed in float64 with NumPy on the host), from the echoes in host memory
  rda         fastsar.stripmap.rda as released (the same split; secondary range compression on)
  omegak_dev  this script's reimplementation (not FastSAR code; host-side phases are a FastSAR 1.0 item): the same
              omega-k computed wholly on the device, one jitted JAX program that evaluates the same phase
              terms in float64 and the same transforms, Kaiser-windowed sinc (16 taps) and products in float32
              (omegak_dev below; equal to fastsar.stripmap.omegak to float32 rounding, checked by --check)
  rda_dev     the same for the range-Doppler algorithm
  ffbp        fastsar.patches.form_mosaic (patch mosaic of factorized backprojection, 1024 x 1024 patches, float32), from
              the frequency-domain phase history in host memory (patches.echoes_to_fx, prepared before the timer), on
              the same P x N grid (the plane of patches.straight_track), backend cuda (or cpu)
  ffbp_valid  the same on the rows whose processed aperture lies within the pulses (P minus one aperture)
Each configuration runs in its own process, is called once to compile and warm up, then timed REPEAT times host
memory to host memory; the minimum is reported, with every call, the peak host memory of the process and the device.
A configuration whose estimated host memory exceeds 85% of the available memory is skipped and recorded as such.

    python3 timing_l4.py --fastsar /path/to/FastSAR --out timing_l4.json
                         [--sizes 16384x512,16384x2048,16384x4096] [--algos omegak,rda,omegak_dev,rda_dev,ffbp,ffbp_valid]
                         [--repeat 3] [--ffbp-backend cuda] [--check]
Environment: JAX with CUDA (pip install "jax[cuda12]"), CuPy (cupy-cuda12x) and FastSAR's dependencies (numpy,
scipy); XLA_PYTHON_CLIENT_PREALLOCATE=false is set here.
"""
import argparse, json, os, platform, resource, subprocess, sys, time, datetime, tempfile

C = 299792458.0
FC, B, FS, PRF, V, R0, D = 9.65e9, 200e6, 256e6, 10124.19, 7300.98, 644035.2, 0.0120
LAM = C / FC
TAPS = 16
# host bytes per element of the [P, n] arrays, from local peaks (FastSAR 0.4.1 omega-k 15.2 GB at 16384 x 4096, n = 8250;
# RDA 8.1 GB, n = 4097), with a margin
HOST_FACTOR = dict(omegak=8 * 16, rda=8 * 16)


# ------------------------------------------------------------------ device-side omega-k and RDA (JAX, jitted)

def _x64():
    import jax
    if hasattr(jax, 'enable_x64'):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64()


def _fast(n):
    from scipy.fft import next_fast_len
    return next_fast_len(int(n))


def _ntp(p):
    return int(p.Tp / 2 * p.fs) * 2 + 1


def _kernels():
    import functools
    import jax
    import jax.numpy as jnp
    beta = 2.2 * (TAPS // 2)
    i0b = float(__import__('numpy').i0(beta))

    def interp(x, pos):
        h = TAPS // 2
        n = x.shape[1]
        i0 = jnp.floor(pos)
        fr = (pos - i0).astype(jnp.float32)
        i0 = i0.astype(jnp.int32)
        out = jnp.zeros(pos.shape, jnp.complex64)
        for k in range(-h + 1, h + 1):
            d = fr - jnp.float32(k)
            w = jnp.sinc(d) * jnp.i0(jnp.float32(beta) * jnp.sqrt(jnp.clip(1 - (d / h) ** 2, 0, 1))) / jnp.float32(i0b)
            out = out + jnp.take_along_axis(x, jnp.mod(i0 + k, n), axis=1) * w
        return out

    def hann(t):
        return jnp.where(jnp.abs(t) <= 1, 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip(t, -1, 1))), 0.0)

    def rect(t):
        return jnp.where(jnp.abs(t) <= 1, 1.0, 0.0)

    def cexp(ph):
        return (jnp.cos(ph) + 1j * jnp.sin(ph)).astype(jnp.complex64)

    def geometry(na, nr, fc, fs, prf, v, sq, t0, r_ref):
        fdc = 2 * v * jnp.sin(sq) / (C / fc)
        fe = fdc + jnp.mod(jnp.fft.fftfreq(na, 1 / prf) - fdc + prf / 2, prf) - prf / 2
        a = C * fe / (2 * v)
        Dd = jnp.sqrt(1 - (a / fc) ** 2)
        r = C * t0 / 2 + jnp.arange(nr) * C / (2 * fs)
        return fe[:, None], a[:, None], Dd[:, None], r[None, :]

    def spamp(fc, prf, v, f, s):
        return prf * jnp.sqrt(C / (2 * (fc + f) * v ** 2 * (1 - s * s) ** 1.5))

    @functools.partial(jax.jit, static_argnames=('n', 'hann_az'))
    def omegak(data, fc, Bw, fs, prf, v, r_ref, sq, La, umax, t0, n, hann_az=True):
        na, nr = data.shape
        fe, a, Dd, r = geometry(na, nr, fc, fs, prf, v, sq, t0, r_ref)
        f = jnp.fft.fftfreq(n, 1 / fs)[None, :]
        lam = C / fc
        X = jnp.fft.fft2(data, (na, n)) * cexp(4 * jnp.pi * r_ref / C * jnp.sqrt((fc + f) ** 2 - a * a) - 2 * jnp.pi * f * t0
                                               + 2 * jnp.pi * fe * r_ref * jnp.tan(sq) / v)
        fin = f * (2 * fc * Dd + f) / (jnp.sqrt((fc * Dd + f) ** 2 + a * a) + fc)
        s = a / (fc + fin)
        wa = hann(La * (s - jnp.sin(sq)) / lam / umax) if hann_az else rect(La * (s - jnp.sin(sq)) / lam / umax)
        amp = rect(fin / (Bw / 2)) * wa * (fc * Dd + f) / (fc + fin) * spamp(fc, prf, v, fin, s)
        W = amp.astype(jnp.float32) * cexp(jnp.pi / 4 + 4 * jnp.pi * f * (C * t0 / 2 - r_ref) / C)
        Y = interp(X, fin * n / fs) * W
        Y = jnp.fft.ifft(Y, axis=1)[:, :nr] * (cexp(4 * jnp.pi * fc * Dd * (r - r_ref) / C) * jnp.sqrt(r).astype(jnp.float32))
        return jnp.fft.ifft(Y, axis=0)

    @functools.partial(jax.jit, static_argnames=('n', 'hann_az', 'src'))
    def rda(data, fc, Bw, fs, prf, v, r_ref, sq, La, umax, t0, n, hann_az=True, src=True):
        na, nr = data.shape
        fe, a, Dd, r = geometry(na, nr, fc, fs, prf, v, sq, t0, r_ref)
        f = jnp.fft.fftfreq(n, 1 / fs)[None, :]
        lam = C / fc
        s = a / (fc + f)
        wa = hann(La * (s - jnp.sin(sq)) / lam / umax) if hann_az else rect(La * (s - jnp.sin(sq)) / lam / umax)
        ph = jnp.pi / 4 + 2 * jnp.pi * fe * r_ref * jnp.tan(sq) / v
        if src:
            ph = ph - jnp.pi * f * f * r_ref * C * fe * fe / (2 * v ** 2 * fc ** 3 * Dd ** 3)
        H = (rect(f / (Bw / 2)) * wa * spamp(fc, prf, v, f, s)).astype(jnp.float32) * cexp(ph)
        X = jnp.fft.fft2(data, (na, n)) * H
        X = jnp.concatenate([X[:, :n // 2], jnp.zeros_like(X), X[:, n // 2:]], axis=1)
        pos = (2 * r / (C * Dd) - t0) * 2 * fs
        Z = interp(jnp.fft.ifft(X, axis=1) * 2, pos) * (cexp(4 * jnp.pi * fc * Dd * r / C) * jnp.sqrt(r).astype(jnp.float32))
        return jnp.fft.ifft(Z, axis=0)
    return omegak, rda


_K = None


def _args(p, r_ref, umax):
    return (p.fc, p.B, p.fs, p.prf, p.v, p.r0 if r_ref is None else r_ref, p.squint, p.La, umax, p.t0)


def omegak_dev(data, p, awin='hann', umax=1.0, r_ref=None):
    """fastsar.stripmap.omegak(data, p, compressed=True, awin=awin, umax=umax, r_ref=r_ref) on the device."""
    global _K
    import numpy as np
    import jax.numpy as jnp
    if awin not in ('hann', None):
        raise ValueError('awin: hann or None')
    with _x64():
        if _K is None:
            _K = _kernels()
        n = _fast(2 * (data.shape[1] + _ntp(p)))
        img = _K[0](jnp.asarray(data, jnp.complex64), *_args(p, r_ref, umax), n=n, hann_az=awin == 'hann')
        return np.asarray(img)


def rda_dev(data, p, awin='hann', umax=1.0, r_ref=None, src=True):
    """fastsar.stripmap.rda(data, p, compressed=True, awin=awin, umax=umax, r_ref=r_ref, src=src) on the device."""
    global _K
    import numpy as np
    import jax.numpy as jnp
    with _x64():
        if _K is None:
            _K = _kernels()
        n = _fast(data.shape[1] + _ntp(p))
        img = _K[1](jnp.asarray(data, jnp.complex64), *_args(p, r_ref, umax), n=n, hann_az=awin == 'hann', src=src)
        return np.asarray(img)


# ------------------------------------------------------------------ timing

def params(sm, P, N):
    t0 = 2 * (R0 - (N / 2) * C / (2 * FS)) / C
    return sm.StripParams(fc=FC, B=B, Tp=1e-12, fs=FS, prf=PRF, v=V, r0=R0, La=2 * LAM / D, squint=0.0, na=P, nr=N,
                          t0=t0, eta0=-(P // 2) / PRF)


def device_info(np, jax):
    d = dict(jax=jax.__version__, jax_devices=[str(x) for x in jax.devices()], jax_backend=jax.default_backend(),
             host=platform.node(), cpus=os.cpu_count(), python=platform.python_version(), numpy=np.__version__)
    try:
        d['nvidia_smi'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,clocks.max.sm',
                                          '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                   # noqa: BLE001
        d['nvidia_smi'] = f'unavailable: {e}'
    try:
        import cupy
        d['cupy'] = cupy.__version__
    except Exception as e:                                   # noqa: BLE001
        d['cupy'] = f'unavailable: {e}'
    d['mem_total_gb'] = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
    return d


def mem_available_gb():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable'):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float('inf')


def child(a):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    sys.path.insert(0, os.path.abspath(a.fastsar))
    import numpy as np
    import fastsar
    from fastsar import stripmap as sm, patches
    import jax
    rec = dict(script=os.path.basename(__file__), date=datetime.datetime.utcnow().isoformat() + 'Z', fastsar=fastsar.__version__,
               fastsar_path=os.path.abspath(a.fastsar), device=device_info(np, jax),
               parameters=dict(fc=FC, B=B, fs=FS, prf=PRF, v=V, r0=R0, D=D, window='hann', umax=1.0, patch=a.patch,
                               ffbp_backend=a.ffbp_backend, repeat=a.repeat, taps=TAPS), runs=[])
    for size in a.sizes.split(','):
        P, N = (int(v) for v in size.lower().split('x'))
        p = params(sm, P, N)
        rng = np.random.default_rng(0)
        data = ((rng.standard_normal((P, N), np.float32) + 1j * rng.standard_normal((P, N), np.float32)) / np.sqrt(2)).astype(np.complex64)
        r, x = sm.axes(p, None, N, P)
        aperture = int(np.ceil(D * R0 / V * PRF))        # pulses of one processed aperture (straight track)
        for algo in a.algos.split(','):
            row = dict(algo=algo, pulses=P, samples=N, pixels=P * N, aperture_pulses=aperture)
            try:
                if algo in HOST_FACTOR:
                    n = _fast(2 * (N + 1)) if algo == 'omegak' else _fast(N + 1)
                    need = P * n * HOST_FACTOR[algo] / 1e9
                    row['host_estimate_gb'] = need
                    if need > 0.85 * mem_available_gb():
                        raise MemoryError(f'skipped: about {need:.1f} GB of host memory needed, {mem_available_gb():.1f} GB available')
                if algo in ('omegak', 'rda'):
                    fn = sm.omegak if algo == 'omegak' else sm.rda
                    kw = dict(compressed=True, awin='hann', umax=1.0)
                    if algo == 'rda':
                        kw['src'] = True

                    def call():
                        return fn(data, p, **kw)[0]
                elif algo in ('omegak_dev', 'rda_dev'):
                    fn = omegak_dev if algo == 'omegak_dev' else rda_dev

                    def call():
                        return fn(data, p, awin='hann', umax=1.0)
                else:
                    fx = patches.echoes_to_fx(data, p, compressed=True)
                    ant = patches.straight_track(p)
                    beam = patches.stripmap_beam(p, ant)
                    i0, i1 = (0, P) if algo == 'ffbp' else (aperture // 2, P - aperture // 2)
                    if i1 <= i0:
                        raise ValueError(f'{P} pulses hold no complete aperture of {aperture}')
                    row['pixels'] = (i1 - i0) * N

                    def call():
                        return patches.form_mosaic(fx, ant, (x[i0], r[0], 0.0), i1 - i0, N, x[1] - x[0], r[1] - r[0],
                                                   patch=(a.patch, a.patch), beam=beam, umax=1.0, awin='hann',
                                                   backend=a.ffbp_backend)
                t = time.perf_counter()
                img = call()
                row['first_call_s'] = time.perf_counter() - t
                row['finite'] = bool(np.isfinite(img).all())
                img = None
                calls = []
                for _ in range(a.repeat):
                    t = time.perf_counter()
                    img = call()
                    calls.append(time.perf_counter() - t)
                    img = None
                row['calls_s'] = calls
                row['seconds'] = min(calls)
                row['mpixel_per_s'] = row['pixels'] / row['seconds'] / 1e6
            except Exception as e:                                # noqa: BLE001
                row['error'] = f'{type(e).__name__}: {e}'
            row['peak_host_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            rec['runs'].append(row)
            print(json.dumps(row), flush=True)
            json.dump(rec, open(a.out, 'w'), indent=1, default=float)
        data = None
    json.dump(rec, open(a.out, 'w'), indent=1, default=float)


def check(a):
    """omegak_dev and rda_dev against fastsar.stripmap on a small random problem (the default device)."""
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    sys.path.insert(0, os.path.abspath(a.fastsar))
    import numpy as np
    from fastsar import stripmap as sm
    P, N = 4096, 1024
    p = params(sm, P, N)
    rng = np.random.default_rng(1)
    data = ((rng.standard_normal((P, N)) + 1j * rng.standard_normal((P, N))) / np.sqrt(2)).astype(np.complex64)
    out = {}
    for name, ref_fn, dev_fn in (('omegak', sm.omegak, omegak_dev), ('rda', sm.rda, rda_dev)):
        ref = ref_fn(data, p, compressed=True, awin='hann', umax=1.0)[0]
        dev = dev_fn(data, p, awin='hann', umax=1.0)
        out[name] = float(10 * np.log10(np.sum(np.abs(dev - ref) ** 2) / np.sum(np.abs(ref) ** 2)))
    print(json.dumps(dict(check_relative_difference_db=out, size=f'{P}x{N}')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fastsar', required=True, help='path of the FastSAR source tree (the directory holding fastsar/)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--sizes', default='16384x512,16384x2048,16384x4096')
    ap.add_argument('--algos', default='omegak,rda,omegak_dev,rda_dev,ffbp,ffbp_valid')
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--ffbp-backend', default='cuda')
    ap.add_argument('--patch', type=int, default=1024)
    ap.add_argument('--check', action='store_true', help='compare omegak_dev and rda_dev with FastSAR first')
    ap.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--check-child', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    if a.check_child:
        json.dump(check(a), open(a.out, 'w'))
        return
    out = dict(runs=[], note=__doc__)
    if a.check:
        tmp = tempfile.mktemp(suffix='.json')
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--fastsar', a.fastsar, '--out', tmp, '--check-child'],
                           capture_output=True, text=True)
        sys.stdout.write(p.stdout[-2000:])
        out['check'] = json.load(open(tmp)) if os.path.exists(tmp) else dict(error=p.stderr[-2000:])
        if os.path.exists(tmp):
            os.remove(tmp)
    # one process per (size, algorithm): each run's peak host memory is its own, and a run that fails or runs out of
    # memory is recorded without stopping the others
    for size in a.sizes.split(','):
        for algo in a.algos.split(','):
            tmp = tempfile.mktemp(suffix='.json')
            cmd = [sys.executable, os.path.abspath(__file__), '--fastsar', a.fastsar, '--out', tmp, '--sizes', size,
                   '--algos', algo, '--repeat', str(a.repeat), '--ffbp-backend', a.ffbp_backend, '--patch', str(a.patch), '--child']
            t = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True)
            sys.stdout.write(p.stdout[-3000:]); sys.stdout.flush()
            if os.path.exists(tmp):
                r = json.load(open(tmp)); os.remove(tmp)
                out.update({k: v for k, v in r.items() if k != 'runs'})
                out['runs'] += r['runs']
            else:
                out['runs'].append(dict(algo=algo, size=size, error=f'child exited {p.returncode}', stderr=p.stderr[-2000:],
                                        wall_s=time.perf_counter() - t))
            json.dump(out, open(a.out, 'w'), indent=1, default=float)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
