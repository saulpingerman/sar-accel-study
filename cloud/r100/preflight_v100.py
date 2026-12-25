"""Checks a record job makes on its instance before it times anything.

    python preflight_v100.py snapshot
        one line: the CuPy this interpreter imports (version, file) and every installed distribution whose name
        starts with cupy. A job prints it before its first pip command and after its last; the two must be equal
        (the image's CuPy is the one the earlier records ran on; FastSAR lists cupy-cuda12x[ctk] as a dependency
        since 0.2.0, so a pip command without --no-deps would install another build beside it).

    python preflight_v100.py check <commit> <version> <cpu|gpu|tpu> <clone directory>
        exit status 0 and "PREFLIGHT OK", or 1 and "PREFLIGHT FAILED: <reasons>", after checking that
        - the clone is at <commit> and the fastsar that imports is the clone's, at <version>;
        - the CPU kernels are native builds: FASTSAR_KERNELS=native is set (a kernel that cannot be compiled then
          raises instead of loading a prebuilt object), the clone carries no prebuilt objects (fastsar/_prebuilt),
          and fastsar.doctor reports "native build" for every kernel family;
        - gpu: CuPy imports and sees a device; tpu: CuPy is not installed and JAX's first device is a TPU.
"""
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys


def snapshot():
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                   if (d.metadata['Name'] or '').lower().startswith('cupy'))
    if importlib.util.find_spec('cupy') is None:
        return f'cupy none; distributions {dists}'
    import cupy
    return f'cupy {cupy.__version__} {cupy.__file__}; distributions {dists}'


def check(commit, version, kind, clone):
    bad = []
    head = subprocess.run(['git', '-C', clone, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if head != commit:
        bad.append(f'the clone is at {head or "no commit"}, not {commit}')
    import fastsar
    from fastsar import doctor
    here = os.path.realpath(os.path.dirname(fastsar.__file__))
    if here != os.path.realpath(os.path.join(clone, 'fastsar')):
        bad.append(f'fastsar imports from {here}, not from the clone')
    if fastsar.__version__ != version:
        bad.append(f'fastsar.__version__ is {fastsar.__version__}, not {version}')
    if os.environ.get('FASTSAR_KERNELS') != 'native':
        bad.append('FASTSAR_KERNELS is not native')
    if os.path.isdir(os.path.join(here, '_prebuilt')):
        bad.append('the clone carries prebuilt kernels (fastsar/_prebuilt)')
    c = doctor.check(probe=False)
    fam = c['kernels'].get('families', {})
    print('doctor: compiler', c['compiler'].get('version'), '| kernels mode', repr(c['kernels'].get('mode')), '|',
          json.dumps({n: f['text'] for n, f in fam.items()}), '| cpu', c['backends'].get('cpu'))
    if not fam:
        bad.append('fastsar.doctor lists no kernel family: ' + str(c['kernels'].get('error')))
    notnative = {n: f['text'] for n, f in fam.items() if f['path'] != 'native'}
    if notnative:
        bad.append(f'kernels that are not native builds: {notnative}')
    print('snapshot:', snapshot())
    if kind == 'gpu':
        try:
            import cupy
            n = cupy.cuda.runtime.getDeviceCount()
            print('cupy devices', n, cupy.cuda.Device(0).mem_info)
            if n < 1:
                bad.append('CuPy sees no device')
        except Exception as e:                                       # noqa: BLE001  (any failure is the finding)
            bad.append(f'CuPy does not run: {type(e).__name__}: {e}')
    if kind == 'tpu':
        if importlib.util.find_spec('cupy') is not None or 'distributions []' not in snapshot():
            bad.append('CuPy is installed on the TPU VM')
        import jax
        dev = jax.devices()
        print('jax', jax.__version__, dev)
        if not dev or dev[0].platform.lower() != 'tpu':
            bad.append(f'JAX has no TPU device: {dev}')
    print('PREFLIGHT FAILED: ' + '; '.join(bad) if bad else 'PREFLIGHT OK')
    return 1 if bad else 0


if __name__ == '__main__':
    if sys.argv[1] == 'snapshot':
        print(snapshot())
    else:
        sys.exit(check(*sys.argv[2:6]))
