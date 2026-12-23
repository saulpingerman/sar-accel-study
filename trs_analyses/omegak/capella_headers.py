"""Stripmap parameters of the local Capella stripmap CPHD files, read by FastSAR 0.4.1's reader on a short run of
pulses at mid-collection (2048 pulses): carrier, bandwidth, PRF, platform speed and altitude, slant range of the scene
reference point, grazing angle, squint and the processed aperture for the vendor's azimuth resolution.
    python -I capella_headers.py <out.json> <cphd> [<cphd> ...]
"""
import os, sys, json, datetime
sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from fastsar import io, __version__

C = 299792458.0
out, files = sys.argv[1], sys.argv[2:]
rec = dict(fastsar=__version__, date=datetime.datetime.utcnow().isoformat() + 'Z', note=__doc__, collections={})
for f in files:
    r = io._open_cphd(f)
    m = r.cphd_meta
    ch = m.Data.Channels[0]
    P, K = int(ch.NumVectors), int(ch.NumSamples)
    lo = P // 2 - 1024
    col, meta = io.read_cphd(f, meta=True, troposphere=False, pulses=(lo, lo + 2048))
    tx, rcv = np.asarray(meta['tx']), np.asarray(meta['rcv'])
    t = np.asarray(meta['tx_time'])
    R, o = np.asarray(meta['R']), np.asarray(meta['origin'])
    ecf = tx @ R + o                                   # ECF positions of the transmitter
    v = np.gradient(ecf, t, axis=0)
    srp = np.asarray(meta['srp'], np.float64)
    los = srp - ecf[1024]
    rng = np.linalg.norm(los)
    up = srp / np.linalg.norm(srp)
    graze = np.degrees(np.arcsin(-los @ up / rng))
    vhat = v[1024] / np.linalg.norm(v[1024])
    squint = np.degrees(np.arcsin(los @ vhat / rng))
    fmin, df = float(col['fmin']), float(col['df'])
    fc = fmin + K / 2 * df
    prf = 1.0 / float(np.median(np.diff(t)))
    vs = float(np.linalg.norm(v[1024]))
    alt = float(np.linalg.norm(ecf[1024]) - 6371e3)
    # effective (hyperbolic) velocity of the scene reference point from the range history of these pulses
    rr = np.linalg.norm(srp[None] - ecf, axis=1)
    tt = t - t[1024]
    A = np.c_[np.ones_like(tt), tt, tt * tt]
    c = np.linalg.lstsq(A, rr * rr, rcond=None)[0]
    vr = float(np.sqrt(c[2]))                         # R^2 = r0^2 + b t + Vr^2 t^2
    lam = C / fc
    rec['collections'][os.path.basename(f)] = dict(
        pulses=P, samples=K, fmin_hz=fmin, df_hz=df, bandwidth_hz=K * df, fc_hz=fc, prf_hz=prf,
        duration_s=P / prf, platform_speed_mps=vs, altitude_m_sphere=alt, earth_radius_srp_m=float(np.linalg.norm(srp)),
        orbit_radius_m=float(np.linalg.norm(ecf[1024])), slant_range_srp_m=float(rng), grazing_deg=float(graze),
        squint_deg=float(squint), effective_velocity_mps=vr, mode=str(meta.get('radar_mode', meta.get('mode', ''))),
        collector=str(meta.get('collector', '')), notes=meta.get('notes', []))
    print(json.dumps(rec['collections'][os.path.basename(f)], indent=1, default=str)[:1500], flush=True)
json.dump(rec, open(out, 'w'), indent=1, default=str)
