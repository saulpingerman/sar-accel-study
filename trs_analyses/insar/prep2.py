#!/usr/bin/env python3
"""Second pass of the Panama spotlight (Umbra-05, 2023-07-25 02:30:32 UTC, one week after the paper's Umbra-04 pass of
2023-07-18 at the same time of day), prepared as prep.py prepared panama.npz but in panama.npz's own local frame, so
that both passes are formed on the same grid (the first pass's vendor grid: nx, ny, spx, spy, e1, e2 about the
frame origin).

The CPHD is read by FastSAR 0.4.1's reader (io.read_cphd), with the choices prep.py made: no troposphere correction,
no resampling of the per-pulse frequency grids, antenna phase centre (tx + rcv) / 2, invalid pulses trimmed. The
first pass's frame is not in panama.npz; it is recovered from the first pass's SICD (results/fastsar/panama_sicd.xml):
the frame's rotation R1 from the SICD's row and column unit vectors (ECF) and the same vectors in panama.npz's frame
(e2, e1), and its origin from the SICD's scene centre point, which is checked against the first pass's antenna track
and against the second pass's own scene reference point. The second pass's samples are re-referenced from its
scene reference point to the frame origin (half the two-way path, as the file compensates).

Writes <out>.npz (S, ant, fmin, df, nx, ny, spx, spy, e1, e2, info, tx, rcv) and <json> with the geometry checks and
the flat-terrain misregistration the two geometries predict on the vendor grid.

  python -I prep2.py <pass2 CPHD> <panama.npz> <panama_sicd.xml> <out.npz> <geometry.json>
"""
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np  # noqa: E402

import fastsar  # noqa: E402
from fastsar import io as fio  # noqa: E402

C = 299792458.0


def sicd_geometry(path):
    x = open(path).read()
    t = ET.fromstring(re.sub(r' xmlns="[^"]+"', '', x, count=1))

    def v(p):
        e = t.find(p)
        return np.array([float(e.find(k).text) for k in ('X', 'Y', 'Z')])
    return dict(scp=v('GeoData/SCP/ECF'), row_u=v('Grid/Row/UVectECF'), col_u=v('Grid/Col/UVectECF'),
                arp=v('SCPCOA/ARPPos'), arpv=v('SCPCOA/ARPVel'), scp_time=float(t.find('SCPCOA/SCPTime').text))


def frame1(sg, e1, e2):
    """R1 (rows: the local axes in ECF) from u_col -> e1, u_row -> e2 (range along rows, as prep.py found)."""
    A_loc = np.stack([e1, e2, np.cross(e1, e2)], 1)
    cu, ru = sg['col_u'] / np.linalg.norm(sg['col_u']), sg['row_u'] / np.linalg.norm(sg['row_u'])
    A_ecf = np.stack([cu, ru, np.cross(cu, ru)], 1)
    R1 = A_loc @ A_ecf.T
    return R1


def image_point(x, a, v, e1, e2, iters=8):
    """Points of the image plane span(e1, e2) through the origin with the range and range rate (Doppler) at the antenna
    position a [3] moving along v [3] that the points x [N, 3] have: where backprojection from that aperture puts x."""
    d = x - a
    R = np.linalg.norm(d, axis=1)
    rr = (d @ v) / R
    uv = np.stack([x @ e1, x @ e2], 1)                  # start: the orthogonal projection
    for _ in range(iters):
        p = uv[:, :1] * e1 + uv[:, 1:] * e2
        dp = p - a
        Rp = np.linalg.norm(dp, axis=1)
        rrp = (dp @ v) / Rp
        # Jacobian of (R, rr) with respect to (u, w)
        J = np.empty((len(x), 2, 2))
        for k, e in enumerate((e1, e2)):
            dR = (dp @ e) / Rp
            J[:, 0, k] = dR
            J[:, 1, k] = (e @ v) / Rp - rrp * dR / Rp
        r = np.stack([Rp - R, rrp - rr], 1)
        uv = uv - np.linalg.solve(J, r[:, :, None])[:, :, 0]
    return uv


def main():
    cphd, p1, sicdxml, out, gjson = sys.argv[1:6]
    t0 = time.time()
    d1 = np.load(p1, mmap_mode='r')
    e1, e2 = np.asarray(d1['e1'], np.float64), np.asarray(d1['e2'], np.float64)
    nx, ny, spx, spy = int(d1['nx']), int(d1['ny']), float(d1['spx']), float(d1['spy'])
    info1 = json.loads(str(d1['info']))
    ant1 = np.asarray(d1['ant'], np.float64)
    sg = sicd_geometry(sicdxml)
    R1 = frame1(sg, e1, e2)
    geo = dict(R1_orthonormality=float(np.abs(R1 @ R1.T - np.eye(3)).max()), R1_det=float(np.linalg.det(R1)))
    # prep.py's up axis is the geocentric radial of its origin: the SCP's must agree if the origin is the SCP
    srp1 = sg['scp'].copy()
    geo['up_vs_scp_radial_urad'] = float(np.degrees(np.arccos(np.clip(R1[2] @ (srp1 / np.linalg.norm(srp1)), -1, 1))) * np.pi / 180 * 1e6)
    # the first pass's antenna track (ECF) under that origin, against the SICD's aperture reference point
    trk1 = srp1 + ant1 @ R1
    dist = np.linalg.norm(trk1 - sg['arp'], axis=1)
    i = int(np.argmin(dist))
    seg = trk1[min(i + 1, len(trk1) - 1)] - trk1[max(i - 1, 0)]
    seg /= np.linalg.norm(seg)
    w = sg['arp'] - trk1[i]
    geo['pass1_arp_to_track_m'] = dict(nearest_pulse=i, along=float(w @ seg), across=float(np.linalg.norm(w - (w @ seg) * seg)))
    geo['pass1_vel_dir_vs_arpvel_deg'] = float(np.degrees(np.arccos(np.clip(seg @ sg['arpv'] / np.linalg.norm(sg['arpv']), -1, 1))))

    # the second pass, by FastSAR's reader
    t = time.time()
    d2, m2 = fio.read_cphd(cphd, meta=True, troposphere=False, regrid_tol=1e9)
    S = np.asarray(d2['S'].load() if hasattr(d2['S'], 'load') else d2['S'])
    if S.dtype != np.complex64:
        S = S.astype(np.complex64)
    read_s = time.time() - t
    R2, o2 = np.asarray(m2['R']), np.asarray(m2['origin'])
    tx = o2 + np.asarray(m2['tx']) @ R2
    rcv = o2 + np.asarray(m2['rcv']) @ R2
    srp2 = np.asarray(m2['srp'])
    geo['pass2_reader'] = dict(notes=[str(n) for n in m2.get('notes', [])], collector=m2.get('collector'), core_name=m2.get('core_name'),
                               start=m2.get('start'), pulses=[int(v) for v in m2['pulses']], fmin=float(d2['fmin']), df=float(d2['df']),
                               shape=list(S.shape), fixed_ref=bool(m2['fixed_ref']), read_s=read_s, origin_ecf=o2.tolist(), srp_ecf=srp2.tolist())
    geo['srp2_minus_scp1_m'] = (srp2 - srp1).tolist()
    geo['origin2_minus_scp1_m'] = (o2 - srp1).tolist()
    # into the first pass's frame
    tx1, rcv1 = (tx - srp1) @ R1.T, (rcv - srp1) @ R1.T
    ant = 0.5 * (tx1 + rcv1)
    ref_old = np.asarray(m2['ref'], np.float64)          # half the two-way path each pulse is compensated to now
    ref_new = 0.5 * (np.linalg.norm(tx1, axis=1) + np.linalg.norm(rcv1, axis=1))
    dref = ref_old - ref_new
    geo['rereference_m'] = dict(min=float(dref.min()), max=float(dref.max()))
    if np.abs(dref).max() > 0:
        S = fio.rereference(S, float(d2['fmin']), float(d2['df']), dref)

    # baseline and look geometry at the two aperture centres (frame 1)
    P1, P2 = len(ant1), len(ant)
    a1, a2 = ant1[P1 // 2], ant[P2 // 2]
    v1 = ant1[P1 // 2 + 1] - ant1[P1 // 2 - 1]
    v1 /= np.linalg.norm(v1)
    v2 = ant[P2 // 2 + 1] - ant[P2 // 2 - 1]
    v2 /= np.linalg.norm(v2)
    los1 = a1 / np.linalg.norm(a1)
    b = a2 - a1
    # pass 2's closest point to pass 1's track line (straight over the aperture)
    s_al = (a2 - a1) @ v1
    bperp_vec = b - s_al * v1
    bpar = bperp_vec @ los1
    bperp = bperp_vec - bpar * los1
    n1 = np.cross(e1, e2)
    geo['baseline_m'] = dict(along_track_offset=float(s_al), perpendicular=float(np.linalg.norm(bperp)), parallel=float(bpar),
                             perp_component_normal_to_image_plane=float(bperp @ n1))
    geo['range_center_km'] = [float(np.linalg.norm(a1) / 1e3), float(np.linalg.norm(a2) / 1e3)]
    geo['velocity_angle_deg'] = float(np.degrees(np.arccos(np.clip(v1 @ v2, -1, 1))))
    fc1 = info1['f0'] + info1['samples'] // 2 * info1['df']
    fc2 = float(d2['fmin']) + S.shape[1] // 2 * float(d2['df'])
    lam = C / fc1
    graze = np.arcsin(a1[2] / np.linalg.norm(a1))
    inc = np.pi / 2 - graze
    geo['height_of_ambiguity_m'] = float(lam * np.linalg.norm(a1) * np.sin(inc) / (2 * np.linalg.norm(bperp)))
    geo['center_frequency_hz'] = [fc1, fc2]
    geo['bandwidth_hz'] = [info1['bandwidth_hz'], float(d2['df']) * S.shape[1]]
    # angular support of each aperture about the scene centre, and their overlap in the image's azimuth direction
    def az_angles(A):
        u = A / np.linalg.norm(A, axis=1)[:, None]
        return np.degrees(np.arctan2(u @ e1, u @ (-e2)))     # angle of the look direction within the image plane
    t1, t2 = az_angles(ant1), az_angles(ant)
    lo, hi = max(t1.min(), t2.min()), min(t1.max(), t2.max())
    geo['aperture_deg'] = dict(pass1=[float(t1.min()), float(t1.max())], pass2=[float(t2.min()), float(t2.max())],
                               overlap_fraction=float(max(0.0, hi - lo) / max(np.ptp(t1), np.ptp(t2))))

    # where flat terrain (the horizontal plane through the origin) lands on the vendor grid in each pass
    ii, jj = np.meshgrid(np.linspace(0, nx - 1, 41), np.linspace(0, ny - 1, 31), indexing='ij')
    X, Y = (ii.ravel() - nx / 2.0) * spx, (jj.ravel() - ny / 2.0) * spy
    p = X[:, None] * e1 + Y[:, None] * e2
    # the ground point pass 1 images at p: along pass 1's range-Doppler circle down to z = 0
    up = np.array([0.0, 0.0, 1.0])
    d_ = p - a1
    Rg, rrg = np.linalg.norm(d_, axis=1), (d_ @ v1) / np.linalg.norm(d_, axis=1)
    # solve for x on z = 0 with the same range and range rate: two unknowns (x, y)
    xy = p[:, :2].copy()
    for _ in range(12):
        xg = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
        dd = xg - a1
        Rx = np.linalg.norm(dd, axis=1)
        rrx = (dd @ v1) / Rx
        J = np.empty((len(xy), 2, 2))
        for k in range(2):
            e = np.eye(3)[k]
            dR = (dd @ e) / Rx
            J[:, 0, k] = dR
            J[:, 1, k] = (e @ v1) / Rx - rrx * dR / Rx
        r = np.stack([Rx - Rg, rrx - rrg], 1)
        xy = xy - np.linalg.solve(J, r[:, :, None])[:, :, 0]
    xg = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
    q1 = image_point(xg, a1, v1, e1, e2)
    q2 = image_point(xg, a2, v2, e1, e2)
    geo['flat_terrain_check_pass1_px'] = float(np.abs(np.stack([(q1[:, 0] - X) / spx, (q1[:, 1] - Y) / spy], 1)).max())
    dpx = np.stack([(q2[:, 0] - q1[:, 0]) / spx, (q2[:, 1] - q1[:, 1]) / spy], 1)        # pass 2 minus pass 1, pixels
    geo['out_of_plane_m'] = dict(min=float((xg @ n1).min()), max=float((xg @ n1).max()))
    A = np.stack([np.ones_like(X), ii.ravel() - nx / 2.0, jj.ravel() - ny / 2.0], 1)
    fit = {}
    for name, cols in (('translation', 1), ('affine', 3)):
        coef, *_ = np.linalg.lstsq(A[:, :cols], dpx, rcond=None)
        res = dpx - A[:, :cols] @ coef
        fit[name] = dict(coef_az_rg=coef.tolist(), resid_max_px=float(np.abs(res).max()), resid_rms_px=float(np.sqrt((res ** 2).mean())))
    # a grid of the same kind (orthonormal axes, two spacings, a centre) can absorb all of the affine part but the
    # symmetric shear; that part over the scene and over a 2048-pixel block:
    J = np.array(fit['affine']['coef_az_rg'])[1:].T                 # d(shift)/d(pixel) [2 x 2]
    shear = 0.5 * (J[0, 1] + J[1, 0])
    fit['shear_per_px'] = float(shear)
    fit['shear_over_2048_px'] = float(abs(shear) * 2048)
    fit['range_scale'] = float(J[1, 1]); fit['azimuth_scale'] = float(J[0, 0]); fit['rotation'] = float(0.5 * (J[1, 0] - J[0, 1]))
    geo['flat_terrain_misregistration_px'] = dict(az=[float(dpx[:, 0].min()), float(dpx[:, 0].max())],
                                                  rg=[float(dpx[:, 1].min()), float(dpx[:, 1].max())], fit=fit)
    # sensitivity to height: 100 m above the plane at the scene centre
    xh = np.array([[0.0, 0.0, 100.0]])
    geo['height_100m_shift_px'] = ((image_point(xh, a2, v2, e1, e2) - image_point(xh, a1, v1, e1, e2))[0] / [spx, spy]).tolist()

    info = dict(name='panama_pass2', cphd=os.path.basename(cphd), vectors=int(S.shape[0]), samples=int(S.shape[1]),
                f0=float(d2['fmin']), df=float(d2['df']), bandwidth_hz=float(d2['df']) * S.shape[1],
                frame='panama.npz local frame (origin and axes recovered from the first pass SICD)', reader='fastsar.io.read_cphd 0.4.1',
                reader_args=dict(troposphere=False, regrid_tol=1e9), nx=nx, ny=ny, spx=spx, spy=spy,
                e1=e1.tolist(), e2=e2.tolist(), range_km=[float(np.linalg.norm(ant, axis=1).min() / 1e3), float(np.linalg.norm(ant, axis=1).max() / 1e3)])
    np.savez(out, S=S, ant=ant, tx=tx1, rcv=rcv1, fmin=float(d2['fmin']), df=float(d2['df']), nx=nx, ny=ny, spx=spx, spy=spy,
             e1=e1, e2=e2, info=json.dumps(info))
    geo['fastsar_version'] = fastsar.__version__
    geo['date'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    geo['seconds'] = time.time() - t0
    json.dump(geo, open(gjson, 'w'), indent=1)
    print(json.dumps(geo, indent=1))


if __name__ == '__main__':
    main()
