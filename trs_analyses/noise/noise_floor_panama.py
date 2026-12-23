#!/usr/bin/env python3
"""Thermal noise, part 2: Panama's thermal noise in the units of the float64 reference image, from the
metadata (PNRef / BNRef carried through the reference's own processing) and from the data (the phase history's
range-Doppler map and the darkest blocks of the reference image).

Noise in the reference. form.py `ref` windows the phase history S [P, K] with Taylor windows (nbar 4, 35 dB,
norm=False, cast to float32) along pulses (wp) and samples (wk), forms profiles with scipy's ifft (1/nfft) at
nfft = 2^ceil(log2(16 K)) (16 times oversampled; the paper's reference), interpolates them linearly and sums over
pulses. Noise of power PN per delay sample inside the receive band (PN = PNRef / BNRef) then has the power
    N_ref = PN sum(wp^2) sum(wk^2) / nfft^2 * kappa
in every pixel, kappa = 2/3 + Re(rho)/3 the mean loss of linear interpolation between profile samples whose noise
correlation is rho = sum(wk^2 exp(2 pi j k / nfft)) / sum(wk^2).

From the data. (a) The phase history: unitary transforms over samples and over blocks of 1024 pulses give a
range-Doppler power map per sample; its least coarse cell inside the receive band bounds PN from above (clutter
fills the whole Doppler band of this spotlight, so this is a bound, not a measurement). (b) The reference image:
the darkest 64 x 64 and 16 x 16 pixel blocks (calm water) bound N_ref from above.

Writes results/trs_analyses/noise/noise_floor_panama.json and a small npz of the 64-block mean powers (for the figure).

    FASTSAR_SRC=<clone at v0.4.1> python -I trs_analyses/noise/noise_floor_panama.py
"""
import datetime
import json
import os
import sys

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np                                                       # noqa: E402
from scipy.signal.windows import taylor                                  # noqa: E402
import fastsar                                                           # noqa: E402

DATA = os.path.expandvars('$DATA')
REPO = os.path.expandvars('$STUDY')
OUTD = f'{REPO}/results/trs_analyses/noise'
META = json.load(open(f'{OUTD}/noise_metadata.json'))
REF = f'{DATA}/bp_numba_fp64.npy'
OVERSAMPLE = 16


def db(x):
    return float(10 * np.log10(x))


def main():
    pan = META['collections']['panama']
    PN = pan['nesz_from_cphd']['noise_per_sample']
    PNRef = pan['cphd']['PNRef']
    out = dict(_meta=dict(script='trs_analyses/noise/noise_floor_panama.py', fastsar=fastsar.__version__, device='CPU (workstation)',
                          date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                          reference=REF, reference_former='form.py ref: Taylor nbar 4 sll 35 (norm False) on pulses and samples, '
                          f'{OVERSAMPLE}x oversampled profiles (scipy ifft, 1/nfft), linear interpolation, float64'))
    # ------------------------------------------------------------------ the phase history
    d = np.load(f'{DATA}/panama.npz')
    S = d['S']
    P, K = S.shape
    ms = 0.0
    prof = np.zeros(K)
    for i in range(0, P, 512):
        x = S[i:i + 512].astype(np.complex128)
        ms += float((np.abs(x) ** 2).sum())
        prof += (np.abs(np.fft.ifft(x, axis=1, norm='ortho')) ** 2).sum(0)
    ms /= P * K
    prof /= P
    prof = np.fft.fftshift(prof)
    inband = prof > 1e-3 * np.median(prof)
    NB = 1024
    starts = np.linspace(0, P - NB, 14).astype(int)
    rd = np.zeros((NB, K))
    for s in starts:
        x = np.fft.fft(np.fft.ifft(S[s:s + NB].astype(np.complex128), axis=1, norm='ortho'), axis=0, norm='ortho')
        rd += np.abs(x) ** 2
    rd = np.fft.fftshift(rd / len(starts))
    del S
    band = np.nonzero(inband)[0]
    lo, hi = band[0] + 64, band[-1] - 64                       # keep clear of the band edges
    cells = {}
    for cd, cr in ((32, 256), (16, 64), (8, 32)):
        sub = rd[:, lo:hi]
        m = sub[:NB // cd * cd, :(sub.shape[1] // cr) * cr].reshape(NB // cd, cd, -1, cr).mean((1, 3))
        cells[f'{cd}x{cr}'] = dict(min_db=db(m.min()), p1_db=db(np.percentile(m, 1)), median_db=db(np.median(m)),
                                   min_over_PN_db=db(m.min() / PN))
    out['phase_history'] = dict(pulses=P, samples=K, mean_power_per_sample=ms, mean_power_per_sample_db=db(ms),
                                PNRef=PNRef, PNRef_over_mean_db=db(PNRef / ms), PN=PN, PN_db=db(PN),
                                inband_fraction=float(inband.mean()), BNRef=pan['cphd']['BNRef'],
                                inband_mean_db=db(prof[inband].mean()),
                                range_doppler=dict(blocks=len(starts), pulses_per_block=NB, cells=cells,
                                                   note='cells are Doppler bins x delay bins of the unitary range-Doppler map, '
                                                        'inside the receive band; clutter fills the Doppler band, so the least '
                                                        'cell bounds the noise per sample from above'))
    # ------------------------------------------------------------------ the noise in reference units
    wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    nfft = 1 << int(np.ceil(np.log2(OVERSAMPLE * K)))
    h = K // 2
    kk = np.concatenate([np.arange(K - h), np.arange(-h, 0)])   # the profile's frequency index of each sample (cpu_ref.range_compress)
    wk_ordered = np.concatenate([wk[h:], wk[:h]])
    rho = np.sum(wk_ordered ** 2 * np.exp(2j * np.pi * kk / nfft)) / np.sum(wk ** 2)
    kappa = 2.0 / 3.0 + rho.real / 3.0
    G = float(np.sum(wp ** 2) * np.sum(wk ** 2) / nfft ** 2 * kappa)
    N_ref = PN * G
    out['noise_in_reference_units'] = dict(nfft=nfft, sum_wp2=float(np.sum(wp ** 2)), sum_wk2=float(np.sum(wk ** 2)), rho=float(rho.real),
                                           kappa=float(kappa), gain_per_unit_noise=G, N_ref=N_ref, N_ref_db=db(N_ref),
                                           N_ref_if_nfft_halved_db=db(N_ref * 4))
    # ------------------------------------------------------------------ the reference image
    ref = np.load(REF, mmap_mode='r')
    nx, ny = ref.shape
    pw = np.empty((nx, ny), np.float32)
    e = 0.0
    for i in range(0, nx, 512):
        p = np.abs(np.asarray(ref[i:i + 512])) ** 2
        e += float(p.sum())
        pw[i:i + 512] = p
    mean = e / (nx * ny)
    med = float(np.median(pw))
    top1 = float(np.percentile(pw, 99))
    res = {}
    blockmaps = {}
    for B in (64, 16):
        mx, my = nx // B, ny // B
        bm = pw[:mx * B, :my * B].reshape(mx, B, my, B).astype(np.float64).mean((1, 3))
        blockmaps[B] = bm
        rel_mean = 10 * np.log10(bm / mean)
        rel_n = 10 * np.log10(bm / N_ref)
        k = np.argsort(bm.ravel())[:10]
        res[f'blocks{B}'] = dict(count=int(bm.size),
                                 rel_mean_db={q: float(np.percentile(rel_mean, v)) for q, v in (('min', 0), ('p0_1', 0.1), ('p1', 1), ('p5', 5), ('p50', 50))},
                                 rel_noise_db={q: float(np.percentile(rel_n, v)) for q, v in (('min', 0), ('p0_1', 0.1), ('p1', 1), ('p5', 5), ('p50', 50))},
                                 darkest=[dict(i0=int(j // my) * B, j0=int(j % my) * B, rel_noise_db=float(rel_n.ravel()[j])) for j in k],
                                 fraction_within_3db_of_noise=float((rel_n < 3).mean()), fraction_within_1db_of_noise=float((rel_n < 1).mean()))
    out['reference_image'] = dict(shape=[nx, ny], mean_power=mean, mean_power_db=db(mean), median_power_db=db(med), top1_threshold_db=db(top1),
                                  noise_rel_mean_db=db(N_ref / mean), noise_rel_median_db=db(N_ref / med),
                                  fraction_pixels_below_noise=float((pw < N_ref).mean()), **res)
    np.savez_compressed(f'{OUTD}/panama_blocks64.npz', block_mean=blockmaps[64].astype(np.float32), N_ref=N_ref, mean=mean, B=64)
    json.dump(out, open(f'{OUTD}/noise_floor_panama.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != '_meta'}, indent=1)[:6000])


if __name__ == '__main__':
    main()
