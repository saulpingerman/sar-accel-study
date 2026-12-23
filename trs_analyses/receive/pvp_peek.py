"""Print the per-vector parameters that bear on the receive model of one CPHD file (read with FastSAR's reader):
transmit and receive positions, velocities and times, the receive-position check against Tx + TxVel (RcvTime - TxTime),
and the signal-model micro parameters aFDOP, aFRR1, aFRR2.
    python -I pvp_peek.py <cphd>"""
import os, sys
sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from fastsar._cphdxml import open_cphd

C = 299792458.0
r = open_cphd(sys.argv[1])
m = r.cphd_meta
print('version', r.cphd_version, 'SGN', m.Global.SGN, 'domain', m.Global.DomainType)
pv = r.read_pvp_array(0)
print('fields', pv.dtype.names)
P = len(pv)
tx, rcv, srp = pv['TxPos'], pv['RcvPos'], pv['SRPPos']
txv, rcvv = pv['TxVel'], pv['RcvVel']
ttx, trc = pv['TxTime'], pv['RcvTime']
print('P', P, 'PRF', 1 / np.median(np.diff(ttx)), 'duration', ttx[-1] - ttx[0])
print('SRP moves (m):', np.linalg.norm(srp - srp[0], axis=1).max())
tau = trc - ttx
print('two-way delay SRP (s)', tau.min(), tau.max())
pred = tx + txv * tau[:, None]
d = np.linalg.norm(rcv - pred, axis=1)
print('|RcvPos - (TxPos + TxVel tau)| max, median (m)', d.max(), np.median(d))
print('|RcvPos - TxPos| (m)', np.linalg.norm(rcv - tx, axis=1).min(), np.linalg.norm(rcv - tx, axis=1).max())
rtx, rrc = np.linalg.norm(tx - srp, axis=1), np.linalg.norm(rcv - srp, axis=1)
print('c tau - (Rtx + Rrcv) (m): max abs', np.abs(C * tau - (rtx + rrc)).max(), 'median', np.median(C * tau - (rtx + rrc)))
rdt = np.einsum('ij,ij->i', txv, tx - srp) / rtx
rdr = np.einsum('ij,ij->i', rcvv, rcv - srp) / rrc
print('Rdot_tx (m/s) first/mid/last', rdt[0], rdt[P // 2], rdt[-1])
print('Rdot_rcv (m/s) first/mid/last', rdr[0], rdr[P // 2], rdr[-1])
for n in ('aFDOP', 'aFRR1', 'aFRR2', 'FX1', 'FX2', 'SC0', 'SCSS', 'TDTropoSRP'):
    if n in pv.dtype.names:
        a = pv[n]
        print(n, 'first/mid/last', a[0], a[P // 2], a[-1], 'min/max', a.min(), a.max())
ra = 0.5 * (rdt + rdr)
if 'aFDOP' in pv.dtype.names:
    print('aFDOP vs -2 Rdot_avg/c: max abs diff', np.abs(pv['aFDOP'] + 2 * ra / C).max(), ' ratio mid', pv['aFDOP'][P // 2] / (-2 * ra[P // 2] / C))
