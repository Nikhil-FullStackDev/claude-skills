"""Finds punches and kicks in a motion. Used by check.py and repair.py."""
import numpy as np
from motion import unit, wrap


def find(m):
    """An arm that only swings while he kicks, or trails behind him, is left out. -> list of dicts: kind, side, start, peak, end (indices), target (3,), yaw, pitch from the eyes"""
    k = m.fps / 24; W = int(round(9 * k)); H = m.height; out = []; n = len(m.D)
    for side in 'LR':
        for kind in ('punch', 'kick'):
            root, end, full = (m.pos('uparm' + side), m.pos('hand' + side), m.armlen) if kind == 'punch' else (m.pos('thigh' + side), m.pos('foot' + side), m.leglen)
            v = end - root; ext = np.linalg.norm(v, axis=1) / full; sp = np.r_[0, np.linalg.norm(np.diff(v, axis=0), axis=1)] * m.fps / H; up = end[:, 2] - m.floor; score = ext if kind == 'punch' else up / H
            for i in range(1, n - 1):
                a, b = max(0, i - W), min(n, i + W + 1); near = slice(max(0, i - int(4 * k)), min(n, i + int(4 * k) + 1))
                if score[i] < score[near].max() - 1e-9 or (i > 0 and score[i - 1] == score[i]): continue
                pre = ext[a:i + 1]
                if kind == 'punch': ok = ext[i] > .84 and pre.min() < .72 and sp[a:i + 1].max() > 1.3 and unit(v[i])[2] > -.6
                else: ok = up[i] > .30 * H and ext[max(0, i - 2):i + 3].max() > .7 and sp[a:i + 1].max() > 1.3
                if not ok: continue
                p = i if kind == 'punch' else max(0, i - 2) + int(np.argmax(ext[max(0, i - 2):i + 3]))
                s0 = a + int(np.argmin(pre)) if kind == 'punch' else i - next((j for j in range(1, i + 1) if up[i - j] < .1 * H), i)
                e = i + next((j for j in range(1, n - i) if (ext[i + j] < .75 if kind == 'punch' else up[i + j] < .1 * H)), n - 1 - i)
                T = end[p] + unit(v[p]) * H * (.3 if kind == 'punch' else .08); y, q = m.angles(T - m.eyes()[p]); out.append(dict(kind=kind, side=side, start=int(s0), peak=int(p), top=int(i), end=int(e), target=T, yaw=float(y), pitch=float(q)))
    kicks = [s for s in out if s['kind'] == 'kick']; ahead = np.einsum('fij,j->fi', m.R('chest'), m.fwd)
    out = [s for s in out if s['kind'] == 'kick' or not any(q['start'] - 2 <= s['peak'] <= q['end'] + 2 for q in kicks) and unit(s['target'] - m.pos('uparm' + s['side'])[s['peak']]) @ unit(ahead[s['peak']]) > .25]
    return sorted(out, key=lambda s: s['peak'])


def gaze_off(m, s):
    f = m.face()[s['peak']]; y, p = m.angles(f); return abs(float(wrap(y - s['yaw']))), float(p - s['pitch'])
