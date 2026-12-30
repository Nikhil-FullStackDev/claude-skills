"""Repairs that keep the pose and remove what looks wrong. Run check.py before and after; do one kind at a time and look.
python repair.py in.npz out.npz [--twitch] [--calm 0-60:30,200-240:30] [--neck] [--feet] [--air] [--gaze auto | "145-180:-2,-13;241-246:31,-14"]
 --twitch  joints that turn one way and straight back (reading errors); tops of strikes are left alone
 --calm    smooth path for the trunk and head in these frames, strength 5 light .. 60 still; hands and feet stay where they are
 --neck    head on a neck of fixed length: only the turn of the head stays
 --feet    a carrying foot keeps its spot and does not sink
 --air     hips on one arc between take-off and landing
 --gaze    face on the target of each strike a moment before the hit (yaw + = his left, pitch + = up); the neck turns at most 60 deg"""
import argparse, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
from motion import Motion, UP, unit, wrap, smoothstep, glide, glide_rot, mid_rot, rot
import strikes, check


def hold_ends(m, old):
    """after a change of the trunk: wrists and ankles back to where they were"""
    for kind, a in (('arm', 'hand'), ('leg', 'foot')):
        for s in 'LR': R = old.R(a + s).copy(); m = m.place_limb(kind, s, old.pos(a + s), old.pole(kind, s)); m = m.set_world({a + s: R})
    return m


def twitch(m, lim=8.):
    keep = {s[k] + d for s in strikes.find(m) for k in ('peak', 'top', 'start') for d in (-1, 0, 1)}; lim *= min(1, 24 / m.fps)
    for _ in range(4):
        T = check.twitches(m); L, o = m.local()
        for r, t in T.items():
            b = m.role[r]
            for i in np.nonzero(t > lim)[0]:
                if i in keep and r != 'pelvis': continue
                L[i, b] = mid_rot(L[i:i + 1, b], mid_rot(L[i - 1:i, b], L[i + 1:i + 2, b]), .75)[0]
        m = m.build(L, o)
    return m


def calm(m, spec):
    n = len(m.D); st = np.zeros(n)
    for x in spec.split(','): r, v = x.split(':'); a, b = map(int, r.split('-')); st[(m.frames >= a) & (m.frames <= b)] = float(v)
    st = gaussian_filter1d(st, 2) + 1e-6; old = m; W = {k: glide_rot(m.R(k), st) for k in ('pelvis', 'spine', 'chest', 'neck', 'head') if k in m.role}; return hold_ends(m.set_world(W, glide(m.pos('pelvis'), st)), old)


def neck(m):
    L, o = m.local(); o[:, m.role['head']] = 0
    if 'neck' in m.role: o[:, m.role['neck']] = 0
    return m.build(L, o)


def feet(m):
    n = len(m.D)
    for s in 'LR':
        toe = m.toe(s); d = np.zeros((n, 3)); w = np.zeros(n)
        for a, b in check.contacts(m, s, .02):
            spot = np.median(toe[a:b + 1], axis=0); e = 3
            for i in range(max(0, a - e), min(n, b + e + 1)):
                k = smoothstep(1 - max(a - i, i - b, 0) / (e + 1)); 
                if k > w[i]: w[i] = k; d[i, :2] = (spot[:2] - toe[min(max(i, a), b), :2]) * k
        sink = np.maximum(0, -check.sole(m, s)); d[:, 2] = sink; R = m.R('foot' + s).copy(); m = m.place_limb('leg', s, m.pos('foot' + s) + d, m.pole('leg', s)); m = m.set_world({'foot' + s: R})
    return m


def air(m):
    low = np.minimum(check.sole(m, 'L'), check.sole(m, 'R')) > .02 * m.height; z = m.pos('pelvis')[:, 2].copy(); i = 0; n = len(z); new = z.copy()
    while i < n:
        if low[i]:
            j = i
            while j + 1 < n and low[j + 1]: j += 1
            if j - i >= 2:
                a, b = max(0, i - 1), min(n - 1, j + 1); t = np.linspace(-1, 1, b - a + 1); line = np.interp(t, [-1, 1], [z[a], z[b]]); q = 1 - t * t; h = max(0., float((z[a:b + 1] - line) @ q / (q @ q))); new[a:b + 1] = line + h * q
            i = j
        i += 1
    D = m.D.copy(); D[:, :, 2, 3] += (new - z)[:, None]; return m.copy(D)


def gaze(m, spec):
    n = len(m.D); Rh = m.R('head').copy(); f = m.face(); y0, p0 = m.angles(f); y0 = np.degrees(np.unwrap(np.radians(y0))); yc = m.angles(np.einsum('fij,j->fi', m.R('chest'), m.fwd))[0]; A = []
    if spec == 'auto':
        for s in strikes.find(m):
            if A and s['peak'] - A[-1][1] < 14 and abs(wrap(s['yaw'] - A[-1][2])) < 14 and A[-1][4] == s['kind']: A[-1][1] = s['peak'] + 1; continue      # one opponent: a series shares its target
            A.append([max(0, s['peak'] - (3 if s['kind'] == 'punch' else 2)), min(n - 1, s['peak'] + 1), s['yaw'], s['pitch'], s['kind']])
    else:
        for x in spec.split(';'): r, v = x.split(':'); a, b = map(int, r.split('-')); A.append([int(np.searchsorted(m.frames, a)), int(np.searchsorted(m.frames, b)), *map(float, v.split(',')), ''])
    dy, dp = np.zeros(n), np.zeros(n); i = np.arange(n)
    for a, b, y, p, _ in A:
        w = smoothstep(np.minimum((i - a) / 5 + 1, (b - i) / 7 + 1)); y = yc + np.clip(wrap(y - yc), -60, 60); dy += (wrap(y - y0) - dy) * w; dp += (p - p0 - dp) * w
    dy = gaussian_filter1d(dy, .7); dp = gaussian_filter1d(dp, .7); R1 = rot(UP, dy) @ Rh; lat = unit(np.cross(UP, np.einsum('fij,j->fi', R1, m.fwd))); R2 = rot(lat, -dp) @ R1; W = {'head': R2}
    if 'neck' in m.role: W['neck'] = mid_rot(m.R('chest'), R2)
    return m.set_world(W)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); [ap.add_argument('--' + k, action='store_true') for k in ('twitch', 'neck', 'feet', 'air')]; ap.add_argument('--calm'); ap.add_argument('--gaze'); a = ap.parse_args(); m = Motion.load(a.src)
    if a.twitch: m = twitch(m)
    if a.calm: m = calm(m, a.calm)
    if a.neck: m = neck(m)
    if a.air: m = air(m)
    if a.feet: m = feet(m)
    if a.gaze: m = gaze(m, a.gaze)
    m.save(a.dst); print('WROTE', a.dst)
