"""Everything a viewer calls "shaking", "robotic" or "impossible", as numbers with frame lists.
python check.py motion.npz [--frames 60,360] [--json out.json]
LOOK = open these frames from several sides (bl_views.py); a line is a hint, not a verdict. OK = nothing over the limit."""
import argparse, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
from motion import Motion, unit, runs, wrap
import strikes

PAIRS = [('pelvis', None), ('chest', 'pelvis'), ('head', 'chest')] + [(a + s, b + (s if b not in ('chest', 'pelvis') else '')) for s in 'LR' for a, b in
         (('uparm', 'chest'), ('forearm', 'uparm'), ('hand', 'forearm'), ('thigh', 'pelvis'), ('shin', 'thigh'), ('foot', 'shin'))]


def turn_speed(m, a, b):
    R = m.R(a) if b is None else np.einsum('fji,fjk->fik', m.R(b), m.R(a)); return np.degrees(Ro.from_matrix(np.einsum('fji,fjk->fik', R[:-1], R[1:])).as_rotvec())


def twitches(m):
    """per role: size (deg) of a turn that goes one way and straight back in the next frame"""
    o = {}
    for a, b in PAIRS:
        w = turn_speed(m, a, b); n = np.linalg.norm(w, axis=1); c = -(w[1:] * w[:-1]).sum(1) / np.maximum(n[1:] * n[:-1], 1e-6); o[a] = np.r_[0, np.minimum(n[1:], n[:-1]) * np.clip(c, 0, 1), 0]
    return o


def quiet(m):
    """frames in which the whole body moves slowly, trembling not counted (it would hide itself)"""
    v = np.max([np.linalg.norm(np.diff(gaussian_filter1d(m.pos(r), m.fps / 12, axis=0), axis=0), axis=1) for r in ('pelvis', 'head', 'handL', 'handR', 'footL', 'footR')], 0) * m.fps / m.height; v = np.r_[v[:1], v]; k = max(1, int(m.fps / 6)); p = np.pad(v, k, 'edge')
    return np.array([np.median(p[i:i + 2 * k + 1]) for i in range(len(v))]) < .35


def sole(m, s): return np.minimum(m.toe(s)[:, 2] - m.rest_toe(s)[2], m.pos('foot' + s)[:, 2] - m.head[m.role['foot' + s]][2])


def contacts(m, s, lim=.012):
    """runs (first, last index) in which the foot carries: low and not lifting"""
    c = sole(m, s) < lim * m.height; o = []; i = 0
    while i < len(c):
        if c[i]:
            j = i
            while j + 1 < len(c) and c[j + 1]: j += 1
            if j - i >= 2: o.append((i, j))
            i = j
        i += 1
    return o


def sticks(m):
    H = m.height; S = {}
    for s in 'LR':
        a, b, c = m.pos('uparm' + s), m.pos('forearm' + s), m.pos('hand' + s); S['uparm' + s] = (a * .7 + b * .3, b, .024 * H); S['forearm' + s] = (b, c, .019 * H); S['hand' + s] = (c, m.grip(s), .02 * H)
        a, b, c = m.pos('thigh' + s), m.pos('shin' + s), m.pos('foot' + s); S['thigh' + s] = (a * .55 + b * .45, b, .036 * H); S['shin' + s] = (b, c, .025 * H); S['foot' + s] = (c, m.toe(s), .02 * H)
    S['trunk'] = (m.pos('pelvis'), m.pos('chest') * .6 + m.neck_base() * .4, .056 * H); e = m.eyes(); S['head'] = (e - m.face() * .03 * H, e - m.face() * .03 * H + .001, .046 * H); return S


def through(m, eps=.008):
    S = sticks(m); N = list(S); t = np.linspace(0, 1, 11); P = {k: a[:, None] + (b - a)[:, None] * t[:, None] for k, (a, b, _) in S.items()}; near = [{'uparm', 'forearm'}, {'forearm', 'hand'}, {'uparm', 'hand'}, {'thigh', 'shin'}, {'shin', 'foot'}, {'thigh', 'foot'}]; o = []
    for i, a in enumerate(N):
        for b in N[i + 1:]:
            fa, fb = a.rstrip('LR'), b.rstrip('LR')
            if (a[-1] == b[-1] and {fa, fb} in near) or {fa, fb} in ({'trunk', 'uparm'}, {'trunk', 'thigh'}, {'trunk', 'head'}) or fa == fb == 'thigh': continue
            d = S[a][2] + S[b][2] - np.linalg.norm(P[a][:, :, None] - P[b][:, None], axis=-1).min((1, 2)); f = np.nonzero(d > eps * m.height)[0]
            if len(f): o.append((a, b, float(d.max()), f))
    return o


def report(m):
    F, H, k = m.frames, m.height, m.fps / 24; R = []; cm = lambda v: round(float(v) * 100, 1); add = lambda name, bad, text, fr=(): R.append(dict(check=name, look=bool(bad), text=text, frames=[int(F[i]) for i in fr])); S = strikes.find(m); keep = {s['peak'] + d for s in S for d in (-1, 0, 1)} | {s['top'] + d for s in S for d in (-1, 0, 1)} | {s['start'] + d for s in S for d in (-1, 0, 1)}
    # 1 movement that is not smooth
    T = twitches(m); bad = [(round(float(t[i]), 1), r, i) for r, t in T.items() for i in np.nonzero(t > 12 * min(1, 1 / k))[0] if not (i in keep and r != 'pelvis')]; bad.sort(reverse=True)
    add('twitch', bad, 'joints that turn and go straight back: ' + (', '.join(f'{F[i]} {r} {d:.0f} deg' for d, r, i in bad[:10]) or 'none'), [i for _, _, i in bad])
    q = quiet(m); w = {r: float(t[q].sum()) for r, t in T.items()}; sh = {r: round(v, 1) for r, v in w.items() if v > max(3, .06 * q.sum())}; add('shaking while quiet', sh, f'{int(q.sum())} quiet frames; back-and-forth sum in deg: ' + (str(sh) if sh else 'nothing notable'))
    sp = [(float(n), a, i + 1) for a, b in PAIRS for i, n in enumerate(np.linalg.norm(turn_speed(m, a, b), axis=1)) if n > 75 / k]; sp.sort(reverse=True); add('spin', sp, 'turn over 75 deg in one frame (24 fps): ' + (', '.join(f'{F[i]} {a} {d:.0f}' for d, a, i in sp[:8]) or 'none'), [i for *_, i in sp])
    # 2 a body that could exist
    out = []; rel = lambda a, b: np.einsum('fji,fjk->fik', m.R(b), m.R(a)); ang = lambda Q: np.degrees(Ro.from_matrix(Q).magnitude()); lim = lambda name, v, mx: out.append((name, float(v.max()), np.nonzero(v > mx)[0], mx))
    for s in 'LR':
        for name, kind, mx in (('elbow', 'arm', 152), ('knee', 'leg', 155)):
            a, b, c = [m.pos(x + s) for x in (('uparm', 'forearm', 'hand') if kind == 'arm' else ('thigh', 'shin', 'foot'))]; bend = np.degrees(np.arccos(np.clip((unit(b - a) * unit(c - b)).sum(1), -1, 1))); lim(name + s, bend, mx)
            if kind == 'leg': n1, n2 = np.cross(unit(b - a), unit(c - b)), np.cross(unit(c - b), unit(m.toe(s) - c)); lim('knee' + s + ' bends the wrong way', np.where(bend > 25, np.degrees(np.arcsin(np.clip((unit(n1) * unit(n2)).sum(1), -1, 1))), -90), 35)
        lim('ankle' + s, ang(rel('foot' + s, 'shin' + s)), 68); lim('wrist' + s, ang(rel('hand' + s, 'forearm' + s)), 80)
        d = np.einsum('fji,fj->fi', m.R('pelvis'), unit(m.pos('shin' + s) - m.pos('thigh' + s))); fl = np.degrees(np.arctan2(d @ m.fwd, -d[:, 2])); fl = np.where(fl < -120, fl + 360, fl); side = np.degrees(np.arcsin(np.clip(d @ (m.left if s == 'L' else -m.left), -1, 1))); lim('hip' + s + ' forward', np.where(np.abs(side) < 45, fl, 0), 132); lim('hip' + s + ' backward', np.where(np.abs(side) < 45, -fl, 0), 40); lim('hip' + s + ' across', -side, 45)
    lim('neck', ang(rel('head', 'chest')), 68); lim('waist', ang(rel('chest', 'pelvis')), 60); bad = [o for o in out if len(o[2])]
    add('joint range', bad, '; '.join(f'{n} up to {v:.0f} deg (limit {mx}) at {runs(F[f])}' for n, v, f, mx in bad) or 'all joints inside human limits', sorted({i for o in bad for i in o[2]}))
    L, o = m.local(); st = np.abs(np.linalg.norm(np.diff(o, axis=0), axis=2)); ids = {i: r for r, i in m.role.items() if i != m.role['pelvis'] and m.parent[i] >= 0}; st = [(float(np.ptp(o[:, i], axis=0).max()), r) for i, r in ids.items()]; st = [(cm(d), r) for d, r in st if d > .006 * H]; add('stretch', st, 'joints that slide out of their socket, cm: ' + (str(sorted(st, reverse=True)[:6]) if st else 'none'))
    hit = through(m); add('limb through limb', hit, '; '.join(f'{a}-{b} {cm(d)} cm at {runs(F[f])}' for a, b, d, f in sorted(hit, key=lambda v: -v[2])[:8]) or 'none', sorted({i for h in hit for i in h[3]}))
    h = np.einsum('fji,fj->fi', m.R('chest'), m.pos('head') - m.neck_base()); r = np.ptp(h, axis=0); ln = np.ptp(np.linalg.norm(m.pos('head') - m.neck_base(), axis=1)); add('head on its neck', ln > .006 * H, f'neck length changes by {cm(ln)} cm; head joint wanders {cm(r.max())} cm against the chest')
    # 3 ground and air
    low = np.minimum(sole(m, 'L'), sole(m, 'R')); f = np.nonzero(low < -.012 * H)[0]; add('through the floor', len(f), f'deepest {cm(-low.min())} cm at {F[low.argmin()]}; frames {runs(F[f])}' if len(f) else 'feet stay above the floor', f)
    sl = []
    for s in 'LR':
        for a, b in contacts(m, s): p = m.toe(s)[a:b + 1, :2]; d = np.linalg.norm(p - np.median(p[1:-1] if len(p) > 4 else p, axis=0), axis=1); d = d[1:-1] if len(d) > 4 else d; sl += [(cm(d.max()), 'foot' + s, int(F[a]), int(F[b]))] if d.max() > .02 * H else []
    add('sliding foot', sl, 'ball of a foot moves while it touches the floor (slide, or a step that is not lifted), cm: ' + (', '.join(f'{n} {a}-{b}: {d}' for d, n, a, b in sorted(sl, reverse=True)[:8]) if sl else 'none'))
    air = low > .02 * H; i = 0; txt, bad = [], []; z = m.pos('pelvis')[:, 2]
    while i < len(air):
        if air[i]:
            j = i
            while j + 1 < len(air) and air[j + 1]: j += 1
            if j - i >= 2:
                a, b = max(0, i - 1), min(len(air) - 1, j + 1); d = np.diff(z[a:b + 1]); sg = np.sign(np.where(np.abs(d) < .002 * H, 0, d)); sg = sg[sg != 0]; bob = int((np.diff(sg) > 0).sum()); t = (b - a) / m.fps; txt.append(f'{F[i]}-{F[j]}: hips rise {cm(z[a:b + 1].max() - max(z[a], z[b]))} cm, a free jump of {t:.2f} s needs about {9.81 * t * t / 8 * 100:.0f}' + (', and they fall and rise again' if bob else '')); bad += [i] if bob else []
            i = j
        i += 1
    add('in the air', bad, '; '.join(txt) or 'never off the ground', bad)
    # 4 strikes
    for s in S:
        p, a, e = s['peak'], s['start'], s['end']; x, y = strikes.gaze_off(m, s); t = [f"{s['kind']} {s['side']} hits at {F[p]} (from {F[a]}, back at {F[e]})"]; fault = []
        if s['kind'] == 'punch':
            sh, el, ha = [m.pos(b + s['side']) for b in ('uparm', 'forearm', 'hand')]; d = unit(s['target'] - sh[p]); load = min(float((el[i] - sh[i]) @ d) for i in range(max(0, a - int(3 * k)), p)); t.append(f'elbow loaded {cm(-load)} cm behind the shoulder'); fault += ['no wind-up'] if load > -.02 * H else []; reach = np.linalg.norm(ha[p] - sh[p]) / m.armlen; t.append(f'reach {reach:.0%}'); fault += ['returns slowly'] if e - p > 14 * k else []
            yw = m.angles(np.einsum('fij,j->fi', m.R('chest'), m.fwd))[0]; tw = abs(float(wrap(yw[p] - yw[max(0, a - 1)]))); t.append(f'chest turns {tw:.0f} deg'); fault += ['arm only, trunk still'] if tw < 8 else []
        else:
            q, kn, an = [m.pos(b + s['side']) for b in ('thigh', 'shin', 'foot')]; bend = np.degrees(np.arccos(np.clip((unit(kn - q) * unit(an - kn)).sum(1), -1, 1))); fold = float(bend[max(0, a - int(4 * k)):p + 1].max()); t.append(f'heel folds {fold:.0f} deg'); reach = float(np.linalg.norm(an - q, axis=1)[max(0, p - 2):p + 3].max() / m.leglen); t.append(f'reach {reach:.0%}'); fault += ['leg lifts straight, not knee first'] if fold < 70 else []; fault += ['leg stays bent'] if reach < .88 else []; z = an[a:e + 1, 2]; i0 = int(z.argmax()); wrong = float(np.clip(-np.diff(z[:i0 + 1]), 0, None).sum() + np.clip(np.diff(z[i0:]), 0, None).sum()); t.append(f'height {cm(z.max() - m.floor)} cm'); fault += [f'rises and falls more than once ({cm(wrong)} cm)'] if wrong > .012 * H else []
        t.append(f'face {x:.0f} deg beside, {abs(y):.0f} {"above" if y > 0 else "below"} the target'); fault += ['not looking at the target'] if x > 20 or abs(y) > 28 else []; add('strike', fault, ', '.join(t) + (' -> ' + ', '.join(fault) if fault else ''), [p] if fault else [])
    if not S: add('strike', False, 'no punch or kick found')
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--frames'); ap.add_argument('--json'); a = ap.parse_args(); m = Motion.load(a.npz)
    if a.frames: x, y = map(int, a.frames.split(',')); g = (m.frames >= x) & (m.frames <= y); m = Motion(m.bones, m.parent, m.head, m.tail, m.D[g], m.fps, m.frames[g], m.role, m.floor, m.height)
    if len(m.D) < 8: sys.exit(f'Only {len(m.D)} frame(s): this file holds a pose, not a motion.')
    print(f'{len(m.D)} frames at {m.fps:g} fps, body {m.height:.2f} m. Bones: ' + ', '.join(f'{r}={m.bones[i]}' for r, i in list(m.role.items()) if r in ('pelvis', 'chest', 'head', 'handL', 'footL')))
    R = report(m)
    for r in R: print(('LOOK ' if r['look'] else 'OK   ') + r['check'] + ': ' + r['text'])
    print(f"{sum(r['look'] for r in R)} of {len(R)} lines to look at")
    if a.json: json.dump(R, open(a.json, 'w'), indent=1)
