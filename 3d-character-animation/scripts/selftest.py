"""Tries every tool on a jointed dummy: python selftest.py BLENDER_EXE WORKDIR   (needs torch for the last part; skipped without it)"""
import json, os, subprocess, sys
import numpy as np
S = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S); sys.dont_write_bytecode = True
from motion import Motion, UP, split_name, rot, unit
import check, strikes
BL, W = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs(W, exist_ok=True); p = lambda f: os.path.join(W, f); bad = 0


def ok(name, good, text=''):
    global bad; bad += not good; print(('PASS ' if good else 'FAIL ') + name + (': ' + str(text) if text != '' else ''), flush=True)


def blender(script, *a, file=None):
    r = subprocess.run([BL, '-b'] + ([file] if file else ['--factory-startup']) + ['--python', os.path.join(S, script), '--'] + list(a), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors='replace'); t = r.stdout + r.stderr
    if 'Traceback' in t: print(t[t.index('Traceback'):][:1500])
    return t


def py(script, *a):
    r = subprocess.run([sys.executable, '-B', os.path.join(S, script)] + list(a), capture_output=True, text=True, errors='replace')
    if r.returncode: print(r.stderr[-1500:])
    return r.stdout


names = {'mixamorig:LeftForeArm': ('forearm', 'L'), 'DEF-upper_arm.R': ('upperarm', 'R'), 'thigh_l': ('thigh', 'L'), 'Bip01 R Calf': ('calf', 'R'), 'footL': ('foot', 'L'), 'RightUpLeg': ('upleg', 'R'), 'Head': ('head', None), 'spine.003': ('spine003', None), 'lowerarm_r': ('lowerarm', 'R'), 'Wrist.L': ('wrist', 'L')}
ok('bone names', all(split_name(k) == v for k, v in names.items()), [k for k, v in names.items() if split_name(k) != v] or 'Mixamo, Rigify, Unreal, 3ds Max styles')
for kind in ('plain', 'mixamo'): blender('bl_testrig.py', p('dummy.blend'), kind); blender('bl_sample.py', p('rig.npz'), file=p('dummy.blend')); rig = Motion.load(p('rig.npz')); ok(f'read rig ({kind})', len(rig.role) >= 17, f'{len(rig.role)} roles, height {rig.height:.2f} m')
json.dump({'fps': 24, 'length': 104, 'do': [['jab', 20], ['cross', 31], ['front_kick', 54], ['round_kick', 82]]}, open(p('plan.json'), 'w')); py('author.py', p('rig.npz'), p('plan.json'), p('a.npz')); m = Motion.load(p('a.npz')); R = check.report(m); ok('moves from a plan', not any(r['look'] for r in R), [r['check'] + ' ' + r['text'][:90] for r in R if r['look']] or 'no fault found')
F = strikes.find(m); ok('strikes found', [(s['kind'], s['side']) for s in F] == [('punch', 'L'), ('punch', 'R'), ('kick', 'R'), ('kick', 'R')] and all(abs(s['peak'] - t) <= 1 for s, t in zip(F, (20, 31, 54, 82))), [(s['kind'], s['side'], s['peak']) for s in F])
# spoil it on purpose: every fault must be reported, and the repair must clear it
rng = np.random.default_rng(0); L, o = m.local(); r = m.role; n = len(m.D); L[:, r['chest']] = L[:, r['chest']] @ rot(UP, rng.normal(0, 4, n)); L[40, r['forearmL']] = L[40, r['forearmL']] @ rot(m.left, 45); L[:, r['head']] = rot(UP, np.full(n, 50.)) @ L[:, r['head']]; o[:, r['head']] += rng.normal(0, .02, (n, 3)); s = m.build(L, o); s.D[:, :, 0, 3] += np.linspace(0, .5, n)[:, None]; s.save(p('spoilt.npz'))
look = lambda x: {q['check'] for q in check.report(x) if q['look']}; want = {'twitch', 'shaking while quiet', 'stretch', 'head on its neck', 'sliding foot', 'strike'}; got = look(s); ok('checker sees planted faults', want <= got, 'missed ' + str(want - got) if want - got else sorted(got))
py('repair.py', p('spoilt.npz'), p('r1.npz'), '--neck', '--twitch', '--calm', '0-103:3'); py('repair.py', p('r1.npz'), p('r2.npz'), '--feet', '--gaze', 'auto'); left = look(Motion.load(p('r2.npz'))) & (want - {'shaking while quiet'}); ok('repairs clear them', not left, 'left: ' + str(left) if left else 'twitch, neck, stretch, feet, gaze')
t = blender('bl_apply.py', p('a.npz'), p('out.blend'), '--glb', p('out.glb'), file=p('dummy.blend')); blender('bl_sample.py', p('back.npz'), file=p('out.blend')); b = Motion.load(p('back.npz')); d = max(np.abs(b.pos(k) - m.pos(k)).max() for k in ('handL', 'handR', 'footL', 'footR', 'head')); ok('onto the rig and back', d < .001, f'{d * 1000:.3f} mm apart')
blender('bl_sample.py', p('glb.npz'), '--import', p('out.glb')); g = Motion.load(p('glb.npz')); k = min(len(g.D), n); d = max(np.abs(g.pos(q)[:k] - m.pos(q)[:k]).max() for q in ('handR', 'footR', 'head')); ok('.glb holds the same motion', d < .01 and len(g.D) >= n - 1, f'{d * 1000:.1f} mm apart, {len(g.D)} frames')
t = blender('bl_views.py', p('v'), '--frames', '20,31,54,82', '--az', '0,90,180,-90', '--size', '200', file=p('out.blend')); py('sheet.py', p('v'), p('sheet.png'), '--tile', '200'); ok('views and sheet', os.path.exists(p('sheet.png')), p('sheet.png') + '  <- open it')
try: import torch
except ImportError: print('SKIP lift.py: torch is not installed'); sys.exit(bad)
import lift
J = {'head': m.eyes(), 'neck': m.neck_base(), 'pelvis': (m.pos('thighL') + m.pos('thighR')) / 2}
for s in 'LR': J.update({a + s: m.pos(c + s) for a, c in dict(shoulder='uparm', elbow='forearm', wrist='hand', hip='thigh', knee='shin', ankle='foot').items()}); J['toe' + s] = m.toe(s)
ax = np.stack([m.left, m.fwd, UP]); X = np.stack([J[q] @ ax.T for q in lift.N], 1); dist = 3.5 - X[..., 1]; U = np.stack([384 + 900 * X[..., 0] / dist, 296 + 900 * (.6 - X[..., 2]) / dist], -1) + rng.normal(0, 1.5, (n, len(lift.N), 2)); yaw = m.angles(np.einsum('fij,j->fi', m.R('chest'), m.fwd))[0]; low = {s: check.sole(m, s) < .02 for s in 'LR'}; fr = {}
for i in range(n):
    q = {'yaw': float(round(yaw[i] / 10) * 10), 'near': {}, 'floor': ''.join(s for s in 'LR' if low[s][i])}
    for j, a in enumerate(lift.N):
        if a[:-1] != 'hip': q[a] = [float(v) for v in U[i, j]]
        if a != 'pelvis' and a[:-1] not in ('shoulder', 'hip'):
            c = lift.I[lift.before(a)]; dy = X[i, j, 1] - X[i, c, 1]
            if abs(dy) > .45 * np.linalg.norm(X[i, j] - X[i, c]): q['near'][a] = int(np.sign(dy))
    fr[str(i)] = q
json.dump({'width': 768, 'height': 512, 'fps': 24, 'camera': {'distance': 3.5, 'height': .6}, 'frames': fr}, open(p('marks.json'), 'w')); print(py('lift.py', p('rig.npz'), p('marks.json'), p('l.npz')).strip()); l = Motion.load(p('l.npz')); e = {q: float(np.median(np.linalg.norm((l.pos(q) - l.pos('pelvis')) - (m.pos(q) - m.pos('pelvis')), axis=1))) * 100 for q in ('head', 'handL', 'handR', 'shinL', 'shinR', 'footL', 'footR')}
F2 = [(s['kind'], s['side']) for s in strikes.find(l)]; ok('marks back to 3D', max(e.values()) < 15 and F2 == [(s['kind'], s['side']) for s in F], 'median error cm ' + ', '.join(f'{k} {v:.0f}' for k, v in e.items()) + f'; strikes {F2}'); print('ALL PASSED' if not bad else f'{bad} FAILED'); sys.exit(bad)
