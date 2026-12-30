"""Make a fight or gesture animation from a short plan, for any rig.
python author.py rig.npz plan.json out.npz       (rig.npz = the rest pose from bl_sample.py)

plan.json: {"fps": 24, "length": 110, "do": [["jab", 14], ["cross", 24], ["front_kick", 44]], "keys": {"gaze": [[0, [0, -5]]]}}
"do": move and the frame of the HIT. Moves: jab, cross, front_kick, round_kick, palm. "keys" adds or overrides single channels.

Channels (stage axes: forward = where he faces at rest, left, up; + yaw turns to his left; + lean bends forward):
 pelvis.at [f,l,u] in leg lengths from the rest place | pelvis.yaw, pelvis.lean | chest.yaw (against the stage), chest.lean, chest.side
 handL.at / handR.at [f,l,u] in arm lengths from the shoulder | elbowL / elbowR [f,l,u] direction in which the elbow points | palmL / palmR direction out of the palm
 footL.at / footR.at [f,l,u] in leg lengths from the rest place, u 0 = on the floor | footL.yaw, footL.pitch (+ = toes down) on the floor, footL.point (toes away from the shin) in the air | kneeL / kneeR direction | gaze [yaw, pitch]
Between keys every channel runs without overshoot (PCHIP). Leave 2-4 frames for a strike, 5-8 for its return, and let hips lead the fist by a frame."""
import json, os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
from motion import Motion, UP, rot, unit, frame, two_bone, mid_rot, wrap

# left foot and left hand lead, as a right-hander stands
GUARD = {'pelvis.at': [-.02, 0, -.09], 'pelvis.yaw': -30, 'pelvis.lean': 4, 'chest.yaw': -34, 'chest.lean': 9, 'chest.side': 0, 'handL.at': [.50, -.02, .02], 'handR.at': [.50, .10, -.02], 'elbowL': [.1, .25, -1], 'elbowR': [.1, -.3, -1],
         'palmL': [-.3, -1, 0], 'palmR': [-.3, 1, 0], 'footL.at': [.30, .03, 0], 'footR.at': [-.32, -.05, 0], 'footL.yaw': -12, 'footR.yaw': -52, 'footL.pitch': 0, 'footR.pitch': 8, 'footL.point': 20, 'footR.point': 20, 'kneeL': [1, 0, .1], 'kneeR': [.8, -.6, .1], 'gaze': [0, -4]}


def moves(name, t, s):
    """keys (channel, frame, value) of one strike that lands on frame t; s = fps/24"""
    G = GUARD; K = lambda ch, *kv: [(ch, t + d * s, v) for d, v in kv]
    if name == 'jab':
        return K('handL.at', (-7, G['handL.at']), (-4, [.20, .14, -.24]), (0, [.985, -.10, .06]), (1, [.98, -.10, .06]), (6, G['handL.at'])) + K('elbowL', (-7, G['elbowL']), (-4, [-.7, .5, -.5]), (0, [0, .5, -1]), (6, G['elbowL'])) + K('palmL', (-7, G['palmL']), (0, [0, 0, -1]), (6, G['palmL'])) \
            + K('chest.yaw', (-7, G['chest.yaw']), (-4, -20), (-1, -52), (1, -52), (7, G['chest.yaw'])) + K('pelvis.yaw', (-7, G['pelvis.yaw']), (-2, -40), (0, -41), (7, G['pelvis.yaw'])) + K('pelvis.at', (-7, G['pelvis.at']), (0, [.05, 0, -.10]), (7, G['pelvis.at'])) + K('handR.at', (-7, G['handR.at']), (0, [.46, .12, .04]), (6, G['handR.at']))
    if name in ('cross', 'palm'):
        out = K('palmR', (-8, G['palmR']), (0, [0, 0, -1] if name == 'cross' else [1, 0, .15]), (8, G['palmR']))
        return out + K('handR.at', (-8, G['handR.at']), (-4, [.16, -.10, -.22]), (-1, [.72, .10, .02]), (0, [.985, .12, .06]), (1, [.98, .12, .06]), (4, [.60, .12, 0]), (8, G['handR.at'])) + K('elbowR', (-8, G['elbowR']), (-4, [-1, -.35, -.1]), (0, [0, -.5, -1]), (8, G['elbowR'])) \
            + K('chest.yaw', (-8, G['chest.yaw']), (-4, -50), (-1, 12), (0, 24), (2, 22), (9, G['chest.yaw'])) + K('chest.lean', (-8, G['chest.lean']), (0, 14), (9, G['chest.lean'])) + K('pelvis.yaw', (-8, G['pelvis.yaw']), (-5, -40), (-2, 4), (0, 10), (2, 8), (9, G['pelvis.yaw'])) \
            + K('pelvis.at', (-8, G['pelvis.at']), (-4, [-.08, 0, -.10]), (0, [.10, 0, -.12]), (9, G['pelvis.at'])) + K('footR.yaw', (-6, G['footR.yaw']), (0, -14), (3, -14), (9, G['footR.yaw'])) + K('footR.pitch', (-6, G['footR.pitch']), (0, 34), (3, 32), (9, G['footR.pitch'])) + K('kneeR', (-6, G['kneeR']), (0, [1, -.1, 0]), (9, G['kneeR'])) \
            + K('handL.at', (-8, G['handL.at']), (-4, [.62, -.05, .04]), (0, [.24, .02, .06]), (8, G['handL.at'])) + K('elbowL', (-8, G['elbowL']), (0, [-.5, .5, -1]), (8, G['elbowL']))
    if name in ('front_kick', 'round_kick'):
        r = name == 'round_kick'; hip = 62 if r else 8
        chamber, hit, back = ([.34, -.24, .64], [1.42, .10, 1.06], [.40, -.20, .62]) if r else ([.24, -.06, .54], [1.22, -.02, .96], [.28, -.06, .52])
        return K('footR.at', (-10, G['footR.at']), (-7, [-.30, -.08, .10]), (-4, chamber), (0, hit), (1, [hit[0], hit[1], hit[2] - .012]), (5, back), (9, [-.14, -.08, .14]), (12, G['footR.at'])) + K('footR.pitch', (-10, G['footR.pitch']), (-7, 45), (-4, 40), (0, 28 if r else -52), (1, 28 if r else -52), (5, 40), (9, 30), (12, G['footR.pitch'])) + K('footR.point', (-10, 20), (-4, 30), (0, 48 if r else 6), (1, 48 if r else 6), (5, 30), (12, 20)) \
            + K('footR.yaw', (-10, G['footR.yaw']), (-4, 40 if r else -8), (0, 60 if r else 0), (5, 40 if r else -8), (12, G['footR.yaw'])) + K('kneeR', (-10, G['kneeR']), (-5, [1, -.4, .5] if r else [1, -.1, .9]), (0, [.1, 1, .25] if r else [.2, 0, 1]), (5, [1, .3, .4] if r else [1, -.1, .9]), (12, G['kneeR'])) \
            + K('pelvis.at', (-10, G['pelvis.at']), (-6, [.22, .06, -.05]), (0, [.27, .06, -.02]), (5, [.22, .06, -.05]), (13, G['pelvis.at'])) + K('pelvis.yaw', (-10, G['pelvis.yaw']), (-5, -10), (0, hip), (3, hip), (13, G['pelvis.yaw'])) + K('pelvis.lean', (-10, G['pelvis.lean']), (0, -20), (3, -18), (13, G['pelvis.lean'])) \
            + K('chest.yaw', (-10, G['chest.yaw']), (-5, -30), (0, 14 if r else -14), (4, 10 if r else -16), (13, G['chest.yaw'])) + K('chest.lean', (-10, G['chest.lean']), (0, -8), (3, -6), (13, G['chest.lean'])) + K('footL.yaw', (-10, G['footL.yaw']), (-3, 48 if r else 14), (3, 48 if r else 14), (13, G['footL.yaw'])) \
            + K('gaze', (-10, G['gaze']), (-3, [0, -20]), (2, [0, -20]), (12, G['gaze'])) + K('handR.at', (-10, G['handR.at']), (0, [-.05, -.34, -.62]), (3, [0, -.3, -.55]), (12, G['handR.at'])) + K('elbowR', (-10, G['elbowR']), (0, [-.8, -.6, -.2]), (12, G['elbowR'])) + K('handL.at', (-10, G['handL.at']), (0, [.42, -.08, .05]), (12, G['handL.at']))
    raise SystemExit(f'Unknown move {name}. Known: jab, cross, palm, front_kick, round_kick')


def channels(plan):
    s = plan.get('fps', 24) / 24; n = int(plan['length']); C = {k: [(0, v)] for k, v in GUARD.items()}; base = dict(C); fr = np.arange(n)
    for name, t in plan.get('do', []):
        new = {}
        for ch, f, v in moves(name, t, s): new.setdefault(ch, []).append((f, v))
        for ch, kv in new.items(): a, b = kv[0][0], kv[-1][0]; C[ch] = [x for x in C[ch] if x[0] < a or x[0] > b] + kv
    for ch, kv in plan.get('keys', {}).items():
        if ch not in GUARD: raise SystemExit(f'Unknown channel {ch}. Known: ' + ', '.join(GUARD))
        a, b = kv[0][0], kv[-1][0]; C[ch] = [x for x in C[ch] if x[0] < a or x[0] > b] + [tuple(x) for x in kv]
    out = {}
    for ch, kv in C.items():
        d = {}
        for f, v in sorted(kv, key=lambda x: x[0]): d[float(f)] = np.atleast_1d(np.array(v, float))
        f = np.array(list(d)); V = np.stack(list(d.values())); out[ch] = np.repeat(V[:1], n, 0) if len(f) == 1 else PchipInterpolator(f, V, axis=0)(np.clip(fr, f[0], f[-1]))
        if out[ch].shape[1] == 1: out[ch] = out[ch][:, 0]
    return out


def build(rig, C, fps):
    n = len(C['gaze']); m = rig.copy(np.tile(np.eye(4), (n, len(rig.bones), 1, 1))); m.fps = fps; m.frames = np.arange(n); r = m.role; h = m.head; F, L = m.fwd, m.left; ax = np.stack([F, L, UP]); vec = lambda v: v @ ax; right = -L
    turn = lambda yaw, lean, side=0: rot(UP, yaw) @ rot(L, lean) @ rot(F, np.broadcast_to(side, np.shape(yaw)))
    Rp = turn(C['pelvis.yaw'], C['pelvis.lean']); Rc = turn(C['chest.yaw'], C['chest.lean'], C['chest.side']); W = {'pelvis': Rp, 'chest': Rc}
    if 'spine' in r: W['spine'] = mid_rot(Rp, Rc)
    y, p = C['gaze'].T; yc = C['chest.yaw']; y = yc + np.clip(wrap(y - yc), -65, 65); W['head'] = turn(y, -p)
    if 'neck' in r: W['neck'] = mid_rot(Rc, W['head'])
    # feet first: they stand on the floor, the hips follow
    foot = {}; pitch = {}
    for s in 'LR':
        a0, t0 = h[r['foot' + s]], m.rest_toe(s); Rf = rot(UP, C[f'foot{s}.yaw']) @ rot(L, C[f'foot{s}.pitch']); at = C[f'foot{s}.at']; P = a0 + vec(at) * m.leglen
        w = np.clip(1 - at[:, 2] / .45, 0, 1)[:, None]; P += w * ((t0 - a0) - np.einsum('fij,j->fi', Rf, t0 - a0))      # on the floor the foot turns and tilts about its ball
        foot[s] = P; W['foot' + s] = Rf; pitch[s] = w[:, 0]
    root = h[r['pelvis']] + vec(C['pelvis.at']) * m.leglen; drop = np.zeros(n)
    for s in 'LR':
        q = root + np.einsum('fij,j->fi', Rp, h[r['thigh' + s]] - h[r['pelvis']]); d = foot[s] - q; hz = np.linalg.norm(d[:, :2], axis=1); reach = np.sqrt(np.maximum((.985 * m.leglen) ** 2 - hz ** 2, 0)); drop = np.maximum(drop, np.where(C[f'foot{s}.at'][:, 2] < .02, -d[:, 2] - reach, 0))
    root[:, 2] -= gaussian_filter1d(maximum_filter1d(drop, 13), 2)      # hips come down when a standing leg would be too short
    m = m.set_world(W, root)
    for s in 'LR':
        kn = unit(vec(C['knee' + s])); m = m.place_limb('leg', s, foot[s], kn); air = m.R('shin' + s) @ rot(L, C[f'foot{s}.point']); m = m.set_world({'foot' + s: mid_rot(air, W['foot' + s], pitch[s])})
        sh = m.pos('uparm' + s); w = sh + vec(C[f'hand{s}.at']) * m.armlen; m = m.place_limb('arm', s, w, vec(C['elbow' + s]))
        # hand in line with the forearm, palm as asked; the forearm takes half of the turn, as a real one does
        a, b, end, h0, h1, h2, b0 = m.limb('arm', s); d0 = unit(h2 - h1); sg = 1 if s == 'R' else -1; palm0 = sg * np.cross(d0, unit(b0 - (b0 @ d0) * d0)); d = unit(m.pos(end) - m.pos(b)); Rh = frame(d, vec(C['palm' + s])) @ frame(d0, palm0).T
        now = np.einsum('fij,j->fi', m.R(b), palm0); want = np.einsum('fij,j->fi', Rh, palm0); tw = np.arctan2((np.cross(now, want) * d).sum(1), (now * want).sum(1)); m = m.set_world({b: Ro.from_rotvec(d * (tw * .5)[:, None]).as_matrix() @ m.R(b), end: Rh})
    return m


if __name__ == '__main__':
    rig = Motion.load(sys.argv[1]); plan = json.load(open(sys.argv[2], encoding='utf-8')); m = build(rig, channels(plan), plan.get('fps', 24)); m.save(sys.argv[3]); print('WROTE', len(m.D), 'frames', sys.argv[3])
