"""Shared kit: one neutral motion format (.npz) for any rig, so that checks, repairs and solvers do not care about bone names.

Units metres, z up. For every frame and bone D is the 4x4 matrix that carries the rest pose to the posed place (identity = rest pose):
posed point = D @ rest point. Roles (pelvis, chest, handR ...) are found from names and hierarchy; correct them with --map.
'L' and 'R' are always the character's own left and right."""
import json, re
import numpy as np
from scipy.spatial.transform import Rotation as Ro

LIMBS = {'uparm': 'upperarm uparm arm', 'forearm': 'forearm lowerarm', 'hand': 'hand wrist', 'thigh': 'thigh upleg upperleg',
         'shin': 'shin calf leg lowerleg', 'foot': 'foot ankle', 'toe': 'toebase toe toes ball'}
UP = np.array([0, 0, 1.])


# ---------- finding the bones ----------
def split_name(name):
    """-> (plain name, side) : 'mixamorig:LeftForeArm' -> ('forearm','L'), 'DEF-thigh.R' -> ('thigh','R')"""
    n = name.split(':')[-1]
    side = None
    toks = [t for t in re.split(r'[ ._\-|]+', n) if t]
    out = []
    for t in toks:
        if t in ('L', 'R', 'l', 'r') and side is None: side = t.upper()
        elif t.lower() in ('left', 'right') and side is None: side = t[0].upper()
        elif t.lower() in ('def', 'org', 'bip01', 'bip001', 'jnt', 'joint', 'bone', 'bind', 'skel'): pass
        else: out.append(t)
    n = ''.join(out)
    if side is None:
        m = re.match(r'(?i)^(left|right)(?=.)', n) or re.search(r'(?i)(left|right)$', n)
        if m: side = m.group(1)[0].upper(); n = n[:m.start()] + n[m.end():]
        elif re.search(r'[a-z0-9][LR]$', n): side = n[-1]; n = n[:-1]
    return n.lower(), side


def find_roles(names, parent, fixed=None):
    """names, parent index -> {role: index}. Trunk bones come from the hierarchy (what both arms / both legs hang on)."""
    role = {}
    for i, b in enumerate(names):
        n, s = split_name(b)
        if b.upper().startswith(('MCH', 'ORG')): continue
        if s:
            for r, words in LIMBS.items():
                if n in words.split() and r + s not in role: role[r + s] = i
        elif n in ('neck', 'neck1', 'neck01') and 'neck' not in role: role['neck'] = i
        elif n == 'head': role['head'] = i
    for k, v in (fixed or {}).items(): role[k] = names.index(v)
    chain = lambda i: [i] + (chain(parent[i]) if parent[i] >= 0 else [])
    common = lambda a, b: next((x for x in chain(a) if x in chain(b)), None)
    if 'uparmL' in role and 'uparmR' in role: role.setdefault('chest', common(role['uparmL'], role['uparmR']))
    if 'thighL' in role and 'thighR' in role: role.setdefault('pelvis', common(role['thighL'], role['thighR']))
    if role.get('chest') is not None and role.get('pelvis') is not None:
        c = chain(role['chest'])
        if role['pelvis'] in c:
            mid = c[1:c.index(role['pelvis'])]
            if mid: role.setdefault('spine', mid[len(mid) // 2])
    need = ['pelvis', 'chest', 'head'] + [b + s for s in 'LR' for b in ('uparm', 'forearm', 'hand', 'thigh', 'shin', 'foot')]
    miss = [r for r in need if role.get(r) is None]
    if miss: raise SystemExit('Bones not found for: ' + ', '.join(miss) + '\nGive them in a file for --map, e.g. {"handL": "Wrist_L"}. Bones: ' + ', '.join(names[:80]))
    return {k: int(v) for k, v in role.items() if v is not None}


# ---------- small maths ----------
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def wrap(a): return (np.asarray(a) + 180) % 360 - 180
def smoothstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def rot(axis, deg): return Ro.from_rotvec(np.radians(np.asarray(deg, float))[..., None] * np.asarray(axis, float)).as_matrix()


def frame(d, b):
    """Right-handed frame from a bone direction d and a second direction b (made square to d). Columns d, b, d x b."""
    d = unit(d); b = unit(b - (b * d).sum(-1, keepdims=True) * d)
    return np.stack([d, b, np.cross(d, b)], -1)


def glide(v, strength, weight=None):
    """Smooth path through v (frames x k): least squares with a price on the change of speed. strength: number or one per frame;
    about 1 = light, 30 = calm part. weight per frame: high holds that frame."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    v = np.asarray(v, float); n = len(v); sh = v.shape; V = v.reshape(n, -1)
    if n < 4: return v.copy()
    w = np.ones(n) if weight is None else np.asarray(weight, float); s = np.broadcast_to(np.asarray(strength, float), (n,))
    D2 = diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    A = (diags(w) + D2.T @ diags(s[1:-1]) @ D2).tocsc()
    return np.stack([spsolve(A, w * V[:, k]) for k in range(V.shape[1])], 1).reshape(sh)


def glide_rot(R, strength, weight=None):
    """The same for rotations (as sign-continuous quaternions)."""
    q = Ro.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    return Ro.from_quat(unit(glide(q, strength, weight))).as_matrix()


def mid_rot(A, B, w=.5):
    r = Ro.from_matrix(np.einsum('nji,njk->nik', A, B)).as_rotvec()
    return A @ Ro.from_rotvec(r * (w if np.isscalar(w) else np.asarray(w)[:, None])).as_matrix()


def two_bone(a, c, l1, l2, pole):
    """Middle joint between a and c (frames x 3) that bulges towards pole; c is pulled in when out of reach. -> middle, end"""
    e = c - a; d = np.linalg.norm(e, axis=1); e = e / np.maximum(d, 1e-9)[:, None]
    d = np.clip(d, abs(l1 - l2) + .02 * (l1 + l2), (l1 + l2) * .9995); x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    p = pole - (pole * e).sum(1, keepdims=True) * e
    return a + e * x[:, None] + unit(p) * np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0))[:, None], a + e * d[:, None]


# ---------- the motion ----------
class Motion:
    def __init__(s, bones, parent, head, tail, D, fps=24, frames=None, roles=None, floor=0., height=None):
        s.bones = [str(b) for b in bones]; s.parent = np.asarray(parent, int); s.head = np.asarray(head, float); s.tail = np.asarray(tail, float)
        s.D = np.asarray(D, float); s.fps = float(fps); s.frames = np.arange(len(D)) if frames is None else np.asarray(frames, int)
        s.role = roles or find_roles(s.bones, list(s.parent)); s.floor = float(floor); r = s.role
        s.height = float(height) if height else float(s.tail[r['head']][2] - s.floor)
        f = sum(unit((s.rest_toe(x) - s.head[r['foot' + x]]) * [1, 1, 0]) for x in 'LR'); s.fwd = unit(f); s.left = np.cross(UP, s.fwd)
        if (s.head[r['thighL']] - s.head[r['thighR']]) @ s.left < 0: raise SystemExit('Left and right bones are swapped, or the feet point backwards in the rest pose. Check the bone names (--map).')
        s.armlen = sum(np.linalg.norm(s.head[r[b + 'L']] - s.head[r[a + 'L']]) for a, b in (('uparm', 'forearm'), ('forearm', 'hand')))
        s.leglen = sum(np.linalg.norm(s.head[r[b + 'L']] - s.head[r[a + 'L']]) for a, b in (('thigh', 'shin'), ('shin', 'foot')))

    @classmethod
    def load(c, p):
        z = np.load(p, allow_pickle=False)
        roles = json.loads(str(z['roles'])) if str(z['roles']) else find_roles([str(b) for b in z['bones']], [int(i) for i in z['parent']], json.loads(str(z['map'])))
        return c(z['bones'], z['parent'], z['head'], z['tail'], z['D'], z['fps'], z['frames'], roles, z['floor'], z['height'])

    def save(s, p):
        np.savez_compressed(p, bones=np.array(s.bones), parent=s.parent, head=s.head, tail=s.tail, D=s.D.astype(np.float32), fps=s.fps, frames=s.frames,
                            roles=json.dumps(s.role), floor=s.floor, height=s.height)

    def copy(s, D=None): return Motion(s.bones, s.parent, s.head, s.tail, (s.D if D is None else D).copy(), s.fps, s.frames, dict(s.role), s.floor, s.height)

    def rest_toe(s, side):
        """tip of the foot in the rest pose; glTF files give wrong bone tails, so a toe bone wins"""
        r = s.role; a = s.head[r['foot' + side]]
        if 'toe' + side in r: t = s.head[r['toe' + side]]; return t + (t - a) * [.35, .35, 0]
        return s.tail[r['foot' + side]]

    def rest_grip(s, side):
        """middle of the fist: a little beyond the wrist, in line with the forearm"""
        r = s.role; a, b = s.head[r['forearm' + side]], s.head[r['hand' + side]]; return b + (b - a) * .3

    def R(s, role): return s.D[:, s.role[role], :3, :3]
    def at(s, role, p):
        i = s.role[role]; return np.einsum('fij,j->fi', s.D[:, i, :3, :3], p) + s.D[:, i, :3, 3]
    def pos(s, role): return s.at(role, s.head[s.role[role]])
    def toe(s, side): return s.at('toe' + side if 'toe' + side in s.role else 'foot' + side, s.rest_toe(side))
    def grip(s, side): return s.at('hand' + side, s.rest_grip(side))
    def neck_base(s): return s.pos('neck') if 'neck' in s.role else s.at('chest', s.head[s.role['chest']] * .3 + s.head[s.role['head']] * .7)
    def eyes(s):
        i = s.role['head']; h = s.head[i]; top = max(s.tail[i][2], h[2] + .08 * s.height); return s.at('head', h * [1, 1, 0] + UP * (h[2] * .55 + top * .45) + s.fwd * .05 * s.height)
    def face(s): return np.einsum('fij,j->fi', s.R('head'), s.fwd)
    def angles(s, v):
        """direction -> (yaw, pitch) in deg: yaw 0 = the way he faces in the rest pose, + = to his left; pitch + = up"""
        return np.degrees(np.arctan2(v @ s.left, v @ s.fwd)), np.degrees(np.arctan2(v[..., 2], np.hypot(v @ s.left, v @ s.fwd)))

    # local turns: every bone against its parent, so that a changed bone takes its children along
    def local(s):
        L = np.empty_like(s.D[:, :, :3, :3]); o = np.zeros(s.D.shape[:2] + (3,))
        P = np.einsum('fbij,bj->fbi', s.D[:, :, :3, :3], s.head) + s.D[:, :, :3, 3]
        for b, p in enumerate(s.parent):
            if p < 0: L[:, b] = s.D[:, b, :3, :3]; o[:, b] = P[:, b]
            else:
                Rp = s.D[:, p, :3, :3]; L[:, b] = np.einsum('fji,fjk->fik', Rp, s.D[:, b, :3, :3]); o[:, b] = np.einsum('fji,fj->fi', Rp, P[:, b] - P[:, p]) - (s.head[b] - s.head[p])
        return L, o

    def build(s, L, o):
        """inverse of local(); returns a new Motion"""
        D = np.tile(np.eye(4), s.D.shape[:2] + (1, 1)); P = np.zeros(o.shape)
        for b, p in enumerate(s.parent):
            if p < 0: D[:, b, :3, :3] = L[:, b]; P[:, b] = o[:, b]
            else: Rp = D[:, p, :3, :3]; D[:, b, :3, :3] = Rp @ L[:, b]; P[:, b] = P[:, p] + np.einsum('fij,fj->fi', Rp, s.head[b] - s.head[p] + o[:, b])
            D[:, b, :3, 3] = P[:, b] - np.einsum('fij,j->fi', D[:, b, :3, :3], s.head[b])
        return s.copy(D)

    def set_world(s, W, root=None):
        """W: {role: world turn (frames x 3 x 3)}; all other bones keep their turn against their parent. root: new path of the pelvis joint."""
        L, o = s.local(); idx = {s.role[k]: v for k, v in W.items()}; D = np.zeros(s.D.shape[:2] + (3, 3)); hip = s.role['pelvis']
        for b, p in enumerate(s.parent):
            if b in idx: D[:, b] = idx[b]; L[:, b] = D[:, b] if p < 0 else np.einsum('fji,fjk->fik', D[:, p], D[:, b])
            else: D[:, b] = L[:, b] if p < 0 else D[:, p] @ L[:, b]
        m = s.build(L, o)
        if root is not None:
            d = root - m.pos('pelvis'); top = hip
            while m.parent[top] >= 0: top = m.parent[top]
            kids = [b for b in range(len(m.bones)) if top in m.chain(b)]; T = m.D[:, :, :3, 3]; T[:, kids] += d[:, None]
        return m

    def chain(s, b): return [b] + (s.chain(s.parent[b]) if s.parent[b] >= 0 else [])

    # ---------- posing by joint places ----------
    def limb(s, kind, side):
        a, b, c = [x + side for x in (('uparm', 'forearm', 'hand') if kind == 'arm' else ('thigh', 'shin', 'foot'))]
        return (a, b, c) + tuple(s.head[s.role[x]] for x in (a, b, c)) + ((-s.fwd if kind == 'arm' else s.fwd),)      # last: where elbow / knee bulges in the rest pose

    def place_limb(s, kind, side, goal, pole):
        """new Motion with wrist or ankle at goal (frames x 3), elbow or knee bulging to pole, which also fixes the roll, so nothing spins.
        Hand / foot keep their world turn."""
        a, b, end, h0, h1, h2, b0 = s.limb(kind, side)
        root = s.pos(a); mid, e = two_bone(root, goal, np.linalg.norm(h1 - h0), np.linalg.norm(h2 - h1), pole)
        ax = unit(e - root); bul = mid - (root + ax * ((mid - root) * ax).sum(1, keepdims=True)); p = pole - (pole * ax).sum(1, keepdims=True) * ax
        n = np.linalg.norm(bul, axis=1, keepdims=True); bul = np.where(n > .004, bul / np.maximum(n, 1e-9), unit(p))
        Ra = frame(mid - root, bul) @ frame(h1 - h0, b0).T; Rb = frame(e - mid, bul) @ frame(h2 - h1, b0).T
        return s.set_world({a: Ra, b: Rb, end: s.R(end).copy()})

    def pole(s, kind, side):
        """where the elbow / knee bulges now (unit vectors); falls back to the turn of the upper bone when the limb is straight"""
        a, b, c = [x + side for x in (('uparm', 'forearm', 'hand') if kind == 'arm' else ('thigh', 'shin', 'foot'))]
        p, q, r = s.pos(a), s.pos(b), s.pos(c); ax = unit(r - p); v = q - p - ((q - p) * ax).sum(1, keepdims=True) * ax
        back = np.einsum('fij,j->fi', s.R(a), -s.fwd if kind == 'arm' else s.fwd); w = np.clip(np.linalg.norm(v, axis=1, keepdims=True) / (.03 * s.height), 0, 1)
        return unit(unit(v) * w + unit(back) * (1 - w))


def runs(f, gap=2):
    """[3,4,5,9] -> '3-5, 9'"""
    f = sorted(set(int(x) for x in f)); o = []
    for x in f:
        if o and x - o[-1][1] <= gap: o[-1][1] = x
        else: o.append([x, x])
    return ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in o)
