"""Motion of a clip onto any rig: joints marked in the picture -> one 3D motion for the whole clip. Needs torch.
python lift.py rig.npz marks.json out.npz

marks.json: {"width": 768, "height": 512, "fps": 24, "camera": {"distance": 3.5, "height": 0.6},
 "frames": {"62": {"yaw": 0, "head": [x, y], "neck": .., "shoulderR": .., "elbowR": .., "wristR": .., "shoulderL".., "pelvis": .., "kneeR": .., "ankleR": .., "toeR": .., "kneeL"..,
                   "near": {"elbowR": 1, "wristR": 1, "kneeL": -1}, "floor": "LR"}, ...}}
pixels from the top left; R = the character's OWN right (image left when he faces us). Leave out hidden joints, never guess them.
yaw: way the chest faces, 0 = us, + = towards image right, 180 = back. near: is this joint nearer to us (1) or farther (-1) than the joint before it on the limb? Needed wherever the limb looks short.
floor: feet that carry. One camera cannot see depth: near, floor and the bone lengths of the rig decide it. Mark EVERY frame of a strike; every 4-20 frames in calm parts."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
from scipy.spatial.transform import Rotation as Ro
from motion import Motion, UP, unit, frame, mid_rot

N = ['head', 'neck', 'pelvis'] + [j + s for s in 'RL' for j in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'toe')]; I = {k: i for i, k in enumerate(N)}
BEFORE = {'elbow': 'shoulder', 'wrist': 'elbow', 'knee': 'hip', 'ankle': 'knee', 'toe': 'ankle', 'neck': 'pelvis', 'head': 'neck'}
before = lambda j: BEFORE[j] if j in BEFORE else BEFORE[j[:-1]] + j[-1]


def rest_joints(m):
    h = lambda r: m.head[m.role[r]]; R = {'pelvis': (h('thighL') + h('thighR')) / 2, 'neck': m.head[m.role['neck']] if 'neck' in m.role else (h('uparmL') + h('uparmR')) / 2 + UP * .03 * m.height, 'head': m.eyes()[0] if len(m.D) == 1 else None}
    e = m.copy(np.eye(4)[None, None].repeat(len(m.bones), 1)); R['head'] = e.eyes()[0]
    for s in 'LR': R.update({'shoulder' + s: h('uparm' + s), 'elbow' + s: h('forearm' + s), 'wrist' + s: h('hand' + s), 'hip' + s: h('thigh' + s), 'knee' + s: h('shin' + s), 'ankle' + s: h('foot' + s), 'toe' + s: m.rest_toe(s)})
    ax = np.stack([m.left, m.fwd, UP]); return np.stack([ax @ (R[k] - UP * m.floor) for k in N])      # x = image right, y = towards the camera, z = up


def solve(m, M, steps=1800, log=True):
    import torch; torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) - 2))); t64 = lambda v: torch.tensor(np.asarray(v, float), dtype=torch.float64)
    R = rest_joints(m); W_, H_ = M['width'], M['height']; cam = M.get('camera', {}); Dc, Hc = cam.get('distance', 3.5), cam.get('height', .6); ks = sorted(map(int, M['frames'])); K = [M['frames'][str(k)] for k in ks]; fr = np.arange(ks[0], ks[-1] + 1); n = len(fr); kf = np.array([k - fr[0] for k in ks])
    O = np.full((len(ks), len(N), 2), np.nan)
    for i, q in enumerate(K):
        for j in N:
            if q.get(j) is not None: O[i, I[j]] = q[j]
    V = ~np.isnan(O[..., 0]); O[:, I['hipR']] = np.nan; O[:, I['hipL']] = np.nan; V[:, [I['hipR'], I['hipL']]] = False; F = np.zeros((n, len(N), 2))
    yaw = np.interp(fr, ks, np.degrees(np.unwrap(np.radians([q.get('yaw', 0) for q in K])))); side = np.stack([-np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0 * yaw], 1)      # his right, seen from the camera
    for j in range(len(N)):
        for c in (0, 1): F[:, j, c] = np.interp(fr, kf[V[:, j]] + fr[0], O[V[:, j], j, c]) if V[:, j].any() else np.nan
    B = [(before(j), j) for j in N if j != 'pelvis' and j[:-1] not in ('shoulder', 'hip')] + [('shoulderR', 'shoulderL'), ('hipR', 'hipL'), ('neck', 'shoulderR'), ('neck', 'shoulderL')]; ln = np.array([np.linalg.norm(R[I[a]] - R[I[b]]) for a, b in B]); ln = np.array([(l + ln[[(x, y) for x, y in B].index((a[:-1] + 'L', b[:-1] + 'L'))]) / 2 if a[-1] == 'R' and b[-1] == 'R' and (a[:-1] + 'L', b[:-1] + 'L') in B else l for l, (a, b) in zip(ln, B)])
    # zoom: foreshortening only makes limbs shorter, so the longest looking ones give the size
    rat = np.full((n, 9), np.nan)
    for k, (a, b) in enumerate([('pelvis', 'neck')] + [(x + s, y + s) for s in 'LR' for x, y in (('shoulder', 'elbow'), ('elbow', 'wrist'), ('knee', 'ankle'))] + [('neck', 'head')]): rat[:, k] = np.linalg.norm(F[:, I[a]] - F[:, I[b]], axis=1) / np.linalg.norm(R[I[a]] - R[I[b]])
    s0 = np.nanmax(rat, axis=1); s0 = np.array([np.median(s0[max(0, i - 6):i + 7]) for i in range(n)])
    foot = np.nanmax(F[:, [I['ankleR'], I['ankleL'], I['toeR'], I['toeL']], 1], axis=1); g0 = np.array([np.max(foot[max(0, i - 10):i + 11]) for i in range(n)])      # picture row of the floor
    X = np.zeros((n, len(N), 3)); X[..., 0] = (F[..., 0] - W_ / 2) / s0[:, None]; X[..., 2] = (g0[:, None] - F[..., 1]) / s0[:, None]
    for s, k in (('R', 1), ('L', -1)):
        X[:, I['hip' + s]] = X[:, I['pelvis']] + side * k * abs(R[I['hipR'], 0]); X[:, I['shoulder' + s], 1] = side[:, 1] * k * abs(R[I['shoulderR'], 0])
    # start every limb on the hinted side, by as much as its drawn length leaves over
    sg = {}
    for j in N:
        if j == 'pelvis' or j[:-1] in ('shoulder', 'hip'): continue
        q = [(k, x['near'][j]) for k, x in zip(kf, K) if j in x.get('near', {})]; d = np.zeros(n); known = np.zeros(n, bool)
        if q: a, b = np.array(q, float).T; near = np.abs(np.arange(n)[:, None] - a[None]); z = near.argmin(1); known = near.min(1) <= 2; d = np.where(known, b[z], 0.)
        sg[j] = (d, known)
    order = ['neck', 'head'] + [j + s for s in 'RL' for j in ('elbow', 'wrist', 'knee', 'ankle', 'toe')]; dep = {}
    for j in order:
        p = before(j); L = np.linalg.norm(R[I[j]] - R[I[p]]); dr = np.linalg.norm(F[:, I[j]] - F[:, I[p]], axis=1) / s0 if p[:-1] != 'hip' else np.linalg.norm((X[:, I[j]] - X[:, I[p]])[:, [0, 2]], axis=1); dep[j] = np.sqrt(np.clip(1 - np.minimum(dr / L, 1) ** 2, 0, 1)); d, kn = sg[j]
        base = .12 * np.cos(np.radians(yaw)) if j[:-1] == 'knee' else -.12 * np.cos(np.radians(yaw)) if j[:-1] == 'ankle' else .3 * np.cos(np.radians(yaw)) if j[:-1] == 'toe' else 0 * yaw; X[:, I[j], 1] = X[:, I[p], 1] + L * np.where(kn, d * dep[j], base)
    X = np.nan_to_num(X); ob, vis = t64(np.nan_to_num(O)), t64(V); ba, bb = [torch.tensor([I[x[c]] for x in B]) for c in (0, 1)]; bl = t64(ln); rt = t64(side); fw = t64(np.stack([np.sin(np.radians(yaw)), np.cos(np.radians(yaw)), 0 * yaw], 1)); kt = torch.tensor(kf)
    P = [torch.tensor(X, requires_grad=True), torch.tensor(np.log(s0), requires_grad=True), torch.tensor(g0.copy(), requires_grad=True)]; Xt, lf, g = P; ls0, g0t = t64(np.log(s0)), t64(g0)
    def proj(X):
        f = torch.exp(lf) * Dc; d = Dc - X[..., 1]; hz = g - f * Hc / Dc; return torch.stack([W_ / 2 + f[:, None] * X[..., 0] / d, hz[:, None] + f[:, None] * (Hc - X[..., 2]) / d], -1)
    hints = [(j, torch.tensor(np.nonzero(kn)[0]), t64((d * dep[j])[kn]), float(np.linalg.norm(R[I[j]] - R[I[before(j)]]))) for j, (d, kn) in sg.items() if kn.any()]
    sp = np.nan_to_num(np.linalg.norm(np.diff(F, axis=0), axis=2) / s0[1:, None]) * M.get('fps', 24); sp = np.r_[sp[:1], sp]; soft = np.array([[sp[max(0, i - 2):i + 3, j].max() for j in range(len(N))] for i in range(n)]); sm = t64(np.clip(1.2 / (1 + (soft / .5) ** 2), .02, 1.2))[1:-1]      # calm joints smooth, striking ones free
    on = {s: np.zeros(n, bool) for s in 'LR'}
    for i, k in enumerate(kf):
        for s in str(K[i].get('floor', '')): on[s][k:(kf[i + 1] if i + 1 < len(kf) and s in str(K[i + 1].get('floor', '')) else k) + 1] = True
    opt = torch.optim.Adam([dict(params=[Xt], lr=.01), dict(params=[lf], lr=.002), dict(params=[g], lr=.3)]); S0 = float(np.median(s0)); T = lambda j: Xt[:, I[j]]; rest = t64(R)
    for it in range(steps):
        if it in (int(steps * .6), int(steps * .85)):
            for q in opt.param_groups: q['lr'] *= .3
        opt.zero_grad(); w = min(1, it / (steps * .4)); r = (proj(Xt)[kt] - ob).norm(dim=-1) / S0 * 100; e = (vis * (torch.sqrt(1 + (r / 4) ** 2) - 1) * 32).sum() * .5
        d = Xt[:, bb] - Xt[:, ba]; e = e + (((d.norm(dim=-1) - bl) / bl) ** 2).sum() * (60 + 900 * w) + ((T('pelvis') - (T('hipR') + T('hipL')) / 2) ** 2).sum() * 3000
        for a in ('shoulder', 'hip'): u = T(a + 'R') - T(a + 'L'); e = e + 12 * (1 - (u * rt).sum(-1) / (u.norm(dim=-1) + 1e-6)).sum()
        for j, ix, v, L in hints: e = e + 25 * (((Xt[ix, I[j], 1] - Xt[ix, I[before(j)], 1]) / L - v) ** 2).sum()
        lat = T('hipL') - T('hipR')
        for s in 'LR':
            a, b = T('knee' + s) - T('hip' + s), T('ankle' + s) - T('knee' + s); sn = (torch.linalg.cross(a, b) * lat).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) * lat.norm(dim=-1) + 1e-6); e = e + 300 * (torch.relu(sn + .03) ** 2).sum()      # knees fold backwards only
            c = torch.tensor(on[s]); e = e + ((T('ankle' + s)[c, 2] - rest[I['ankle' + s], 2]) ** 2).sum() * 250 + ((T('toe' + s)[c, 2] - rest[I['toe' + s], 2]) ** 2).sum() * 250; cc = (c[1:] & c[:-1]).double()[:, None]; e = e + (((T('toe' + s)[1:, :2] - T('toe' + s)[:-1, :2]) ** 2) * cc).sum() * 500
            e = e + 2000 * (torch.relu(rest[I['toe' + s], 2] - .01 - T('toe' + s)[:, 2]) ** 2).sum()
        ax = T('neck') - T('pelvis'); al = ax.norm(dim=-1, keepdim=True); az = ax / al; lt = T('shoulderR') - T('shoulderL'); lt = lt - (lt * az).sum(-1, keepdim=True) * az; lt = lt / (lt.norm(dim=-1, keepdim=True) + 1e-6); fo = torch.linalg.cross(az, lt); k = m.height / 1.8
        for s in 'LR':
            for q in (.3, .65, 1., 1.2): pt = T('elbow' + s) + (T('wrist' + s) - T('elbow' + s)) * q - T('pelvis'); hh = (pt * az).sum(-1) / al[:, 0]; ed = torch.sqrt(((pt * lt).sum(-1) / (.185 * k)) ** 2 + ((pt * fo).sum(-1) / (.155 * k)) ** 2 + 1e-6); e = e + 25 * w * (torch.relu(1.05 - ed) ** 2 * torch.sigmoid((hh + .12) * 30) * torch.sigmoid((1 - hh) * 30)).sum()
        e = e + 60 * ((T('neck')[:, 1] - T('pelvis')[:, 1]) ** 2).sum() + 40 * ((T('head')[:, 1] - T('neck')[:, 1]) ** 2).sum()
        ac = Xt[2:] - 2 * Xt[1:-1] + Xt[:-2]; e = e + ((ac ** 2).sum(2) * sm).sum() * 2500 + ((lf[2:] - 2 * lf[1:-1] + lf[:-2]) ** 2).sum() * 2e4 + ((lf - ls0) ** 2).sum() * 30 + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum() * 4 + ((g - g0t) ** 2).sum() * .01 + ((Xt[1:, :, 1] - Xt[:-1, :, 1]) ** 2).sum()
        e.backward(); opt.step()
    v = V; r = r.detach().numpy()
    if log: print(f'picture error in % of body height: median {np.median(r[v]) / m.height:.1f}, 95% {np.percentile(r[v], 95) / m.height:.1f}; worst ' + ', '.join(f'{ks[i]} {N[j]} {r[i, j] / m.height:.0f}' for i, j in sorted(zip(*np.nonzero(v)), key=lambda q: -r[q])[:6]))
    return fr, Xt.detach().numpy(), yaw


def to_rig(m, fr, X, yaw, fps):
    """joint places -> turns of the bones"""
    ax = np.stack([m.left, m.fwd, UP]); J = {k: X[:, I[k]] @ ax + UP * m.floor for k in N}; n = len(fr); o = m.copy(np.tile(np.eye(4), (n, len(m.bones), 1, 1))); o.frames = fr; o.fps = fps; h = lambda r: m.head[m.role[r]]; R0 = {k: v @ ax + UP * m.floor for k, v in zip(N, rest_joints(m))}
    body = lambda up, lt, u0, l0: frame(up, lt) @ frame(u0, l0).T; sp = J['neck'] - J['pelvis']; s0 = R0['neck'] - R0['pelvis']
    Rc = body(sp, J['shoulderL'] - J['shoulderR'], s0, R0['shoulderL'] - R0['shoulderR']); Rp = body(unit(sp) * .6 + UP * .4, J['hipL'] - J['hipR'], s0, R0['hipL'] - R0['hipR']); W = {'pelvis': Rp, 'chest': Rc}
    if 'spine' in m.role: W['spine'] = mid_rot(Rp, Rc)
    Rh = frame(J['head'] - J['neck'] + UP * .02, np.einsum('fij,j->fi', Rc, m.left)) @ frame(R0['head'] - R0['neck'] + UP * .02, m.left).T; W['head'] = Rh
    if 'neck' in m.role: W['neck'] = mid_rot(Rc, Rh)
    for s in 'LR': d0 = R0['toe' + s] - R0['ankle' + s]; W['foot' + s] = frame(J['toe' + s] - J['ankle' + s], np.einsum('fij,j->fi', Rp, m.left) * .5 + np.cross(UP, unit(J['toe' + s] - J['ankle' + s]))) @ frame(d0, m.left).T
    o = o.set_world(W, J['pelvis'] + np.einsum('fij,j->fi', Rp, h('pelvis') - R0['pelvis'])); fc = np.einsum('fij,j->fi', Rp, m.fwd); bk = np.einsum('fij,j->fi', Rc, -m.fwd * .5 - UP)
    for s in 'LR':
        feet = o.R('foot' + s).copy()
        for kind, a, b, c, dflt in (('leg', 'hip', 'knee', 'ankle', fc), ('arm', 'shoulder', 'elbow', 'wrist', bk)):
            A, Q, C = J[a + s], J[b + s], J[c + s]; e = unit(C - A); v = Q - A - ((Q - A) * e).sum(1, keepdims=True) * e; k = np.clip(np.linalg.norm(v, axis=1, keepdims=True) / (.03 * m.height), 0, 1); o = o.place_limb(kind, s, C, unit(v) * k + unit(dflt) * (1 - k))
        # hand in line with the forearm until it is aimed; an ankle gives 60 deg at most, toe marks are the least reliable ones
        S = o.R('shin' + s); q = Ro.from_matrix(np.einsum('fji,fjk->fik', S, feet)).as_rotvec(); a = np.linalg.norm(q, axis=1, keepdims=True); q *= np.minimum(1, np.radians(60) / np.maximum(a, 1e-9)); o = o.set_world({'hand' + s: o.R('forearm' + s).copy(), 'foot' + s: S @ Ro.from_rotvec(q).as_matrix()})
    return o


if __name__ == '__main__':
    rig = Motion.load(sys.argv[1]); M = json.load(open(sys.argv[2], encoding='utf-8')); m = to_rig(rig, *solve(rig, M), M.get('fps', 24)); m.save(sys.argv[3]); print('WROTE', len(m.D), 'frames', sys.argv[3])
