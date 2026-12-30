"""Contact sheets from bl_views.py pictures, with the clip beside them if there is one.
python sheet.py VIEWDIR out.png [--clip FRAMEDIR] [--cols 2] [--tile 260] [--offset 0]     one block per frame: [clip] + every side, frame number in the corner"""
import argparse, glob, os, re
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('views'); ap.add_argument('out'); ap.add_argument('--clip'); ap.add_argument('--cols', type=int, default=2); ap.add_argument('--tile', type=int, default=260); ap.add_argument('--offset', type=int, default=0); a = ap.parse_args(); G = {}; order = []
for p in glob.glob(os.path.join(a.views, '*.png')):
    f, v = re.match(r'(\d+)_(.+)\.png', os.path.basename(p)).groups(); G.setdefault(int(f), {})[v] = p; order += [v] if v not in order else []
order.sort(key=lambda v: (v != 'cam', float(v) % 360 if v != 'cam' else 0)); rows = []
for f in sorted(G):
    t = []
    if a.clip:
        q = cv2.imread(os.path.join(a.clip, f'{f + a.offset:04d}.png'))
        if q is None: q = np.zeros((a.tile, a.tile, 3), np.uint8)
        t.append(cv2.resize(q, (int(q.shape[1] * a.tile / q.shape[0]), a.tile), interpolation=cv2.INTER_AREA))
    t += [cv2.resize(cv2.imread(G[f][v]), (a.tile, a.tile), interpolation=cv2.INTER_AREA) if v in G[f] else np.zeros((a.tile, a.tile, 3), np.uint8) for v in order]; b = np.hstack(t); cv2.putText(b, str(f), (6, 26), 0, .8, (0, 0, 0), 4); cv2.putText(b, str(f), (6, 26), 0, .8, (0, 255, 255), 2); cv2.rectangle(b, (0, 0), (b.shape[1] - 1, b.shape[0] - 1), (60, 60, 60), 1); rows.append(b)
while len(rows) % a.cols: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(a.out, np.vstack([np.hstack(rows[i:i + a.cols]) for i in range(0, len(rows), a.cols)])); print('SHEET', a.out, 'columns:', (['clip'] if a.clip else []) + order)
