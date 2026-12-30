"""Clip -> numbered frames and sheets for looking and for reading joints. Needs ffmpeg and OpenCV.
python clip.py frames clip.mp4 OUTDIR                              every frame as 0000.png ...
python clip.py sheet  OUTDIR out.png --frames 0,10,20 [--cols 6]   overview
python clip.py zoom   OUTDIR out.png --frames 146,147,148 --box x0,y0,x1,y1 [--k 4] [--grid 20]   enlarged with a pixel grid: read joints here, never at full size
python clip.py marks  OUTDIR out.png --marks marks.json --frames .. [--box ..]     marks drawn on the frames, red = his right, blue = his left: a planted foot that changes colour is a swapped label"""
import argparse, json, os, subprocess, sys
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('do', choices=['frames', 'sheet', 'zoom', 'marks']); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--frames'); ap.add_argument('--box'); ap.add_argument('--k', type=float, default=3); ap.add_argument('--grid', type=int, default=20); ap.add_argument('--cols', type=int, default=4); ap.add_argument('--marks'); a = ap.parse_args()
if a.do == 'frames':
    os.makedirs(a.out, exist_ok=True); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', a.src, '-start_number', '0', os.path.join(a.out, '%04d.png')], check=True)
    i = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height,avg_frame_rate', '-of', 'csv=p=0', a.src], capture_output=True, text=True).stdout.strip(); print('FRAMES', len(os.listdir(a.out)), 'size and rate', i); sys.exit()
F = list(map(int, a.frames.split(','))); M = json.load(open(a.marks, encoding='utf-8'))['frames'] if a.marks else {}; T = []
for f in F:
    p = cv2.imread(os.path.join(a.src, f'{f:04d}.png'))
    if p is None: sys.exit(f'no frame {f} in {a.src}')
    x0, y0, x1, y1 = map(int, a.box.split(',')) if a.box else (0, 0, p.shape[1], p.shape[0]); k = a.k if a.do != 'sheet' else 320 / (x1 - x0); t = cv2.resize(p[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    if a.do == 'zoom':
        for x in range((x0 // a.grid + 1) * a.grid, x1, a.grid): c = int((x - x0) * k); cv2.line(t, (c, 0), (c, t.shape[0]), (0, 255, 255) if x % (a.grid * 5) == 0 else (110, 110, 110), 1); cv2.putText(t, str(x), (c + 2, 11), 0, .36, (0, 255, 255), 1)
        for y in range((y0 // a.grid + 1) * a.grid, y1, a.grid): c = int((y - y0) * k); cv2.line(t, (0, c), (t.shape[1], c), (0, 255, 255) if y % (a.grid * 5) == 0 else (110, 110, 110), 1); cv2.putText(t, str(y), (1, c - 2), 0, .36, (0, 255, 255), 1)
    if a.do == 'marks' and str(f) in M:
        for j, v in M[str(f)].items():
            if isinstance(v, list) and len(v) == 2: q = (int((v[0] - x0) * k), int((v[1] - y0) * k)); cv2.circle(t, q, 5, (40, 40, 255) if j.endswith('R') else (255, 120, 40) if j.endswith('L') else (40, 230, 40), -1); cv2.putText(t, j, (q[0] + 6, q[1]), 0, .38, (255, 255, 255), 1)
    cv2.putText(t, '#' + str(f), (6, t.shape[0] - 8), 0, .7, (0, 0, 0), 4); cv2.putText(t, '#' + str(f), (6, t.shape[0] - 8), 0, .7, (0, 255, 0), 2); T.append(t)
while len(T) % a.cols: T.append(T[0] * 0)
cv2.imwrite(a.out, np.vstack([np.hstack(T[i:i + a.cols]) for i in range(0, len(T), a.cols)])); print('SHEET', a.out)
