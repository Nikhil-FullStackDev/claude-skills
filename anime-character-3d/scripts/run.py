"""One command for the whole pipeline (system Python).
python run.py character.json OUTDIR [--stage prep|build|all] [--blender PATH] [--name character]
prep: textures + region pictures.  build: + Blender model, renders, comparison with the sheet.  all: + .blend/.glb export and web viewer."""
import argparse,glob,json,os,shutil,subprocess,sys
p=argparse.ArgumentParser(); p.add_argument('cfg'); p.add_argument('out'); p.add_argument('--stage',default='all',choices=['prep','build','all']); p.add_argument('--blender'); p.add_argument('--name',default='character')
a=p.parse_args(); H=os.path.dirname(os.path.abspath(__file__)); O=os.path.abspath(a.out); W=O+'/work'; os.makedirs(W,exist_ok=True); C=json.load(open(a.cfg,encoding='utf-8')); base=os.path.dirname(os.path.abspath(a.cfg))
def find():
    c=[a.blender,os.environ.get('BLENDER'),shutil.which('blender'),*sorted(glob.glob('C:/Program Files/Blender Foundation/Blender*/blender.exe'),reverse=True),'/Applications/Blender.app/Contents/MacOS/Blender']
    for q in c:
        if q and os.path.exists(q): return q
    raise SystemExit('Blender not found: pass --blender PATH')
def py(*x): 
    if subprocess.run([sys.executable,*x]).returncode: raise SystemExit('failed: '+x[0])
def bl(*x):
    r=subprocess.run([find(),'-b',*x],stdin=subprocess.DEVNULL,capture_output=True,text=True,errors='replace'); t=r.stdout+r.stderr
    if 'Traceback' in t or r.returncode: print(t[-3000:]); raise SystemExit('Blender step failed')      # Blender exits 0 on script errors
    print('\n'.join(l for l in t.splitlines() if l.startswith(('built','done','tris','unlit'))),flush=True)
if 'face_paint' in C: json.dump(C['face_paint'],open(W+'/face.json','w')); py(H+'/paint_face.py',W+'/face.json',os.path.join(base,C.get('face_dir','faces')))
py(H+'/prep.py',a.cfg,W)
if a.stage=='prep': raise SystemExit(0)
bl('--factory-startup','--python',H+'/build_character.py','--',W)
hm=C.get('height_m',1.7); T=f'0,0,{hm/2:.3f}'; az={'front':'0','side':'-90' if C['views'].get('side',{}).get('facing','right')=='right' else '90','back':'180'}
def views(blend,pre): bl(blend,'--python',H+'/render_views.py','--',pre,'--az','0,-90,90,180,-35,145','--target',T,'--ortho',f'{hm*1.12:.3f}','--res','900x1300'); bl(blend,'--python',H+'/render_views.py','--',pre+'_head','--az','0,-90,180,-35','--target',f'0,0,{hm*.9:.3f}','--ortho',f'{hm*.27:.3f}','--res','900x900')
def compare(pre):
    for n,v in C['views'].items(): print(n,flush=True); py(H+'/compare.py',os.path.join(base,v.get('sheet',C['sheet'])),','.join(map(str,v['box'])),f'{pre}_{az[n]}.png',f'{O}/compare_{n}.png','--thr',str(v.get('thr',C.get('thr',24))))
if a.stage=='build': views(W+'/model.blend',W+'/view'); compare(W+'/view'); raise SystemExit(0)
bl(W+'/model.blend','--python',H+'/export_glb.py','--',W+'/export.json',f'{O}/{a.name}'); views(f'{O}/{a.name}.blend',W+'/view'); compare(W+'/view')
V=O+'/viewer'; os.makedirs(V,exist_ok=True); shutil.copy(f'{O}/{a.name}.glb',V+'/character.glb'); shutil.copy(H+'/../assets/viewer.html',V+'/index.html'); names=[]
for q in C['parts']:
    for n,f in q.get('face',{}).get('images',{}).items():
        if n!='neutral': shutil.copy(os.path.join(base,f),f'{V}/face_{n}.png'); names.append(n)
json.dump(names,open(V+'/faces.json','w')); print('finished:',O)
