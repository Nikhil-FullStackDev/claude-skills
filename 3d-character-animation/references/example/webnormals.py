"""webnormals.py in.glb out.glb : NORMAL float32x3 -> int8x4, UV -> uint16x2 (KHR_mesh_quantization); viewers such as three.js read it"""
import json,struct,sys,numpy as np
b=open(sys.argv[1],'rb').read(); n=struct.unpack('<I',b[12:16])[0]; g=json.loads(b[20:20+n]); B=b[28+n:]; bv,ac=g['bufferViews'],g['accessors']; new={}
for i in {q['attributes']['NORMAL'] for m in g['meshes'] for q in m['primitives'] if 'NORMAL' in q['attributes']}:
    a=ac[i]; o=bv[a['bufferView']]['byteOffset']+a.get('byteOffset',0); v=np.frombuffer(B,'<f4',a['count']*3,o).reshape(-1,3); q=np.zeros((len(v),4),'i1'); q[:,:3]=np.round(v*127); new[a['bufferView']]=q.tobytes(); bv[a['bufferView']]['byteStride']=4; a.update(componentType=5120,normalized=True); a.pop('min',None); a.pop('max',None)
for i in {q['attributes']['TEXCOORD_0'] for m in g['meshes'] for q in m['primitives'] if 'TEXCOORD_0' in q['attributes']}:   # UV float32x2 -> uint16x2 when it stays inside the picture
    a=ac[i]; o=bv[a['bufferView']]['byteOffset']+a.get('byteOffset',0); v=np.frombuffer(B,'<f4',a['count']*2,o)
    if a['componentType']!=5126 or v.min()<0 or v.max()>1: continue
    new[a['bufferView']]=np.round(v*65535).astype('<u2').tobytes(); a.update(componentType=5123,normalized=True); a.pop('min',None); a.pop('max',None)
out=bytearray()
for i,v in enumerate(bv): d=new.get(i) or B[v['byteOffset']:v['byteOffset']+v['byteLength']]; v['byteOffset']=len(out); v['byteLength']=len(d); out+=d; out+=b'\0'*(-len(out)%4)
for k in('extensionsUsed','extensionsRequired'): g[k]=sorted(set(g.get(k,[]))|{'KHR_mesh_quantization'})
g['buffers'][0]['byteLength']=len(out); j=json.dumps(g,separators=(',',':')).encode(); j+=b' '*(-len(j)%4)
open(sys.argv[2],'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(out))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(out),b'BIN\0')+bytes(out)); print('web MB %.2f MiB %.2f'%(len(out)/1e6,len(out)/2**20))
