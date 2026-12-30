"""slim.py file.glb : skin weights float32 -> uint8 (sum kept at 255), joints to uint8 where possible, buffer rebuilt"""
import json,struct,sys,numpy as np
def slim(p):
    b=open(p,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; g=json.loads(b[20:20+n]); B=b[28+n:]; bv=g['bufferViews']; ac=g['accessors']; new={}
    ids={'W':set(),'J':set()}
    for m in g['meshes']:
        for q in m['primitives']:
            for k,v in q['attributes'].items():
                if k=='WEIGHTS_0': ids['W'].add(v)
                if k=='JOINTS_0': ids['J'].add(v)
    for i in ids['W']:
        a=ac[i]
        if a['componentType']!=5126: continue
        o=bv[a['bufferView']].get('byteOffset',0)+a.get('byteOffset',0); w=np.frombuffer(B,'<f4',a['count']*4,o).reshape(-1,4); w=w/np.maximum(w.sum(1,keepdims=True),1e-9)
        q=np.floor(w*255).astype(int); r=255-q.sum(1); q[np.arange(len(q)),w.argmax(1)]+=r; new[a['bufferView']]=q.astype('u1').tobytes(); a.update(componentType=5121,normalized=True); a.pop('min',None); a.pop('max',None)
    for i in ids['J']:
        a=ac[i]
        if a['componentType']!=5123: continue
        o=bv[a['bufferView']].get('byteOffset',0)+a.get('byteOffset',0); j=np.frombuffer(B,'<u2',a['count']*4,o)
        if j.max()<256: new[a['bufferView']]=j.astype('u1').tobytes(); a['componentType']=5121
    out=bytearray()
    for i,v in enumerate(bv):
        d=new.get(i) or B[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]; v['byteOffset']=len(out); v['byteLength']=len(d); out+=d; out+=b'\0'*(-len(out)%4)
    g['buffers'][0]['byteLength']=len(out); j=json.dumps(g,separators=(',',':')).encode(); j+=b' '*(-len(j)%4)
    open(p,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(out))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(out),b'BIN\0')+bytes(out))
    im=sum(bv[i['bufferView']]['byteLength'] for i in g.get('images',[])); print('glb MB %.1f images %.1f'%((28+len(j)+len(out))/1e6,im/1e6),'anims',[ (a['name'],len(a['channels'])) for a in g['animations']],'joints',[len(s['joints']) for s in g['skins']][:3],len(g['skins']))
if __name__=='__main__': slim(sys.argv[1])
