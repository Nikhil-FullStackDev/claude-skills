"""Rewrite emissive-only materials as KHR_materials_unlit base colour."""
import json,struct,sys
def convert(p):
    b=open(p,'rb').read();n=struct.unpack('<I',b[12:16])[0];g=json.loads(b[20:20+n]);rest=b[20+n:]
    for m in g['materials']:
        if 'KHR_materials_unlit' in m.get('extensions',{}): continue
        pb={'metallicFactor':0,'roughnessFactor':1}; t=m.pop('emissiveTexture',None); f=m.pop('emissiveFactor',[0,0,0]); m.pop('extensions',None)
        if t: pb['baseColorTexture']=t
        pb['baseColorFactor']=[1,1,1,1] if t else [*f,1]
        m['pbrMetallicRoughness']=pb; m['extensions']={'KHR_materials_unlit':{}}
    g['extensionsUsed']=sorted((set(g.get('extensionsUsed',[]))-{'KHR_materials_emissive_strength'})|{'KHR_materials_unlit'})
    j=json.dumps(g,separators=(',',':')).encode(); j+=b' '*(-len(j)%4)
    open(p,'wb').write(struct.pack('<4sII',b'glTF',2,20+len(j)+len(rest))+struct.pack('<I4s',len(j),b'JSON')+j+rest)
    print('unlit:',[m['name'] for m in g['materials']])
if __name__=='__main__': convert(sys.argv[1])
