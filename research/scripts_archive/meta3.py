exec(open('ls.py').read().split('P=[(')[0])
import json,gzip
b=get(B+'metadata.min.json'); b=gzip.decompress(b) if b[:2]==b'\x1f\x8b' else b; m=json.loads(b); json.dump(m,open('meta/all.json','w')); s=json.dumps(m); print(len(s),type(m),list(m)[:10] if isinstance(m,dict) else '')
print(set(re.findall(r'"([A-Za-z_]*(?:transform|regist|align|affine|matrix)[A-Za-z_]*)"',s)))
def find(o,k,path=''):
    if isinstance(o,dict):
        for a,v in o.items():
            if k in str(a): yield path+'/'+a,v
            yield from find(v,k,path+'/'+a)
    elif isinstance(o,list):
        for i,v in enumerate(o):
            if isinstance(v,str) and k in v: yield path+f'[{i}]',v
            else: yield from find(v,k,path+f'[{i}]')
for x in ('20260319130212',):
    for p,v in list(find(m,x))[:6]: print(p,json.dumps(v)[:2500],'\n')
for p,v in list(find(m,'transform'))[:200]:
    if '1203' in p: print(p,json.dumps(v)[:600])
print(sorted({p.split('/')[-1] for p,_ in find(m,'transform')})[:20]); print([p for p,_ in find(m,'transform')][:6])
