exec(open('ls.py').read().split('P=[(')[0])
import json
def lst(p):
    D,K=ls(p); return [x.split('/')[-2]+'/' for x in D]+[k.split('/')[-1]+f' {int(n)//1000}k' for k,n in K]
print(lst('PHerc1203/'))
for z in ('20250820131727-9.362um-1.2m-113keV-masked','20260319130212-2.403um-0.2m-77keV-masked'):
    p=f'PHerc1203/volumes/{z}.zarr/'; print(z,lst(p))
    for f in ('.zattrs','metadata.json','meta.json','transform.json','2/.zarray'):
        try: print(f,get(B+p+f).decode()[:1500])
        except Exception as e: print(f,'-',getattr(e,'code',e))
m=json.loads(get(B+'metadata.min.json')); print(type(m),list(m)[:8] if isinstance(m,dict) else len(m))
s=json.dumps(m)
for x in ('20260319130212','20250820131727'):
    for i in [a.start() for a in re.finditer(x,s)][:3]: print('...',s[max(0,i-300):i+900],'\n')
print('transform' in s, set(re.findall(r'"([a-z_]*(?:transform|registr|align|affine)[a-z_]*)"',s)))
