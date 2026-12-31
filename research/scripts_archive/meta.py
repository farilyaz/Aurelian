exec(open('ls.py').read().split('P=[(')[0])
import json
R=[x.strip() for x in ('w043_2026011217','w025_2025010863','w026_2025010854','w055_2025122611','w033_2026021913','w047_2026020613','w052_2026022705','w044_2026011522')]
S=[s for s in ls('PHerc0139/segments/')[0] if any(r in s for r in R)]
def f(s):
    z=s+'surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/'; o=[]
    a=json.loads(get(B+q.quote(z+'0/.zarray'))); K=[(k.split('/')[-1][-70:],int(n)//1000) for k,n in ls(s+'ink-detection/')[1]]
    return s.split('/')[2],a['shape'],a['chunks'],(a['compressor'] or {}).get('id'),K
with ThreadPoolExecutor(8) as e: [print(*r) for r in e.map(f,S)]
z=S[0]+'surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/'; print(get(B+q.quote(z+'.zattrs')).decode()[:900])
