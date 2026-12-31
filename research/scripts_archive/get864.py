import json,os,render as RR,urllib.parse as q,urllib.request as U
P=json.load(open('p864.json')) if os.path.exists('p864.json') else None
if P is None:
    m=json.load(open('meta/all.json'))['samples']; P=[]
    for s in ['PHerc0009B','PHerc0343P','PHerc1447']:
        for k,g in m[s]['segments'].items():
            A=[((x.get('origins') or [{}])[0].get('path',''),x['type']) for x in g.get('data') or [] if x.get('type')=='ink-detection']
            lo=[p for p,t in A if '8.64um' in p]; hi=[p for p,t in A if '8.64um' not in p and ('new_canon' in p)]
            if lo and hi: P.append((s,k,lo,hi,[]))
tot=0
for s,k,lo,hi,_ in P:
    W=[('argus',p) for p in lo if 'argus-v3' in p][:1]+[('ink9',p) for p in lo if 'ink9um' in p][:1]+[('rv4',p) for p in lo if 'reader-v4' in p][:1]+[('hi',p) for p in hi if '2.4' in p.split('-')[-9:][0] or 'new_canon' in p][:1]
    for t,p in W:
        fn=f'dl_864/{s}_{k}_{t}.tif'
        if not os.path.exists(fn):
            try: b=U.urlopen(U.Request(f'https://{RR.H}/'+q.quote(p),headers={'User-Agent':'research-script/1.0'}),timeout=60).read(120_000_000); open(fn,'wb').write(b); tot+=len(b)
            except Exception as e: print(s,k,t,repr(e)[:80])
print(len(P),'segments',round(tot/1e6),'MB')
