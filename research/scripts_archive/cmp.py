import json
m=json.load(open('meta/all.json'))['samples']
for s in 'PHerc0125 PHerc0175A PHerc0175B PHerc0191 PHerc0257 PHerc0268 PHerc0483A PHerc0483B PHerc0490A PHerc0490B PHerc0800 PHerc0813 PHerc0826 PHerc1203 PHerc1218 PHerc1545'.split():
    d=m.get(s,{}); V=d.get('volumes',{}); T=d.get('sample',{}).get('properties',{}).get('volume_transforms') or []
    print(s,[(k,v['properties'].get('pixel_size_um')) for k,v in V.items()],'segs',len(d.get('segments',{}) or {}),'tf',[{k:v for k,v in t.items() if k!='transforms'} for t in T])
t=[x for x in m['PHerc0125']['sample']['properties']['volume_transforms']][:1]; print(json.dumps(t)[:900])
