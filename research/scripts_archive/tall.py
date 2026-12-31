# neighbours straight above and below a searched spot (along the scroll's height, where sheets run straightest), 200 voxels of overlap: seeds_PHercT<spot>.json
import json,sys,numpy as np
O={}
for a in sys.argv[1:]:
    s,i=a.split('_'); J=json.load(open(f'seeds_PHerc{s}.json')); r=J['seeds'][int(i)]; t2=np.array(r['t2']); L=[]
    for g in(-1,1): q=dict(r); q['c']=(np.array(r['c'])+g*1100*t2).tolist(); L.append(q)
    json.dump(dict(path=J['path'],seeds=L),open(f'seeds_PHercT{s}x{i}.json','w')); O[f'PHercT{s}x{i}']='PHerc'+s
json.dump(O,open('tallmap.json','w')); print(O)
