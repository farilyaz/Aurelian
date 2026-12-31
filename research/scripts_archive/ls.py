import urllib.request as u, urllib.parse as q, re, sys, json
from concurrent.futures import ThreadPoolExecutor
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def get(x): return u.urlopen(u.Request(x,headers={'User-Agent':'research-script/1.0'}),timeout=40).read()
def ls(p):
    s=get(B+'?list-type=2&delimiter=/&max-keys=1000&prefix='+q.quote(p)).decode(); return re.findall(r'<Prefix>([^<]+)</Prefix>',s)[1:], re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',s,re.S)
def walk(p,d):
    D,K=ls(p); o=[('  '*0+k,int(n)) for k,n in K]; o+=[(x,None) for x in D]
    if d>0:
        for x in D:
            if not re.search(r'\.zarr/$',x): o+=walk(x,d-1)
    return o
P=[(s+'/'+t,d) for s in ('PHerc0800','PHerc1203','PHerc0125') for t,d in (('segments/',2),('volumes/',0),('representations/',2))]+[('PHerc1447/segments/',0),('PHerc0139/segments/',0),('PHerc0139/volumes/',0)]
with ThreadPoolExecutor(8) as e:
    for (p,_),r in zip(P,e.map(lambda a:walk(*a),P)):
        print('##',p,len(r)); [print('  ',k,'' if n is None else f'{n/1e6:.2f}MB') for k,n in r[:42]]
