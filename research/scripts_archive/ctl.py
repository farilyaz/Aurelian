exec(open('ls.py').read().split('P=[(')[0])
import os
def one(s): return [(k,int(n)) for k,n in ls(s+'ink-detection/')[1] if k.endswith('.tif')]
with ThreadPoolExecutor(8) as e: K=[x for r in e.map(one,ls('PHerc0139/segments/')[0]) for x in r]
import collections; print(collections.Counter((re.search(r'-(\d\.\d+um|\d+um)',k)[1], (re.search(r'(reader-v\d|argus-v\d|ink9um)',k) or [0,'other'])[1]) for k,n in K))
C=[(k,n) for k,n in K if re.search(r'reader-v\d|argus|ink9um',k)]; C.sort(key=lambda x:x[1]); by=collections.defaultdict(list); [by[k.split('/')[2]].append((k,n)) for k,n in C]
for s,v in sorted(by.items(),key=lambda x:sum(n for _,n in x[1]))[:6]: print(s,[(k[-60:],n//1000) for k,n in v])
s,v=min(by.items(),key=lambda x:(-len(x[1]),sum(n for _,n in x[1])))
def f(a):
    o='ctl/'+a[0].split('/')[-1]; os.path.exists(o) or open(o,'wb').write(get(B+q.quote(a[0]))); return o
if by:
    with ThreadPoolExecutor(4) as e: print(list(e.map(f,v)))
