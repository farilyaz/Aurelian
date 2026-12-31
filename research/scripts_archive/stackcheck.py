# standard check: peak over +/-10 layers. Letters stay separate; a sheet boundary fills in solid. Reports solidity = share of lit area in pieces larger than 6 mm2.
import sys,glob,numpy as np
from scipy.ndimage import label
def run(k):
    A={int(a[-7:-4]):np.load(a)['f'] for a in sorted(glob.glob(f'sa/{k}_[0-9]*.npz'))}; R=[]
    for l in A:
        if l-10 in A and l+10 in A:
            m=np.max([A[q] for q in range(l-10,l+11,5)],0)>153; L,n=label(m[::2,::2]); s=np.bincount(L.ravel())[1:]*4*(.00936**2) if n else np.zeros(1); st=(s>.4)&(s<6); R.append((int(st.sum()),round(float(s[s>=6].sum()/max(s.sum(),1e-9)),2),l))
    R.sort(reverse=True); b=[r for r in R if r[1]<.35][:4]; print(f'{k}: median solid share {np.median([r[1] for r in R]):.2f} | depths with most separate letter-sized marks (count, solid share, depth):',b,flush=True)
for k in sys.argv[1:]: run(k)
