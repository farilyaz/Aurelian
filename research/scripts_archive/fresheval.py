import re,numpy as np
A=[]
for l in open('bg/fresh_run.txt'):
    m=re.search(r'^(\d+) (\S+) area ([\d.]+) .*compared (\d+) on same sheet ([\d.]+) off>8 ([\d.]+)',l)
    if m: A.append([int(m[1]),float(m[3]),int(m[4]),float(m[5]),float(m[6])])
A=np.array(A); print(A); w=A[:,2]/A[:,2].sum(); print('pooled same sheet %.3f off>8 %.3f | pieces >=.85: %d of %d | median area %.2f'%((w*A[:,3]).sum(),(w*A[:,4]).sum(),(A[:,3]>=.85).sum(),len(A),np.median(A[:,1])))
