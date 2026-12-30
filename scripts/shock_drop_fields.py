"""Compares the final fields of the shock-drop case; writes shock_drop/L1.txt."""
import numpy as np, sys
from paths import res,NPROC
F={}
for n in(64,128,256,512,1024,2048):
    for s in('HLLC','DF','WENO5'):F[n,s]=np.fromfile(res(f'shock_drop/{n}_{s}.bin')).reshape(5,n,n)
co=lambda a,m:a.reshape(m,a.shape[0]//m,m,a.shape[1]//m).mean((1,3))
r0=F[2048,'HLLC'][0]
np.savetxt(res('shock_drop/L1.txt'),[[n]+[abs(F[n,'HLLC'][0]-F[n,s][0]).mean()/688.4356*100 for s in('DF','WENO5')] for n in(64,128,256,512,1024,2048)],fmt='%g',header='N L1(HLLC-DF) L1(HLLC-WENO5) in % of rho_A')
for n in(64,128,256,512,1024,2048):
    R={s:F[n,s] for s in('HLLC','DF','WENO5')};d=lambda a,b:abs(a-b).mean()/688.4*100
    k=(R['HLLC'][0]>260)&(R['HLLC'][0]<600)
    print(n,'L1 rho/rA %%: HLLC-DF %.3f HLLC-WENO %.3f'%(d(R['HLLC'][0],R['DF'][0]),d(R['HLLC'][0],R['WENO5'][0])),'| to HLLC2048',['%.3f'%d(R[s][0],co(r0,n)) for s in R],'| Tmean',['%.2f'%R[s][4].mean() for s in R],'pmean/p0',['%.4f'%(R[s][3].mean()/1e7) for s in R],'mixed fraction',['%.4f'%((R[s][0]>260)&(R[s][0]<600)).mean() for s in R])
    print('   mean T of the zone 260<r<600',['%.2f'%R[s][4][(R[s][0]>260)&(R[s][0]<600)].mean() for s in R])
for s in('64_DF','128_DF','256_DF','512_DF','1024_DF','2048_DF'):
    z=np.loadtxt(res(f'shock_drop/{s}.txt'));print(s,'defect at t/te .1 .2 .3 .5 .75 1 :',['%.4f'%np.interp(t,z[:,0],z[:,6]) for t in(.1,.2,.3,.5,.75,1)])
# corrected double flux (frozen stiffened gas): defects and distance to HLLC
der=lambda f:float(open(res(f)).read().splitlines()[-2].split()[1]);last=lambda f:np.loadtxt(res(f))[-1,6]*100;out=[]
for n in(64,128,256,512,1024):
    a,t=der(f'shock_drop/corrected_{n}.txt'),der(f'shock_drop/corrected_control_{n}.txt');A,B=last(f'shock_drop/{n}_DF.txt'),last(f'shock_drop/control_{n}_DF.txt')
    out.append([n,a,t,a-t,abs(np.fromfile(res(f'shock_drop/corrected_{n}.bin'),count=n*n)-F[n,'HLLC'][0].ravel()).mean()/688.4356*100,A,B,A-B,abs(F[n,'HLLC'][0]-F[n,'DF'][0]).mean()/688.4356*100])
np.savetxt(res('shock_drop/corrected.txt'),out,fmt='%g',header='N | corrected: defect with drop, control, difference, L1 to HLLC | double flux: same')
