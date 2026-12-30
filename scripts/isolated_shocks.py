"""Isolated shocks: defect (% of p0 per swept volume) against flux, order and CFL number; shock positions against CFL number and mesh; sensitivity to the mask."""
import sys, os, re, numpy as np
from paths import RESULTS,res
os.chdir(res('isolated_shocks/'))
def slope(f):
    """defect per unit swept volume: slope between t/te=.25 and .5"""
    L=open(f).read().splitlines();us,usg=float(re.search(r' us (\S+)',L[0])[1]),float(re.search(r'usg (\S+)',L[0])[1])
    d=[tuple(map(float,l.split()[:2])) for l in L if l[0]!='#'];a=min(d,key=lambda z:abs(z[0]-.25));b=d[-1]
    return (b[1]-a[1])/((b[0]-a[0])*us/usg)
P={}
for l in open('model.txt'):
    m=re.search(r'T1 (\d+) PR (\S+) g\*.*defect (\S+) %',l)
    if m:P['gas' if m[1]=='230' else 'dense',float(m[2])]=float(m[3])
P={(c,x):P[c,float(x)] for c,x in [('gas',x) for x in('1.1','1.25','1.5','2','2.5','4')]+[('dense',x) for x in('1.25','1.5','2','2.9814','4')]}
p=lambda f:slope(f) if '# FIN' in open(f).read() else float('nan')
out=['# state PR ; defect in % of p0 per swept volume: CFL .4 .1 .05 .025 ; limit ; model']
for (c,x),q in P.items():
    v=[p(f'flux_00_{c}_{x}_{k}.txt') for k in('.4','.1','.05','.025')];out.append(f'{c} {x} '+' '.join('%.4f'%z for z in v)+' %.4f %.4f'%(2*v[3]-v[2],q))
print('\n'.join(out));open('cfl_table.txt','w').write('\n'.join(out)+'\n')
for c,x in(('gas','2'),('dense','2.9814')):print('# mesh',c,x,'CFL .1: 400 cells %.4f, 1600 cells %.4f'%(p(f'flux_00_{c}_{x}_.1.txt'),p(f'pos_0_{c}_{x}_1600_.1.txt')))
print('# case PR | CFL .4 .2 .1 .05 .025 | limit (.05,.025) | limit (.1,.05) | prediction | limit/prediction')
for v,n in(('00','HLLC order 2'),('10','Rusanov order 2'),('01','HLLC order 1'),('11','Rusanov order 1')):
    print('#',n)
    for c in('gas 1.5','gas 2','gas 4','dense 1.5','dense 2','dense 2.9814','dense 4'):
        k=tuple(c.split());x=[p(f'flux_{v}_{k[0]}_{k[1]}_{q}.txt') for q in('.4','.2','.1','.05','.025')];l=2*x[4]-x[3]
        print(c,' '.join('%.4f'%z for z in x),'| %.4f %.4f | %.4f %.3f'%(l,2*x[3]-x[2],P[k],l/P[k]))
usg=443.67;US={('gas','2'):443.67,('gas','4'):612.16,('dense','2.9814'):553.91,('dense','4'):596.73}
def xs(f,ph,pb):
    z=np.loadtxt(f);p=z[:,3]/1e7;i=np.where(p>(ph+pb)/2)[0][-1];return z[i,0]+(p[i]-(ph+pb)/2)/(p[i]-p[i+1])*(z[1,0]-z[0,0])
print('# position: error in % of the distance; columns CFL .4 .2 .1 .05 with 400 cells | with 1600 cells')
for c,q in list(US)+[('planar','2')]:
    if c=='planar':L=(.5-.23)*553.91/usg;x0=.35;ph=2.9814
    else:L=.5*US[c,q]/usg;x0=.12;ph=float(q)
    for s in(0,1):print(c,q,('DF','SG')[s],' | '.join(' '.join('%+.2f'%((xs(f'pos_{s}_{c}_{q}_{n}_{k}.dat',ph,1)-x0-L)/L*100) for k in('.4','.2','.1','.05')) for n in(400,1600)))
print('# mask: defect away from shocks (% p0V), thresholds 1,3,9 m/s ; near shocks')
for n in(256,512,1024):
    for l in(2,4,8,16):
        f=f'../shock_drop/mask_{n}_{l}.txt'
        if os.path.exists(f) and '# FIN' in open(f).read():
            z=[float(x) for x in open(f).read().splitlines()[-2].replace('|','').split()];print(n,l,' '.join('%.3f'%sum(z[3+6*k:6+6*k]) for k in range(3)),'|',' '.join('%.3f'%sum(z[6+6*k:9+6*k]) for k in range(3)))
if os.path.exists('sgflux_00_gas_2_.025.txt'):
    print('# limit CFL->0 of the defect: DF then corrected (SG), for HLLC2, Rusanov2, HLLC1, Rusanov1')
    for c in('gas 1.5','gas 2','gas 4','dense 1.5','dense 2','dense 2.9814','dense 4'):
        k=c.replace(' ','_');L=lambda pre,v:2*p(f'{pre}_{v}_{k}_.025.txt')-p(f'{pre}_{v}_{k}_.05.txt')
        print(c,' | '.join('%.3f %.3f'%(L('flux',v),L('sgflux',v)) for v in('00','10','01','11')))
