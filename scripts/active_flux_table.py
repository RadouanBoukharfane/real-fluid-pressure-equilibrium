"""Active-flux-type scheme against finite volumes at equal number of unknowns. usage: active_flux_table.py ref | scheme w"""
import sys;from active_flux import *
import json
from paths import res,NPROC
a=sys.argv[1]
if a=='ref':
    q=1e7;rA,rB=rh(120,q),rh(230,q);g,wg=np.polynomial.legendre.leggauss(8);x=np.arange(-60,60)+.5
    for w in(.5,1,2,4):
        pk=0
        for s in np.linspace(0,1,21):
            f=lambda y:rB+(rA-rB)*.5*(1-np.tanh((y-s)/w));z=[f(x+k/2) for k in g];r=sum(c*k for c,k in zip(wg,z))/2;I=sum(c*k*en(k,Tp(k,q+0*k)) for c,k in zip(wg,z))/2
            T=TeF(r,I/r,Tp(r,q+0*r));pk=max(pk,abs(P(r,T)/q-1).max())
        print('exact averages w=%g : pressure %.2f %%'%(w,100*pk))
    for x in json.load(open(res('contacts/contact1d_0.json'))):
        if x['a'][4] in('HLLC','WENO5','APEC'):print('finite volumes',x['a'][3:],'pressure %.2f %% bounds %.2f %%'%(100*x['pk'],100*x['os']),'err %.3f'%x['err'] if x['err'] else x['bad'])
else:
    w=float(sys.argv[2]);s=run(100,w,a,16.15/u0,cfl=.3 if '+B' not in a else .2);print(f"{a} w={w} stopped {s['bad']} | pressure avg {100*s['pm']:.2f} pts {100*s['pp']:.2g} | bounds avg {100*s['bm']:.2f} pts {100*s['bp']:.2f}")
