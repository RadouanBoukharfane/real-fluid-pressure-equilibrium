"""Active-flux-type (PAMPA) scheme in 1D (Abgrall 2023, arXiv:2011.12572) on a transcritical N2 contact, Peng-Robinson.
Averages: (rho,rho u,E), conservative, flux f(point value). Points: (rho,u,p) in primitive form, J+ delta+ v + J- delta- v, third-order (15) or first-order (13) formulas.
 coupled: centre value from the average by Simpson's formula (eq. 5d); points: derivatives computed from the points only; suffix +B: local return to first order (LLF for the averages)
 if the density leaves its bounds or if p<=0. Separate diagnostics for averages and points.
usage: active_flux.py order | coupled | coupled+B | points | points+B"""
import sys, json, numpy as np
from pep_fronts import rh,j_,_j
from central1d import *
u0=100.
def pv(U,T):r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);return np.array([r,u,P(r,T)]),T
def cons(v):r,u,p=v;T=Tp(r,p);return np.array([r,r*u,r*(en(r,T)+u*u/2)])
def split(v,dp,dm):
    """J+ dp + J- dm in primitive variables (dp: left upwind, dm: right upwind)"""
    r,u,p=v;c=np.sqrt(c2f(r,Tp(r,p)));o=0
    for lam,l in((u-c,-1),(u,0),(u+c,1)):
        d=np.where(lam>0,dp,dm)
        if l==0:w=d[0]-d[2]/c**2;o=o+lam*np.array([w,0*w,0*w])
        else:a=(d[2]+l*r*c*d[1])/(2*c*c);o=o+lam*np.array([a,l*a*c/r,a*c*c])
    return o
def run(N,w,sch,tend,T1=120.,T2=230.,q=1e7,cfl=.2,amp=None):
    B='+B' in sch;m=sch.replace('+B','');rA,rB=rh(T1,q),rh(T2,q)
    if amp:f=lambda x:rB+(rA-rB)*(.5+.4*np.sin(2*np.pi*x/N))
    else:f=lambda x:rB+(rA-rB)*(((x%N>=N/4)&(x%N<3*N/4))*1. if w==0 else .5*(np.tanh((x-N/4)/w)-np.tanh((x-3*N/4)/w)))
    phi=lambda r:r*en(r,Tp(r,q+0*r));xp=np.arange(N)+1.;xc=xp-.5         # point j: right edge of cell j
    g,wg=np.polynomial.legendre.leggauss(6);av=lambda F,s=0.:sum(k*F(xc+z/2-s) for z,k in zip(g,wg))/2
    r=av(f);I=av(lambda x:phi(f(x)));U=np.array([r,r*u0,I+r*u0**2/2]);T=Tp(r,q+0*r);V=np.array([f(xp),u0+0*xp,q+0*xp])
    if w==0 and not amp:V[0]=f(xp-1e-9)
    fA,fB=phi(np.array([rA,rB]));ch=lambda r:fB+(fA-fB)*(r-rB)/(rA-rB);d0=(I-ch(r)).sum()
    lo,hi=rB-1e-9*rA,rA*(1+1e-9);S=dict(pm=0.,pp=0.,bm=0.,bp=0.,L1=1e9,nb=0,res=0.);t=0.;n=0;bad=None
    def step(U,V,T,dt):
        def go(o3):
            vb,_=pv(U,T)
            if o3 and m=='coupled':
                C=1.5*U-(cons(V)+cons(_j2(V)))/4;vc,_=pv(C,T)
            else:vc=vb
            L,R=_j2(V),np.roll(V,-1,1);cl,cr=vc,np.roll(vc,-1,1)
            if m=='points':
                if o3:LL=np.roll(V,2,1);RR=np.roll(V,-2,1);dp=(2*R+3*V-6*L+LL)/6;dm=-(2*L+3*V-6*R+RR)/6
                else:dp=V-L;dm=R-V
            elif o3:dp=2*(cr/3+V/2-cl+L/6);dm=2*(-R/6+cr-V/2-cl/3)
            else:dp=2*(V-cl);dm=2*(cr-V)
            return V-dt*split(V,dp,dm)
        W=cons(V);F=np.array([W[1],W[1]*V[1]+V[2],(W[2]+V[2])*V[1]]);Vn=go(1);Un=U-dt*(F-_j2(F))
        if B:
            Vl=go(0);k=~((Vn[0]>=lo)&(Vn[0]<=hi)&(Vn[2]>0));Vn=np.where(k,Vl,Vn);nb=k.sum()
            v,_=pv(U,T);G=np.array([U[1],U[1]*v[1]+v[2],(U[2]+v[2])*v[1]]);c=abs(v[1])+np.sqrt(c2f(U[0],TeF(U[0],U[2]/U[0]-v[1]**2/2,T)));Fl=(G+np.roll(G,-1,1))/2-np.maximum(c,j_(c))/2*(np.roll(U,-1,1)-U)
            fl=np.zeros(N,bool)
            for _ in range(N):
                vv,_=pv(Un,T);k=~((Un[0]>=lo)&(Un[0]<=hi)&(vv[2]>0))&~fl
                if not k.any():break
                nb+=k.sum();fl|=k;H=np.where(fl|j_(fl),Fl,F);Un=U-dt*(H-_j2(H))
            S['nb']+=int(nb)
        return Un,Vn
    while t<tend-1e-13:
        c=np.sqrt(np.max(np.maximum(c2f(U[0],T),0)));dt=min(cfl/(max(abs(V[1]).max(),u0)+c),tend-t)
        if not dt>0:bad=t*u0;break
        with np.errstate(all='ignore'):
            U1,V1=step(U,V,T,dt);U2,V2=step(U1,V1,T,dt);U2,V2=.75*U+.25*U2,.75*V+.25*V2;U3,V3=step(U2,V2,T,dt);Un,Vn=U/3+2/3*U3,V/3+2/3*V3
            ok=np.isfinite(Un).all() and np.isfinite(Vn).all() and Un[0].min()>0 and Vn[0].min()>0
            if ok:v,Tn=pv(Un,T);ok=np.isfinite(v).all() and Vn[2].min()>0
        if not ok:bad=t*u0;break
        U,V,T=Un,Vn,Tn;t+=dt;n+=1;J=rA-rB
        S['pm']=max(S['pm'],abs(v[2]/q-1).max());S['pp']=max(S['pp'],abs(V[2]/q-1).max())
        S['bm']=max(S['bm'],(U[0].max()-rA)/J,(rB-U[0].min())/J);S['bp']=max(S['bp'],(V[0].max()-rA)/J,(rB-V[0].min())/J)
        I=U[2]-.5*U[1]**2/U[0];ke=(.5*U[0]*(v[1]-u0)**2).sum()
        if w==0 and not amp:
            for s in(slice(0,N//2),slice(N//2,N)):
                th=(u0*t)%1;th=th if s.start else 1-th;D=abs(phi(np.array([rB+J*th]))-ch(rB+J*th))[0]
                if .02<th<.98:S['L1']=min(S['L1'],abs(I[s]-phi(U[0][s])).sum()/D)
        S['res']=abs(((I-ch(U[0])).sum()-d0+ke)/abs(q))
    ex=av(f,u0*t);S.update(bad=bad,n=n,cost=float((phi(U[0])-ch(U[0])).sum()/q),e_moy=float(abs(U[0]-ex).mean()/(rA-rB)),ecart=float(abs(1.5*U[0]-(V[0]+_j(V[0]))/4-f(xc-u0*t)).mean()/(rA-rB)),e_pt=float(abs(V[0]-f(xp-u0*t)).mean()/(rA-rB)));return S
def _j2(a):return np.roll(a,1,1)
if __name__=='__main__':
    if sys.argv[1]=='order':
        for m in('coupled','points'):
            e=[run(N,1,m,.25*N/u0/4,amp=1,cfl=.2) for N in(20,40,80)];print(m,'errors rho averages',['%.2e'%x['e_moy'] for x in e],'orders',['%.2f'%np.log2(a['e_moy']/b_['e_moy']) for a,b_ in zip(e,e[1:])],'max pressure',['%.1e'%x['pm'] for x in e])
    else:
        m=sys.argv[1]
        for w in(0,1,4):
            s=run(120,w,m,(8.3 if w==0 else 16.3)/u0,cfl=.3 if '+B' not in m else .2);print(f"{m:9s} w={w} | stopped {s['bad'] and round(s['bad'],2)} | pressure averages {100*s['pm']:.2f} % points {100*s['pp']:.2g} % | bounds averages {100*s['bm']:.2f} % points {100*s['bp']:.2f} % | min err/bound {s['L1']:.2f} | cost/p {s['cost']:.2f} | err rho avg {100*s['e_moy']:.2f} pts {100*s['e_pt']:.2f} | residual {s['res']:.0e} | returns {s['nb']}",flush=True)
