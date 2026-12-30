"""Shock (p2/p0=2) on an N2 contact, gas 230 K -> dense 120 K at 10 MPa, 1D, Peng-Robinson; reference: exact Riemann problem.
Schemes: HLLC, DF, WENO5 (M cells) and active-flux type PAMPA (M/2 cells + M/2 points, hence M unknowns). PAMPA-B: local return to first order if the density
leaves the local extrema of the previous stage (tolerance 1e-3 of the jump) or if p<=0. Boundaries: 12 cells frozen at each step (uniform states).
usage: shock_contact.py M [w in unknowns]"""
import sys, json, numpy as np
from scipy.optimize import brentq
from contact1d import rhsU,df_step
from active_flux import pv,cons,split,_j2,en,Tp,TeF,P,c2f,rh,j_
from paths import res,NPROC
q0=1e7;tp=lambda r,p:float(np.ravel(Tp(np.array([r]),np.array([p])))[0]);ee=lambda r,p:float(np.ravel(en(np.array([r]),np.array([tp(r,p)])))[0])
def hug(r1,p1,p2):
    e1=ee(r1,p1);return brentq(lambda r:ee(r,p2)-e1-.5*(p1+p2)*(1/r1-1/r),r1*(1+1e-12),r1*1.6) if p2>p1 else r1
rA,rB=float(rh(120.,q0)),float(rh(230.,q0))
p2=2*q0;r2=hug(rB,q0,p2);us=np.sqrt((p2-q0)/rB/(1-rB/r2));u2=us*(1-rB/r2)
g=lambda ps:u2-np.sqrt((ps-p2)*(1/r2-1/hug(r2,p2,ps)))-np.sqrt((ps-q0)*(1/rA-1/hug(rA,q0,ps)))
ps=brentq(g,p2*(1+1e-9),4*q0);rl,rr=hug(r2,p2,ps),hug(rA,q0,ps);ustar=np.sqrt((ps-q0)*(1/rA-1/rr))
sR=ustar/(1-rA/rr);sL=u2-(ustar-u2)/(r2/rl-1)*-1 if 0 else (rl*ustar-r2*u2)/(rl-r2)
X0,XS,TI=.5,.4,None;ti=(X0-XS)/us;tf=ti+.3/sR
def exact(x,t):
    if t<ti:c=[x<XS+us*t,x<X0,x>=X0];v=[(r2,u2,p2),(rB,0.,q0),(rA,0.,q0)]
    else:d=t-ti;c=[x<X0+sL*d,x<X0+ustar*d,x<X0+sR*d,x>=X0+sR*d];v=[(r2,u2,p2),(rl,ustar,ps),(rr,ustar,ps),(rA,0.,q0)]
    return np.array([np.select(c,[z[k] for z in v]) for k in range(3)])
def init(x,w):
    """contact: tanh of thickness w (length); shock: jump"""
    r=rB+(rA-rB)*.5*(1+np.tanh((x-X0)/w));s=x<XS;return np.array([np.where(s,r2,r),np.where(s,u2,0.),np.where(s,p2,q0)])
def run(a):
    sch,M,wi=a;pam=sch.startswith('PAMPA');N=M//2 if pam else M;h=1/N;w=wi/M;x=(np.arange(N)+.5)*h;xp=x+h/2;nf=12
    gl,wg=np.polynomial.legendre.leggauss(8);U=sum(c*cons(init(x+z*h/2,w)) for z,c in zip(gl,wg))/2
    V=init(xp-1e-12,w);U0,V0=U.copy(),V.copy();v,Tm=pv(U,Tp(U[0],init(x,w)[2]));B=sch.endswith('B');tol=1e-3*(rA-rB);nb=0
    FL=np.array([r2*u2,r2*u2**2+p2,(r2*(ee(r2,p2)+u2**2/2)+p2)*u2]);FR=np.array([0,q0,0.])
    def loc(q,*o):
        z=[q,_j2(q[None])[0],np.roll(q,-1)]+[k for y in o for k in y];return np.min(z,0)-tol,np.max(z,0)+tol
    def step(U,V,Tm,k):
        nonlocal nb
        def go(o3):
            vb,_=pv(U,Tm);C=1.5*U-(cons(V)+cons(_j2(V)))/4
            if o3:
                vc,_=pv(C,Tm);vc=np.where(np.isfinite(vc).all(0)&(C[0]>0),vc,vb)
            else:vc=vb
            L,R=_j2(V),np.roll(V,-1,1);cl,cr=vc,np.roll(vc,-1,1)
            if o3:dp=2*(cr/3+V/2-cl+L/6);dm=2*(-R/6+cr-V/2-cl/3)
            else:dp=2*(V-cl);dm=2*(cr-V)
            return V-k*split(V,dp,dm)
        W=cons(V);F=np.array([W[1],W[1]*V[1]+V[2],(W[2]+V[2])*V[1]]);Vn=go(1);Un=U-k*(F-_j2(F))
        if B:
            lo,hi=loc(V[0],(U[0],np.roll(U[0],-1)));b=~((Vn[0]>=lo)&(Vn[0]<=hi)&(Vn[2]>0));Vn=np.where(b,go(0),Vn);nb+=int(b[nf:-nf].sum())
            v,_=pv(U,Tm);G=np.array([U[1],U[1]*v[1]+v[2],(U[2]+v[2])*v[1]]);c=abs(v[1])+np.sqrt(c2f(U[0],TeF(U[0],U[2]/U[0]-v[1]**2/2,Tm)))
            Fl=(G+np.roll(G,-1,1))/2-np.maximum(c,j_(c))/2*(np.roll(U,-1,1)-U);fl=np.zeros(N,bool);lo,hi=loc(U[0],(V[0],np.roll(V[0],1)))
            for _ in range(50):
                vv,_=pv(Un,Tm);b=~((Un[0]>=lo)&(Un[0]<=hi)&(vv[2]>0))&~fl
                if not b.any():break
                nb+=int(b[nf:-nf].sum());fl|=b;Un=U-k*(lambda H:H-_j2(H))(np.where(fl|j_(fl),Fl,F))
        return Un,Vn
    t=0.;n=0;bad=None;pmx=0;pmn=9e9
    with np.errstate(all='ignore'):
        while t<tf*(1-1e-12):
            c=np.max(abs(U[1]/U[0])+np.sqrt(c2f(U[0],Tm)));k=min((.2 if pam else .4)/c,(tf-t)/h)
            if not k>0:bad=t/tf;break
            if pam:
                U1,V1=step(U,V,Tm,k);U2,V2=step(U1,V1,Tm,k);U2,V2=.75*U+.25*U2,.75*V+.25*V2;U3,V3=step(U2,V2,Tm,k);Un,Vn=U/3+2/3*U3,V/3+2/3*V3
                for s in(slice(0,nf),slice(-nf,None)):Vn[:,s]=V0[:,s]
                if not(np.isfinite(Vn).all() and Vn[0].min()>0 and Vn[2].min()>0):bad=t/tf;break
                V=Vn
            elif sch=='DF':Un,_=df_step(U,Tm,k)
            else:
                f,_=rhsU(U,Tm,sch);Y=U+k*f;f,_=rhsU(Y,Tm,sch);Y=.75*U+.25*(Y+k*f);f,_=rhsU(Y,Tm,sch);Un=U/3+2/3*(Y+k*f)
            for s in(slice(0,nf),slice(-nf,None)):Un[:,s]=U0[:,s]
            if not(np.isfinite(Un).all() and Un[0].min()>0):bad=t/tf;break
            v,Tn=pv(Un,Tm)
            if not(np.isfinite(v).all() and v[2].min()>0):bad=t/tf;break
            U,Tm=Un,Tn;t+=k*h;n+=1;z=V[2] if pam else v[2];pmx=max(pmx,z.max());pmn=min(pmn,z.min())
    if bad is not None:return dict(a=a,bad=float(bad),n=n)
    d=tf-ti;o=dict(a=a,bad=None,n=n,nb=nb,defect=((U-U0).sum(1)*h-tf*(FL-FR)).tolist(),pmax=pmx/ps,pmin=pmn/q0)
    for nom,X,Z in(('avg',x,v),)+((('pts',xp,V),) if pam else()):
        e=exact(X,tf);xc=X0+ustar*d;win=(X>X0+sL*d+.05)&(X<X0+sR*d-.05);nc=win&(abs(X-xc)<.05)
        s=(X>X0+ustar*d+.02);m=.5*(ps+q0);i=np.where(s&(Z[2]>m))[0][-1];xs=X[i]+(Z[2][i]-m)/(Z[2][i]-Z[2][i+1])*(X[1]-X[0])
        o[nom]=dict(L1r=float(abs(Z[0]-e[0]).mean()/(rA-rB)*100),L1p=float(abs(Z[2]-e[2]).mean()/q0*100),pc=float(abs(Z[2][nc]/ps-1).max()*100),pp=float((Z[2][win&~nc].mean()/ps-1)*100),dxs=float((xs-X0-sR*d)*M),
          mel=float(((Z[0]>rl+.1*(rr-rl))&(Z[0]<rl+.9*(rr-rl))&(abs(X-xc)<.1)).sum()*(X[1]-X[0])*M))
    np.savez(res(f'shock_contact/{sch}_{M}_{wi:g}.npz'),x=x,v=v,xp=xp,V=V);return o
if __name__=='__main__':
    from multiprocessing import Pool
    X=np.linspace(0,1,20001);np.savetxt(res('shock_contact/exact.txt'),np.c_[X,exact(X,tf)[2]/q0],fmt='%g')   # exact pressure at the final time
    M=int(sys.argv[1]);w=float(sys.argv[2]) if len(sys.argv)>2 else 2.
    print(f'exact p*/p0 {ps/q0:.4f} u* {ustar:.2f} rl {rl:.2f} rr {rr:.2f} us {us:.1f} sR {sR:.1f} sL {sL:.1f} | residual {g(ps):.1e} | M {M} w {w}')
    with Pool(NPROC) as p:R=p.map(run,[(s,M,w) for s in('PAMPA-B','PAMPA','WENO5','HLLC','DF')],chunksize=1)
    json.dump(R,open(res(f'shock_contact/{M}_{w:g}.json'),'w'))
    for o in R:
        print(o['a'][0],'STOPPED t/tf %.3f'%o['bad'] if o['bad'] is not None else 'pmax/p* %.4f pmin/p0 %.4f defect E/(p0) %.2e mass %.0e returns %d steps %d | '%(o['pmax'],o['pmin'],o['defect'][2]/q0,o['defect'][0]/rA,o['nb'],o['n'])+' | '.join(k+' '+' '.join(f'{a} {b:.3g}' for a,b in o[k].items()) for k in('avg','pts') if k in o))
