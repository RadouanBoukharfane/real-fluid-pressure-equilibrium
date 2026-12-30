"""C: exactly PEP advection -> density bounds and entropy.  D: overpressure law, full Euler equations."""
import sys
from pep_fronts import *
from pep_fronts import _j
import central1d
from multiprocessing import Pool
from paths import res,NPROC
N=120
def C(a):
    T1,T2,q,w,mode,cfl=a;rA,rB=rh(T1,q),rh(T2,q);i=np.arange(N)
    f=lambda x:rB+(rA-rB)*(((x>30)&(x<90))*1. if w==0 else .5*(np.tanh((x-30)/w)-np.tanh((x-90)/w)))
    r=f(i+.5);r0=r;ph0=iso(r,q)[0].sum();S0=iso(r,q)[3].sum();os=0;pm=0;L=60;n=round(L/cfl)
    R=lambda v:(lambda o:(-(o[0]-_j(o[0])),o[4].min()))(flux(v,q,mode))
    for k in range(n):
        k1,p=R(r);pm=min(pm,p);v=r+cfl*k1;v=.75*r+.25*(v+cfl*R(v)[0]);r=r/3+2/3*(v+cfl*R(v)[0])
        if not np.isfinite(r).all() or r.min()<=0:return a,'crash',k*cfl
        os=max(os,(r.max()-rA)/(rA-rB),(rB-r.min())/(rA-rB))
    x=f((i+.5-L)%N);sc=(rA-rB);return a,os,np.sqrt(((r-x)**2).mean())/sc,(iso(r,q)[0].sum()-ph0)/abs(ph0),(iso(r,q)[3].sum()-S0)/abs(S0),pm/(sc*297)
def Dd(a):
    T1,T2,q,m=a;rA,rB=rh(T1,q),rh(T2,q);i=np.arange(N);r=np.where((i>=30)&(i<90),rA,rB);T=Tp(r,q+0*r);u=100.
    U=np.array([r,r*u,r*en(r,T)+r*u*u/2]);IA,IB=[x*en(x,Tp(x,q)) for x in(rA,rB)];ch=lambda r:IB+(IA-IB)*(r-rB)/(rA-rB);dt=.2/np.max(u+np.sqrt(c2f(r,T)));o=[]
    def R(U,T):
        k,T=central1d.rhs(U,T,1.,'keep' if m=='LLF' else m,0)
        if m=='LLF':
            lam=np.max(abs(U[1]/U[0])+np.sqrt(c2f(U[0],T)));k=k+lam/2*(np.roll(U,-1,1)-2*U+np.roll(U,1,1))
        return k,T
    for n in range(1,401):
        k,T=R(U,T);V=U+dt*k;k,T=R(V,T);V=.75*U+.25*(V+dt*k);k,T=R(V,T);U=U/3+2/3*(V+dt*k)
        if not np.isfinite(U).all():o.append((n,'crash'));break
        if n in(5,40,400):
            r=U[0];v=U[1]/r;I=U[2]-r*v*v/2;T=TeF(r,I/r,T);ph=r*en(r,Tp(r,q+0*r));D_=(ch(r)-ph).sum();K=(r*(v-u)**2/2).sum();X=(I-ph).sum();p=P(r,T)
            o.append((n,float(D_),float(X+K-D_)/abs(D_),float(K/D_),float((p/q-1).max()),float((p/q-1).min()),float((abs(p-q)/Gam(r,T)).sum()/abs(D_)),float((r.max()-rA)/(rA-rB))))
    return a,o
if __name__=='__main__':
    J=[(*c,w,m,.05) for c in((100,150,4e6),(120,230,1e7),(180,280,4e6)) for w in(0,1,2,4) for m in('P2','P4','ES')]+[(120,230,1e7,0,'P2',.025)]
    K=[(*c,m) for c in((100,150,4e6),(120,230,1e7),(180,280,4e6),(100,200,4e6)) for m in('LLF','apec')]
    with Pool(NPROC) as p:
        a=p.map_async(C,J,chunksize=1);b=p.map_async(Dd,K,chunksize=1)
        print('C. T1 T2 p width scheme cfl | overshoot/jump | err L2 | drift of sum phi | dS/S | min local Pi_j')
        for x in a.get():print(' ',x[0],'|',*[f'{y:.2e}' if not isinstance(y,str) else y for y in x[1:]])
        print('D. n | D=sum(chord-phi) | identity residual | K/D | dp+ | dp- | sum|dp|/Gam / |D| | overshoot')
        for x in b.get():
            print(' ',x[0])
            for y in x[1]:print('    ',*[f'{z:.2e}' if isinstance(z,float) else z for z in y])
