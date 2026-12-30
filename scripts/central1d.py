"""Second-order central fluxes in 1D (keep: arithmetic; apec: Terashima et al. 2025; ME: nearly PEP, corrected mass and energy fluxes)."""
import sys, time
from eos import *
from scipy.optimize import brentq
CAP=1e9
C0=0. # shift of the energy reference
def Lp(r): return -1/(1+2*b*r-(b*r)**2)
def en(r,T): return e(r,T)+C0
def pr(r,T):
    D=1+2*b*r-(b*r)**2;A=a(T)[0]
    return R*T/(1-b*r)**2-A*(2*r*D-r*r*(2*b-2*b*b*r))/D**2
def eps(r,T):
    A,A1,_=a(T);return en(r,T)+r*(A-T*A1)*Lp(r)-r*cv(r,T)*pr(r,T)/pT(r,T)
def Gam(r,T): return pT(r,T)/(r*cv(r,T))
def c2f(r,T): return pr(r,T)+T*pT(r,T)**2/(r*r*cv(r,T))
def TeF(r,ei,T):
    for _ in range(30):
        d=(en(r,T)-ei)/cv(r,T);T=np.clip(T-d,20,3000)
        if not np.max(abs(d))>1e-9:break
    return T
def corr(rL,rR,pm,mode,mu):
    """increment (d_rho,d_rhoe) of the APEC flux/u; minimises the two pressure derivatives at the mean p"""
    TL,TR=Tp(rL,pm),Tp(rR,pm);eL,eR=eps(rL,TL),eps(rR,TR);gL,gR=rL*en(rL,TL),rR*en(rR,TR)
    D=rR-rL;r=(gR-gL)/2-(eL+eR)/4*D;de=eR-eL;w=Gam(rL,TL)**2;wR=Gam(rR,TR)**2
    if mode=='G2':
        def al(q):
            h=1e-4*q;return (eps(q+h,Tp(q+h,pm))-eps(q-h,Tp(q-h,pm)))/(2*h)
        g=D/(2*3**.5);m=(rL+rR)/2;A1,A2=al(m-g),al(m+g);sm=A1+A2
        dr=np.where(abs(D)<1e-7*m,0,g*(A2-A1)/np.where(sm==0,1e-300,sm));dr=np.clip(dr,-CAP*abs(D),CAP*abs(D))
        return dr,(eL+eR)/2*dr
    if mode=='E':dr=0*D
    else:
        rm=(rL+rR)/2;em=eps(rm,Tp(rm,pm));E2=(em-eL)**2+(eR-em)**2
        dr=-2*r*de/(de**2+mu*E2+1e-6*abs(1.))   # 1e-6 (J/kg)^2 : avoids 0/0
    dr=np.clip(dr,-CAP*abs(D),CAP*abs(D))
    X=de*dr+2*r;A=X*wR/(w+wR)
    return dr,A+eL*dr-r
def rhs(U,T,dx,mode,mu):
    r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T);j=lambda q:np.roll(q,-1)
    ra=(r+j(r))/2;ua=(u+j(u))/2;re=r*en(r,T);Ie=(re+j(re))/2
    if mode!='keep':E=eps(r,T);Ie=Ie-.25*(j(E)-E)*(j(r)-r)
    if mode in('E','ME','G2'):d,f=corr(r,j(r),(p+j(p))/2,mode,mu);ra=ra+d;Ie=Ie+f
    F=np.array([ra*ua,ra*ua*ua+(p+j(p))/2,ra*ua*u*j(u)/2+Ie*ua+(p*j(u)+j(p)*u)/2])
    return -(F-np.roll(F,1,1))/dx,T
p0=4e6;u0=100.
def rho_of(T):return brentq(lambda r:P(r,T)-p0,1,1100)
def init(N,wd,T1,T2):
    x=(np.arange(N)+.5)/N;rl,rg=rho_of(T1),rho_of(T2)
    return rg+(rl-rg)*.5*(np.tanh((x-.25)/wd)-np.tanh((x-.75)/wd))
def sim(N,wd,mode,mu,per,T1=100,T2=200,tmax=100):
    dx=1/N;ri=init(N,wd,T1,T2);r=ri;T=Tp(r,p0+0*r);U=np.array([r,r*u0,r*en(r,T)+r*u0**2/2]);U0=U.sum(1);S0=(r*s(r,T)).sum();t=0;tend=per/u0;n=0;ta=0;pk=0;tp=0;av=0;w0=time.time()
    while t<tend-1e-15:
        u=U[1]/U[0];dt=min(.3*dx/np.max(abs(u)+np.sqrt(c2f(U[0],T))),tend-t)
        if not dt>0:return f"CRASH at {t*u0:.2f} period, peak before {pk:.1e}"
        k,T=rhs(U,T,dx,mode,mu);V=U+dt*k;k,T=rhs(V,T,dx,mode,mu);V=.75*U+.25*(V+dt*k);k,T=rhs(V,T,dx,mode,mu);U=U/3+2/3*(V+dt*k);t+=dt
        r=U[0]
        if not(np.isfinite(U).all() and np.isfinite(T).all() and r.min()>0):return f"CRASH at {t*u0:.2f} period, peak before {pk:.1e}"
        n+=1
        if n%8==0:
            T=TeF(r,U[2]/r-(U[1]/r)**2/2,T);dp=P(r,T)/p0-1;m=np.max(abs(dp));av+=np.sqrt(np.mean(dp**2));ta+=1
            if m>pk:pk=m;tp=t*u0
        if time.time()-w0>tmax:return f"TIME LIMIT at {t*u0:.2f} period, peak {pk:.2e}"
    r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T)
    return f"dp_inf={np.max(abs(p-p0))/p0:.2e} dp_L2={np.sqrt(np.mean((p/p0-1)**2)):.2e} meanT_L2={av/ta:.2e} peak={pk:.2e}@{tp:.2f} drho_L2={np.sqrt(np.mean((r-ri)**2))/ri.max():.2e} du={np.max(abs(u-u0)):.1e} dS/S={((r*s(r,T)).sum()-S0)/abs(S0):.1e} cons={np.max(abs(U.sum(1)-U0)/abs(U0)):.0e} [{time.time()-w0:.0f}s]"
if __name__=='__main__':
    v=sys.argv;CAP=float(v.pop(1));print(' '.join(v[1:])+f' cap{CAP:g}'.ljust(36),sim(int(v[1]),float(v[2]),v[3],float(v[4]),float(v[5]),*(map(float,v[6:8]))),flush=True)
