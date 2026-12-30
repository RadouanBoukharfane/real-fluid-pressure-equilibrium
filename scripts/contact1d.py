"""Conservation / pressure / density bounds trade-off: N2 or CO2 contact advected at u=100 m/s, tanh fronts of w cells.
General balance (non-conservative schemes included): X = dD + dE - K, with
X=sum[I-phi(rho)] (spurious pressure), dD=change of sum(chord-phi) (spreading), dE=conservation error, K=kinetic term.
Everything is divided by max|chord-phi|: the unit is the 'mixed cell'.
usage: [FLUID=CO2] contact1d.py k ; k = 0..5 selects the pair of states (3, 4, 5 are CO2)"""
import sys, json, time
import central1d
from pep_fronts import *
from pep_fronts import _j
from paths import res,NPROC
N=160;L=32.3;u0=100.
def lim(q):
    a,b_=q-_j(q),j_(q)-q;return np.where(a*b_>0,2*a*b_/np.where(a*b_>0,a+b_,1),0)
def recon(r,u,p):
    o=[]
    for q in(r,u,p):
        d=lim(q)/2;o.append((q+d,j_(q-d)))
    return o
def hllc(W,El,Er,cl,cr):
    (rl,rr),(ul,ur),(pl,pr_)=W;Sl=np.minimum(ul-cl,ur-cr);Sr=np.maximum(ul+cl,ur+cr)
    Ss=(pr_-pl+rl*ul*(Sl-ul)-rr*ur*(Sr-ur))/(rl*(Sl-ul)-rr*(Sr-ur))
    def side(r,u,p,E,S):
        U=np.array([r,r*u,E]);F=np.array([r*u,r*u*u+p,(E+p)*u]);f=r*(S-u)/(S-Ss)
        return F,F+S*(np.array([f,f*Ss,f*(E/r+(Ss-u)*(Ss+p/(r*(S-u))))])-U)
    Fl,Gl=side(rl,ul,pl,El,Sl);Fr,Gr=side(rr,ur,pr_,Er,Sr)
    return np.where(Sl>=0,Fl,np.where(Ss>=0,Gl,np.where(Sr>=0,Gr,Fr)))
def snd(r,T):return np.sqrt(c2f(r,T))
def weno_f(F,U,lam):
    def rec(v):
        a,b_,c,d,e_=v;p=[(2*a-7*b_+11*c)/6,(-b_+5*c+2*d)/6,(2*c+5*d-e_)/6]
        B=[13/12*(a-2*b_+c)**2+.25*(a-4*b_+3*c)**2,13/12*(b_-2*c+d)**2+.25*(b_-d)**2,13/12*(c-2*d+e_)**2+.25*(3*c-4*d+e_)**2]
        ep=1e-6*np.max(abs(v),axis=(0,2),keepdims=True)[0]**2;al=[g/(ep+x)**2 for g,x in zip((.1,.6,.3),B)];return sum(x*y for x,y in zip(al,p))/sum(al)
    R=lambda q,k:np.roll(q,-k,1);Fp,Fm=(F+lam*U)/2,(F-lam*U)/2
    return rec(np.array([R(Fp,k) for k in(-2,-1,0,1,2)]))+rec(np.array([R(Fm,k) for k in(3,2,1,0,-1)]))
def rhsU(U,T,m):
    if m=='APEC':return central1d.rhs(U,T,1.,'apec',0)
    r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T);F=np.array([U[1],U[1]*u+p,(U[2]+p)*u])
    if m=='LLF':
        l=abs(u)+snd(r,T);H=(F+np.roll(F,-1,1))/2-np.maximum(l,j_(l))/2*(np.roll(U,-1,1)-U)
    elif m=='WENO5':H=weno_f(F,U,np.max(abs(u)+snd(r,T)))
    else:
        W=recon(r,u,p);E=[];c=[]
        for k in(0,1):
            t=Tp(W[0][k],W[2][k]);E.append(W[0][k]*(en(W[0][k],t)+W[1][k]**2/2));c.append(snd(W[0][k],t))
        H=hllc(W,*E,*c)
    return -(H-np.roll(H,1,1)),T
def df_step(U,T,dt):
    r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T);g=r*c2f(r,T)/p;e0=en(r,T)-p/(r*(g-1));V=U
    def R(V):
        r=V[0];u=V[1]/r;p=(g-1)*(V[2]-r*u*u/2-r*e0);W=recon(r,u,p);(rl,rr),(ul,ur),(pl,pr_)=W
        cl,cr=np.sqrt(g*pl/rl),np.sqrt(j_(g)*pr_/rr);EE=lambda G,z:[W[2][k]/(G-1)+W[0][k]*(z+W[1][k]**2/2) for k in(0,1)]
        Hl=hllc(W,*EE(g,e0),cl,cr);Hr=hllc(W,*EE(j_(g),j_(e0)),cl,cr);return -(Hl-np.roll(Hr,1,1))
    V=U+dt*R(U);V=.75*U+.25*(V+dt*R(V));V=U/3+2/3*(V+dt*R(V));r=V[0];u=V[1]/r;p=(g-1)*(V[2]-r*u*u/2-r*e0);T=Tp(r,p)
    return np.array([r,r*u,r*en(r,T)+r*u*u/2]),T
def run(a):
    T1,T2,q,w,m=a;t0=time.time();rA,rB=rh(T1,q),rh(T2,q);i=np.arange(N)+.5
    f=lambda x:rB+(rA-rB)*(((x>40)&(x<120))*1. if w==0 else .5*(np.tanh((x-40)/w)-np.tanh((x-120)/w)))
    r=f(i);T=Tp(r,q+0*r);fA,fB=iso(np.array([rA,rB]),q)[0];ch=lambda r:fB+(fA-fB)*(r-rB)/(rA-rB);phi=lambda r:r*en(r,Tp(r,q+0*r))
    x=np.linspace(rB,rA,400);ref=np.max(abs(ch(x)-phi(x)));d0=(ch(r)-phi(r)).sum();U=np.array([r,r*u0,r*en(r,T)+r*u0**2/2]);E0=U.sum(1)
    hist=[];os=0;pk=0;t=0.;n=0;tend=L/u0;nx=1.;bad=None
    if m=='PEP4':
        c=.05
        R=lambda v:-(lambda Z:Z-_j(Z))(flux(v,q,'P4')[0])
        for k in range(round(L/c)):
            v=r+c*R(r);v=.75*r+.25*(v+c*R(v));r=r/3+2/3*(v+c*R(v));n+=1
            if not(np.isfinite(r).all() and r.min()>0 and r.max()<1100):bad=(k+1)*c;break
            os=max(os,(r.max()-rA)/(rA-rB),(rB-r.min())/(rA-rB))
        ex=np.roll(f((i-L+N)%N),0);return dict(a=a,bad=bad,os=os,pk=0.,err=float(np.sqrt(((r-ex)**2).sum())/(rA-rB)) if not bad else None,hist=[],n=n,s=time.time()-t0)
    while t<tend-1e-14:
        dt=min(.4/np.max(abs(U[1]/U[0])+snd(U[0],T)),tend-t)
        if not dt>0:bad=t*u0;break
        if m=='DF':U1,T=df_step(U,T,dt)
        else:
            k,T=rhsU(U,T,m);V=U+dt*k;k,T=rhsU(V,T,m);V=.75*U+.25*(V+dt*k);k,T=rhsU(V,T,m);U1=U/3+2/3*(V+dt*k)
        r=U1[0]
        if not(np.isfinite(U1).all() and np.isfinite(T).all() and r.min()>0):bad=t*u0;break
        U=U1;t+=dt;n+=1;u=U[1]/r;I=U[2]-r*u*u/2;T=TeF(r,I/r,T);p=P(r,T)
        if not np.isfinite(p).all():bad=t*u0;break
        os=max(os,(r.max()-rA)/(rA-rB),(rB-r.min())/(rA-rB));pk=max(pk,np.max(abs(p/q-1)))
        if t*u0>=nx or t>=tend-1e-14:
            nx+=1;S=U.sum(1)-E0;K=(r*(u-u0)**2/2).sum();X=(I-phi(r)).sum();dD=(ch(r)-phi(r)).sum()-d0
            sl=(fA-fB)/(rA-rB);dE=S[2]-u0*S[1]+u0**2/2*S[0]-sl*S[0]
            hist.append([float(z) for z in(t*u0,dD/ref,X/ref,dE/ref,K/ref,(X-dD-dE+K)/ref,np.sqrt(np.mean((p/q-1)**2)))])
    ex=f((i-L+N)%N);return dict(a=a,bad=bad,os=float(os),pk=float(pk),err=float(np.sqrt(((r-ex)**2).sum())/(rA-rB)) if not bad else None,hist=hist,n=n,s=time.time()-t0)
if __name__=='__main__':
    from multiprocessing import Pool
    c=[(120,230,1e7),(180,280,4e6),(100,150,4e6),(290,360,1e7),(400,500,1e7),(300,400,1.5e7)][int(sys.argv[1])];M=['LLF','HLLC','DF','WENO5','APEC','PEP4']
    with Pool(NPROC) as p:R_=p.map(run,[(*c,w,m) for w in(0,1,2,4,8) for m in M],chunksize=1)
    json.dump(R_,open(res(f'contacts/contact1d_{sys.argv[1]}.json'),'w'))
    print(c,'| w scheme | crash at (cells) | overshoot | peak dp/p | err rho | end: spreading dD, pressure X, conservation defect dE, K, residual, dp_L2')
    for x in R_:print(x['a'][3],x['a'][4],'|',x['bad'] and round(x['bad'],2),'|',f"{x['os']:.1e} | {x['pk']:.1e} |",x['err'] and round(x['err'],3),'|',' '.join(f'{y:+.1e}' for y in (x['hist'][-1][1:] if x['hist'] else [])),f"{x['s']:.0f}s")
