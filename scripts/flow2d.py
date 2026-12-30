"""Periodic 2D Euler + Peng-Robinson N2, 10 MPa, 120-230 K. Cases 'drop' (oblique advection) and 'shear' (shear layer).
Balance: X = dD + dE - dK (sums over the domain), divided by N^2 max|chord-phi| = mixed fraction of the domain.
usage: flow2d.py case processes N:w[,N:w...] [schemes]"""
import sys, json, time
from contact1d import *
import contact1d as C1
SW=[0,2,1,3]
def ax0(f,a): # applies f along the last axis
    return f(a)
def lim_(q):
    a=q-np.roll(q,1,-1);b_=np.roll(q,-1,-1)-q;s_=a*b_>0;return np.where(s_,2*a*b_/np.where(s_,a+b_,1),0)
rp=lambda q:np.roll(q,-1,-1)
def rec(q):
    d=lim_(q)/2;return q+d,rp(q-d)
def hl(W,E,c): # W=[(rl,rr),(ul,ur),(vl,vr),(pl,pr)]
    F=hllc([W[0],W[1],W[3]],*E,*c);v=np.where(F[0]>0,W[2][0],W[2][1]);return np.array([F[0],F[1],F[0]*v,F[2]])
def prim(U,T):
    r=U[0];u=U[1]/r;v=U[2]/r;T=TeF(r,U[3]/r-(u*u+v*v)/2,T);return r,u,v,P(r,T),T
def Fx(U,q,m,fr=None):
    r,u,v,p,T=q
    if m in('HLLC','DF'):
        W=[rec(z) for z in(r,u,v,p)];ke=[(W[1][k]**2+W[2][k]**2)/2 for k in(0,1)]
        if m=='HLLC':
            t=[Tp(W[0][k],W[3][k]) for k in(0,1)];H=hl(W,[W[0][k]*(en(W[0][k],t[k])+ke[k]) for k in(0,1)],[snd(W[0][k],t[k]) for k in(0,1)]);return H,np.roll(H,1,-1)
        g,e0=fr;c=[np.sqrt(g*W[3][0]/W[0][0]),np.sqrt(rp(g)*W[3][1]/W[0][1])];E=lambda G,z:[W[3][k]/(G-1)+W[0][k]*(z+ke[k]) for k in(0,1)]
        return hl(W,E(g,e0),c),np.roll(hl(W,E(rp(g),rp(e0)),c),1,-1)
    if m=='WENO5':
        F=np.array([U[1],U[1]*u+p,U[1]*v,(U[3]+p)*u]);l=np.max(abs(u)+snd(r,T));R=lambda q,k:np.roll(q,-k,-1);Fp,Fm=(F+l*U)/2,(F-l*U)/2
        def w5(a,b_,c,d,e_):
            q=[(2*a-7*b_+11*c)/6,(-b_+5*c+2*d)/6,(2*c+5*d-e_)/6]
            B=[13/12*(a-2*b_+c)**2+.25*(a-4*b_+3*c)**2,13/12*(b_-2*c+d)**2+.25*(b_-d)**2,13/12*(c-2*d+e_)**2+.25*(3*c-4*d+e_)**2]
            ep=1e-6*np.max(abs(c),axis=(1,2),keepdims=True)**2+1e-30;al=[x/(ep+y)**2 for x,y in zip((.1,.6,.3),B)];return sum(x*y for x,y in zip(al,q))/sum(al)
        H=w5(*[R(Fp,k) for k in(-2,-1,0,1,2)])+w5(*[R(Fm,k) for k in(3,2,1,0,-1)]);return H,np.roll(H,1,-1)
    I=r*en(r,T);E=eps(r,T);Ie=(I+rp(I))/2-(rp(E)-E)*(rp(r)-r)/4;ua=(u+rp(u))/2;M=(r+rp(r))/2*ua
    H=np.array([M,M*ua+(p+rp(p))/2,M*(v+rp(v))/2,M*(u*rp(u)+v*rp(v))/2+Ie*ua+(p*rp(u)+rp(p)*u)/2]);return H,np.roll(H,1,-1)
tr=lambda A:np.swapaxes(A,-1,-2)
def rhs2(U,T,m,fr=None):
    if m=='DF':
        g,e0=fr;r=U[0];u=U[1]/r;v=U[2]/r;q=(r,u,v,(g-1)*(U[3]-r*(u*u+v*v)/2-r*e0),T)
    else:q=prim(U,T)
    A,B=Fx(U,q,m,fr);k=-(A-B);r,u,v,p,Tn=q
    A,B=Fx(tr(U[SW]),tuple(tr(z) for z in(r,v,u,p,Tn)),m,fr and tuple(tr(z) for z in fr));return k-tr(A-B)[SW],Tn
def etape(U,T,dt,m):
    fr=None
    if m=='DF':r,u,v,p,T=prim(U,T);g=r*c2f(r,T)/p;fr=(g,en(r,T)-p/(r*(g-1)))
    k,T=rhs2(U,T,m,fr);V=U+dt*k;k,T=rhs2(V,T,m,fr);V=.75*U+.25*(V+dt*k);k,T=rhs2(V,T,m,fr);U=U/3+2/3*(V+dt*k)
    if m=='DF':
        r=U[0];ke=(U[1]**2+U[2]**2)/(2*r);p=(fr[0]-1)*(U[3]-ke-r*fr[1]);T=Tp(r,p);U[3]=r*en(r,T)+ke
    return U,T
def cas(a):
    kind,N,w,m=a;T1,T2,q=120,230,1e7;t0=time.time();rA,rB=rh(T1,q),rh(T2,q);z=(np.arange(N)+.5)/N;x,y=np.meshgrid(z,z)
    if kind=='drop':
        f=lambda X,Y:.5*(1-np.tanh((np.hypot((X+.5)%1-.5,(Y+.5)%1-.5)-.25)*N/w));u0,v0=100.,50.;s=f(x-.5,y-.5);u=u0+0*x;v=v0+0*x;tend=16.3/N/u0
    else:
        d=w/N;s=.5*(np.tanh((y-.25)/d)-np.tanh((y-.75)/d));u=200*(s-.5);v=10*np.sin(4*np.pi*x)*(np.exp(-((y-.25)/.05)**2)+np.exp(-((y-.75)/.05)**2));tend=.008
    r=rB+(rA-rB)*s;T=Tp(r,q+0*r);fA,fB=iso(np.array([rA,rB]),q)[0];sl=(fA-fB)/(rA-rB);ch=lambda r:fB+sl*(r-rB);phi=lambda r:r*en(r,Tp(r,q+0*r))
    xx=np.linspace(rB,rA,400);ref=np.max(abs(ch(xx)-phi(xx)))*N*N;U=np.array([r,r*u,r*v,r*en(r,T)+r*(u*u+v*v)/2]);d0=(ch(r)-phi(r)).sum();E0=U[3].sum();M0=r.sum();K0=(r*(u*u+v*v)/2).sum()
    t=0.;n=0;os=0;pk=0;H=[];bad=None;nx=tend/20;pmin=1
    while t<tend*(1-1e-12):
        c=snd(U[0],T);dt=min(.4/np.max((abs(U[1])+abs(U[2]))/U[0]+2*c),tend*N-t*N)
        if not dt>0:bad=t/tend;break
        V,T=etape(U,T,dt,m);r=V[0]
        if not(np.isfinite(V).all() and np.isfinite(T).all() and r.min()>0):bad=t/tend;break
        U=V;t+=dt/N;n+=1;ke=(U[1]**2+U[2]**2)/(2*r);os=max(os,(r.max()-rA)/(rA-rB),(rB-r.min())/(rA-rB))
        if n%5==0 or t>=tend*(1-1e-12):
            I=U[3]-ke;T=TeF(r,I/r,T);p=P(r,T)
            if not np.isfinite(p).all():bad=t/tend;break
            pk=max(pk,np.max(abs(p/q-1)));pmin=min(pmin,p.min()/q)
            if t>=nx or t>=tend*(1-1e-12):
                nx+=tend/20;X=(I-phi(r)).sum();dD=(ch(r)-phi(r)).sum()-d0;dE=U[3].sum()-E0-sl*(r.sum()-M0);dK=ke.sum()-K0
                H.append([float(z) for z in(t/tend,dD/ref,X/ref,dE/ref,dK/ref,(X-dD-dE+dK)/ref,p.mean()/q-1,p.std()/q)])
    np.save(res(f'flow2d/field_{kind}_{N}_{m}.npy'),np.array([U[0],P(U[0],T)]) if not bad else U[:2])
    return dict(a=a,bad=bad,os=float(os),pk=float(pk),pmin=float(pmin),hist=H,n=n,s=time.time()-t0)
if __name__=='__main__':
    from multiprocessing import Pool
    kind=sys.argv[1];J=[(kind,int(c.split(':')[0]),float(c.split(':')[1]),m) for c in sys.argv[3].split(',') for m in(sys.argv[4].split(',') if len(sys.argv)>4 else('HLLC','DF','WENO5','APEC'))]
    with Pool(int(sys.argv[2])) as p:R_=p.map(cas,J,chunksize=1)
    json.dump(R_,open(res(f"flow2d/{kind}_{sys.argv[3].replace(':','_').replace(',','-')}.json"),'w'))
    print('case N w scheme | divergence (t/tend) | overshoot | peak dp/p | pmin/p | end: dD X dE dK residual | <p>/p0-1  std p')
    for x in R_:print(*x['a'],'|',x['bad'] and round(x['bad'],3),f"| {x['os']:.1e} | {x['pk']:.1e} | {x['pmin']:+.2f} |",' '.join(f'{y:+.1e}' for y in(x['hist'][-1][1:] if x['hist'] else [])),x['n'],f"{x['s']:.0f}s")
