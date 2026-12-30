"""Two-state data, any conservative scheme.
Universal identity  Pi = uP + (bA-k) etaA + (bB-k) etaB,  eta_K = sum_{nodes K} w_i pdot_i/Gamma_K
L1 bound if uP<0 and Pi>=0: sum w|pdot| >= |uP|/max(|b-k|/Gamma)"""
import numpy as np
from numpy.polynomial import legendre as Lg
from entropy1d import *
def st(r,q,u):
    r=np.array([r]);T=Tp(r,q);return np.array([r[0],r[0]*u,(r*en(r,T))[0]+r[0]*u*u/2])
def aux(U,q):  # states on the isobar q : rho,u,I,eps,s'
    r=U[0];u=U[1]/r;T=Tp(r,q);return r,u,U[2]-r*u*u/2,eps(r,T),T
def f2(UL,UR,q,kind): # two-point flux, vectorised
    r,u,I,E,_=aux(UL,q);R,U_,J,F,_=aux(UR,q);ua=(u+U_)/2;D=R-r
    z=(r+R)/2;y=(I+J)/2
    if kind!='keep':y=y-(F-E)*D/4
    if kind=='pep':
        same=abs(D)<1e-9;zz=(I-J+F*R-E*r)/np.where(same,1,F-E);z=np.where(same,r,zz);y=np.where(same,I,I+E*(zz-r))
    f=np.array([z*ua,z*ua*ua+q,z*ua*u*U_/2+y*ua+q*ua])
    if kind=='llf':
        lam=np.maximum(abs(u)+np.sqrt(c2f(r,Tp(r,q))),abs(U_)+np.sqrt(c2f(R,Tp(R,q))));f=f-lam/2*(UR-UL)
    return f
C={2:[.5],4:[2/3,-1/12],6:[3/4,-3/20,1/60],8:[4/5,-1/5,4/105,-1/280]}
def fd(U,q,o,kind):
    n=U.shape[1];k=np.zeros_like(U)
    for m,c in enumerate(C[o],1):
        F=f2(U[:,:-m],U[:,m:],q,kind);k[:,:-m]-=2*c*F;k[:,m:]+=2*c*F
    g=len(C[o]);k[:,:g]=0;k[:,-g:]=0;return k,np.ones(n)
def lgl(p):
    c=np.zeros(p+1);c[p]=1;x=np.r_[-1,np.sort(Lg.legroots(Lg.legder(c)).real),1] if p>1 else np.array([-1.,1.])
    L_=Lg.legval(x,c);w=2/(p*(p+1)*L_**2);D=np.zeros((p+1,p+1))
    for i in range(p+1):
        for j in range(p+1):
            if i!=j:D[i,j]=L_[i]/L_[j]/(x[i]-x[j])
    D-=np.diag(D.sum(1));return x,w,D
def dg(U,q,p,kind,face):
    x,w,D=lgl(p);K=U.shape[1]//(p+1);V=U.reshape(3,K,p+1);k=np.zeros_like(V)
    for i in range(p+1):
        for j in range(p+1):k[:,:,i]-=2*D[i,j]*f2(V[:,:,i],V[:,:,j],q,kind)
    fl=lambda W:f2(W,W,q,'keep');Fs=f2(V[:,:-1,p],V[:,1:,0],q,face)
    k[:,:-1,p]-=(Fs-fl(V[:,:-1,p]))/w[p];k[:,1:,0]+=(Fs-fl(V[:,1:,0]))/w[0]
    k[:,0]=0;k[:,-1]=0;return k.reshape(3,-1),np.tile(w,K)
def weno(U,q):
    F=f2(U,U,q,'keep');r,u,_,_,T=aux(U,q);lam=np.max(abs(u)+np.sqrt(c2f(r,T)));n=U.shape[1]
    def rec(v): # v[...,5]
        a,b_,c,d,e_=v;p=[(2*a-7*b_+11*c)/6,(-b_+5*c+2*d)/6,(2*c+5*d-e_)/6]
        B=[13/12*(a-2*b_+c)**2+.25*(a-4*b_+3*c)**2,13/12*(b_-2*c+d)**2+.25*(b_-d)**2,13/12*(c-2*d+e_)**2+.25*(3*c-4*d+e_)**2]
        al=[g/(1e-6*np.max(abs(v))**2+x)**2 for g,x in zip((.1,.6,.3),B)];return sum(x*y for x,y in zip(al,p))/sum(al)
    Fp,Fm=(F+lam*U)/2,(F-lam*U)/2;H=np.zeros((3,n+1))
    for i in range(3,n-2):
        H[:,i]=rec(np.array([Fp[:,j] for j in range(i-3,i+2)]))+rec(np.array([Fm[:,j] for j in range(i+2,i-3,-1)]))
    k=-(H[:,1:]-H[:,:-1]);k[:,:3]=0;k[:,-3:]=0;return k,np.ones(n)
def bilan(U,q,k,w,A,B):
    r,u,I,E,T=aux(U,q);dI=k[2]-u*k[1]+u*u/2*k[0];b=1/T;ds=b*dI-gT(r,T)*k[0];eta=dI-E*k[0];pd=Gam(r,T)*eta
    a,_,Ia,Ea,Ta=[float(np.ravel(x)[0]) for x in aux(A[:,None],q)];c,_,Ib,Eb,Tb=[float(np.ravel(x)[0]) for x in aux(B[:,None],q)];uu=float(A[1]/A[0])
    S=lambda r_,T_:r_*s(r_,T_);sa=Ea/Ta-gT(a,Ta);sb=Eb/Tb-gT(c,Tb);z=(Ia-Ib+Eb*c-Ea*a)/(Eb-Ea)
    Pp=S(c,Tb)+sb*(z-c)-S(a,Ta)-sa*(z-a);kk=(sb-sa)/(Eb-Ea)
    Pi=(w*ds).sum()+uu*(S(c,Tb)-S(a,Ta));isA=abs(r-a)<abs(r-c);eA=(w*eta)[isA].sum();eB=(w*eta)[~isA].sum()
    pred=uu*Pp+(1/Ta-kk)*eA+(1/Tb-kk)*eB;L1=(w*abs(pd)).sum()
    bd=abs(uu*Pp)/max(abs(1/Ta-kk)/Gam(a,Ta),abs(1/Tb-kk)/Gam(c,Tb));cons=abs((w*k[0]).sum()-uu*(a-c))/abs(uu*(a-c))
    return Pi,pred,uu*Pp,L1/bd,(abs(pd).max()/q),cons
if __name__=='__main__':
    print('scheme | active nodes | Pi | predicted Pi | uP | max|pdot|/p | L1/bound | cons')
    worst=0;viol=0;nt=0
    for T1,T2,q in((100,200,4e6),(100,125,4e6),(200,300,6e6)):
        for o in(1,-1):
            TT=(T1,T2) if o>0 else(T2,T1);A,B=[st(brentq(lambda x:P(x,T)-q,1,1100),q,100.) for T in TT];pr=(T1,T2)==(100,200)
            J=[]
            U=np.where(np.arange(24)<12,A[:,None],B[:,None])
            for kd in('pep','apec','keep','llf'):J+=[(f'DF{d} {kd}',U,*fd(U,q,d,kd)) for d in(2,4,6,8)]
            J.append(('WENO5-LF',U,*weno(U,q)))
            for p in(1,3,5):
                for nm,cut in(('face',3*(p+1)),('inner',3*(p+1)+max(1,(p+1)//2))):
                    V=np.where(np.arange(6*(p+1))<cut,A[:,None],B[:,None])
                    J+=[(f'DG{p} pep jump {nm}',V,*dg(V,q,p,'pep','pep')),(f'DG{p} apec+LLF jump {nm}',V,*dg(V,q,p,'apec','llf'))]
            for nm,V,k,w in J:
                Pi,pd,up,ra,pm,co=bilan(V,q,k,w,A,B);sc=abs(up)+abs(Pi);worst=max(worst,abs(Pi-pd)/sc);nt+=1
                if up<0 and Pi>=-1e-9*sc and ra<1-1e-9:viol+=1
                if pr and o>0 and('DF2' in nm or 'DF8' in nm or 'WENO' in nm or 'DG3' in nm) or (pr and o<0 and 'llf' in nm.lower()):print(f"{'A|B' if o>0 else 'B|A'} {nm} | {int((abs(k[0])>1e-9).sum())} | {Pi:+.4e} | {pd:+.4e} | {up:+.4e} | {pm:.1e} | {ra:.2f} | {co:.0e}")
    print(f'TOTAL {nt} cases: largest relative error of the identity = {worst:.1e} ; violations of the L1 bound = {viol}')
    # several species: counting by linear algebra (generic random gradients)
    rng=np.random.default_rng(0)
    for N in(1,2,3):
        gA,gB,sA,sB=rng.normal(size=(4,N));M=np.vstack([np.hstack([np.eye(N),np.eye(N)]),np.r_[gA,gB]]);l=np.r_[sA,sB]
        print(f'N={N} species: unknowns {2*N}, constraints {N+1}, entropy determined:',np.linalg.matrix_rank(np.vstack([M,l]))==np.linalg.matrix_rank(M))
