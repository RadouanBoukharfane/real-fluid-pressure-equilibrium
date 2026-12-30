"""Extension of Theorem 1 to mixtures. phi(r) = rho e at fixed p, r = partial densities.
Criterion: if there is c affine in r, c=phi at A and B, with c-phi of strict sign on K\\{A,B}, then
conservation + exact pressure equilibrium + staying in K are incompatible (sharp contact, uniform mesh).
1) explicit identity, ideal gases; 2) criterion with bounds (rho,Y); 3) conservative PEP scheme."""
import numpy as np
from scipy.optimize import brentq,least_squares
rng=np.random.default_rng(0);p=1e5
def scan(F,FA,FB,rA,rB,rs):
    """c-phi = d0 + l*d1, l free; returns the interval of l giving c-phi>=0, then <=0 (None if empty)"""
    # c = a + b.r ; basis: particular solution + null direction (affine, zero at A and B)
    M=np.array([[1,*rA],[1,*rB]]);sc=np.array([1,1/max(rA[0],rB[0]),1/max(rA[1],rB[1])]);Ms=M*sc
    x0=np.linalg.lstsq(Ms,np.array([FA,FB]),rcond=None)[0];n=np.linalg.svd(Ms)[2][2]
    V=np.c_[np.ones(len(rs)),rs]*sc;d0=V@x0-F;d1=V@n;o=[]
    for sg in(1,-1):
        a,b=sg*d0,sg*d1;t=1e-9*max(abs(FA),abs(FB));P=b>1e-9;N=b<-1e-9;Z=~(P|N)
        lo=max((-(a[P]+t)/b[P]).max(initial=-1e300),-1e300);hi=min((-(a[N]+t)/b[N]).min(initial=1e300),1e300)
        o.append((lo,hi) if lo<=hi and (a[Z]>=-t).all() else None)
    return o
def main():
    print('1) identity c-phi = p(gA-gB)[s(1-w)(1-TB/T)+(1-s)w(TA/T-1)], n=4 species');mx=0;ms=1
    for _ in range(400):
        R=rng.uniform(100,4000,4);g=1/rng.uniform(.05,.67,4);TA,TB=rng.uniform(100,3000,2);xA,xB=rng.dirichlet(np.ones(4),2);s=rng.uniform(.05,.95)
        gA,gB=xA@g,xB@g;SA,SB=p/TA,p/TB
        x=rng.dirichlet(np.ones(4)*.5,300);G=x@g;k=(G-min(gA,gB)>0)&(G<max(gA,gB));x,G=x[k],G[k];T=rng.uniform(min(TA,TB),max(TA,TB),len(G));S=p/T;w=(G-gB)/(gA-gB)
        c=p*(gB+(gA-gB)*(s+(1-s)*S*w/SA-s*S*(1-w)/SB));phi=p*G;D=p*(gA-gB)*(s*(1-w)*(1-TB/T)+(1-s)*w*(TA/T-1))
        if len(G):mx=max(mx,np.max(abs(c-phi-D))/p);ms=min(ms,np.min(D*np.sign((gA-gB)*(TA-TB))/p))
    print('   max error %.1e ; minimum of the signed term %.1e (must be >0)'%(mx,ms))
    print('2) bounds (rho,Y), two pure gases: theoretical criterion kappa>=m^2 against scan');bad=0;cnt=[0,0]
    for _ in range(400):
        R1,R2=rng.uniform(100,4000,2);g1,g2=1/rng.uniform(.05,.67,2);T1,T2=rng.uniform(100,3000,2);r1,r2=p/R1/T1,p/R2/T2
        if r1>r2:R1,R2,g1,g2,T1,T2,r1,r2=R2,R1,g2,g1,T2,T1,r2,r1
        Y=np.r_[0,np.geomspace(1e-7,.5,80),1-np.geomspace(1e-7,.5,80),1];Q,Y_=np.meshgrid(np.linspace(r1,r2,9),Y);rs=np.c_[(Q*Y_).ravel(),(Q*(1-Y_)).ravel()]
        F=p*(rs[:,0]*R1*g1+rs[:,1]*R2*g2)/(rs@np.array([R1,R2]));o=scan(F,p*g1,p*g2,(r1,0),(0,r2),rs);m=max(1,R1/R2);k=r2/r1
        if abs(k/m**2-1)<1e-3:continue
        cnt[int(k>m*m)]+=1;bad+=(k>m*m)!=(any(z is not None for z in o))
    print('   disagreements: %d out of %s (possible, impossible)'%(bad,cnt))
    print('3) conservative, exactly PEP scheme (f_S=mean, f_H=(G_i S_j+S_i G_j)/2), sharp contact')
    for nom,(RA,gmA,TA_),(RB,gmB,TB_) in(('He 300 K / air 300 K',(2077,1.667,300),(287,1.4,300)),('He 300 K / air 600 K',(2077,1.667,300),(287,1.4,600)),('air 300 K / SF6 600 K',(287,1.4,300),(56.9,1.09,600)),('N2 900 K / C12 363 K (ideal gas)',(297,1.4,900),(48.8,1.03,363))):
        N=60;S=np.where((np.arange(N)>=20)&(np.arange(N)<40),1/TA_,1/TB_);gA,gB=1/(gmA-1),1/(gmB-1);G=np.where((np.arange(N)>=20)&(np.arange(N)<40),gA,gB);H=S*G;J=lambda a:np.roll(a,-1);dt=.002
        def f(S,H):
            G=H/S;a=(S+J(S))/2;b=(G*J(S)+S*J(G))/2;b=np.where(abs(J(G)-G)<1e-14,G*a,b);return -(a-np.roll(a,1)),-(b-np.roll(b,1))
        s0=(H/S).sum();first=None;eT=eG=0
        for n in range(500):
            a,b=f(S,H);a2,b2=f(S+dt/2*a,H+dt/2*b);a3,b3=f(S+dt/2*a2,H+dt/2*b2);a4,b4=f(S+dt*a3,H+dt*b3);S=S+dt/6*(a+2*a2+2*a3+a4);H=H+dt/6*(b+2*b2+2*b3+b4)
            if not(S.min()>0):print('   T loses positivity at',(n+1)*dt);break
            T=1/S;G=H/S;x=max((T.max()-max(TA_,TB_)),(min(TA_,TB_)-T.min()))/max(abs(TA_-TB_),1);y=max(G.max()-max(gA,gB),min(gA,gB)-G.min())/abs(gA-gB);eT=max(eT,x);eG=max(eG,y)
            if first is None and max(x,y)>1e-9:first=(n+1)*dt
        print('   %-36s exit at u t/h=%s ; excess T %.1f %%, G %.1f %% ; drift of sum(phi) %.0e'%(nom,first,100*eT,100*eG,abs((H/S).sum()/s0-1)))
if __name__=='__main__':main()
