"""Criterion of the mixture theorem, Peng-Robinson (van der Waals rules, k_ij=0, constant ideal cv).
K = {T between T_A and T_B, Y in [0,1]}, isobar p, stable root (minimal Gibbs energy). + converse: explicit nodal states."""
import numpy as np
from scipy.optimize import least_squares
from mixtures_ideal import scan
Ru=8.314462
#        M,Tc,pc,omega,cv/R
E={'N2':(.0280134,126.19,3.3958e6,.0372,2.5),'CH4':(.0160425,190.56,4.599e6,.0114,3.3),'C12':(.170335,658.1,1.817e6,.574,45.),'O2':(.031999,154.58,5.043e6,.0222,2.5),'H2':(.002016,33.145,1.2964e6,-.219,2.5)}
q=2**.5
def mel(x,T,p,A,B):
    X=(x,1-x);a=da=0;b=0;M=0;cv=0;sa=[];sd=[]
    for z,n in zip(X,(A,B)):
        m,Tc,pc,w,c=E[n];k=.37464+1.54226*w-.26992*w*w;s=1+k*(1-(T/Tc)**.5);r=(.457236*(Ru*Tc)**2/pc)**.5;sa.append(r*s);sd.append(-r*k/(2*(T*Tc)**.5));b+=z*.077796*Ru*Tc/pc;M+=z*m;cv+=z*c*Ru
    S=sum(z*u for z,u in zip(X,sa));D=sum(z*u for z,u in zip(X,sd));a=S*S;da=2*S*D
    AA=a*p/(Ru*T)**2;BB=b*p/(Ru*T);Z=np.roots([1,-(1-BB),AA-3*BB**2-2*BB,-(AA*BB-BB**2-BB**3)]);Z=[z.real for z in Z if abs(z.imag)<1e-9 and z.real>BB]
    L=lambda z:np.log((z+(1+q)*BB)/(z+(1-q)*BB));z=min(Z,key=lambda z:z-1-np.log(z-BB)-AA/(2*q*BB)*L(z))
    v=z*Ru*T/p;e=cv*T+(T*da-a)/(2*q*b)*L(z);rho=M/v
    return x*E[A][0]/v,(1-x)*E[B][0]/v,e/v,len(Z)
def cas(A,TA,B,TB,p):
    xs=np.r_[0,np.geomspace(1e-5,.5,70),1-np.geomspace(1e-5,.5,70)[::-1],1];pts=np.array([mel(x,T,p,A,B) for T in np.linspace(TA,TB,41) for x in xs])
    a=mel(1,TA,p,A,B);b=mel(0,TB,p,A,B);o=scan(pts[:,2],a[2],b[2],a[:2],b[:2],pts[:,:2]);al=np.linspace(0,1,201)[1:-1]
    seg=[]                                 # spreading along the segment: sign of c-phi
    from scipy.optimize import brentq
    for t in al[::10]:
        r1,r2=t*a[0],(1-t)*b[1];x=r1/E[A][0]/(r1/E[A][0]+r2/E[B][0]);h=lambda T:sum(mel(x,T,p,A,B)[:2])-(r1+r2)
        try:T=brentq(h,min(TA,TB)*.5,max(TA,TB)*1.5);seg.append((t*a[2]+(1-t)*b[2]-mel(x,T,p,A,B)[2])/p)
        except Exception:seg.append(np.nan)
    print(f'{A} {TA} K / {B} {TB} K, {p/1e6} MPa: criterion',['c-phi>=0' if o[0] else '','c-phi<=0' if o[1] else ''] if any(o) else 'not satisfied','| segment (c-phi)/p from %.3g to %.3g'%(np.nanmin(seg),np.nanmax(seg)),'| several roots : %d/%d'%((pts[:,3]>1).sum(),len(pts)))
if __name__=='__main__':
    for c in(('CH4',151,'N2',194,5e6),('N2',900,'C12',363,6e6),('CH4',300,'N2',500,5e6),('O2',100,'H2',150,1e7),('N2',300,'CH4',400,1e7),('C12',700,'N2',900,1e7)):cas(*c)
    print('converse: He 300 K / air 300 K, bounds on rho and Y')
    rA,rB=1e5/2077/300,1e5/287/300;R=np.array([2077,287]);g=np.array([1/.667,1/.4]);rng=np.random.default_rng(1)
    ph=lambda r:(r@(R*g))/(r@R)
    for th in(.1,.5,.9):
        best=None
        for m in(3,4,6,8,12):
            for k in range(m+1):
                tgt=np.array([(k+th)*rA,(m-k-th)*rB,(k+th)*g[0]+(m-k-th)*g[1]])
                if tgt[1]<0:continue
                for _ in range(6):
                    def res(z):
                        z=z.reshape(m,2);r=z[:,:1]*np.c_[z[:,1],1-z[:,1]];return (np.r_[r.sum(0),ph(r).sum()]-tgt)/np.array([rA,rB,1])
                    z0=np.c_[rng.uniform(rA,rB,m),rng.uniform(0,1,m)].ravel();s=least_squares(res,z0,bounds=(np.tile([rA,0],m),np.tile([rB,1],m)),xtol=1e-15,ftol=1e-15,gtol=1e-15)
                    z=s.x.reshape(m,2);d=np.minimum(abs(z[:,1]),abs(1-z[:,1])).max()
                    if np.abs(s.fun).max()<1e-11 and d>1e-3:best=(m,k,np.abs(s.fun).max(),z);break
                if best:break
            if best:break
        print('  u t/h=%.1f :'%th,'states found, %d cells, residual %.0e, Y=%s'%(best[0],best[2],np.round(best[3][:,1],3)) if best else 'no state found')
