"""Numerical and symbolic checks of the entropy theorem and of the planarity condition."""
import numpy as np, sympy as sp
from entropy1d import *
from scipy.optimize import linprog
# (1) identity W = phi''s'''-phi'''s'' = -rho phi''^3/X^3 d2(1/T)/d(1/X)2
r,pp=sp.symbols('rho p',positive=True);f=sp.Function('f')(r);be=sp.Function('b')(r)
X=f+pp-r*f.diff(r);h=(f+pp)/r
s2=be*f.diff(r,2)+be.diff(r)*(f.diff(r)-h);W=f.diff(r,2)*s2.diff(r)-f.diff(r,3)*s2
om=1/X;d1=be.diff(r)/om.diff(r);d2=d1.diff(r)/om.diff(r)
print('(1) torsion identity:',sp.simplify(W+r*f.diff(r,2)**3/X**3*d2))
# (2) counterexample: gas p=rho R T, cp=C T
R_,C,a_,b_=sp.symbols('R C a b',positive=True);ph=C*pp**2/(2*R_**2*r)-pp;T_=pp/(R_*r);sg=r*(C*T_-R_*sp.log(pp))
g=(ph+pp)/r-T_*sg/r
print('(2) counterexample: Gibbs',sp.simplify(sg.diff(r)-(ph.diff(r)-g)/T_),' phi"=',sp.simplify(ph.diff(r,2)),' sigma"=',sp.simplify(sg.diff(r,2)))
# (3) PR : P=l_B(z*)-l_A(z*), explicit lower bound vs linear program, asymptotics
def dat(T1,T2,q):
    A,B=[brentq(lambda x:P(x,T)-q,1,1100) for T in(T1,T2)];o=[]
    for x in(A,B):
        x=np.array([x]);T=Tp(x,q);fi=x*en(x,T);d=eps(x,T);o.append([float(v[0]) for v in(x,fi,d,x*s(x,T),(d-gT(x,T)*T)/T,1/T,Gam(x,T),gT(x,T))])
    return o
print('(3) T1-T2,p | P | bound max|dp/dt|h/(|u|p) | LP | ratio')
for T1,T2,q in((100,200,4e6),(100,125,4e6),(110,140,4e6),(135,200,4e6),(200,300,4e6),(100,200,1e7),(125,131,1e7)):
    (rA,fA,dA,sA,tA,bA,GA,gA),(rB,fB,dB,sB,tB,bB,GB,gB)=dat(T1,T2,q)
    z=(fA-fB+dB*rB-dA*rA)/(dB-dA);Pp=(sB+tB*(z-rB))-(sA+tA*(z-rA));k=(tB-tA)/(dB-dA)
    lb=abs(Pp)/(abs(bA-k)/GA+abs(bB-k)/GB)
    # LP in (z,y,t) WITHOUT the formulas: production = direct entropy from Gibbs, unfavourable direction
    sgn=-np.sign(Pp) # sign of u such that u*P<0
    sc=q;x0=(rA+rB)/2;L=abs(rB-rA)
    # Pi/u = sB-sA-[bA(y-fA)-gA(z-rA)]-[bB(fB-y)-gB(rB-z)] ; z=x0+L*a, y=fm+sc*b
    fm=(fA+fB)/2;c0=sB-sA-(bA*(fm-fA)-gA*(x0-rA))-(bB*(fB-fm)-gB*(rB-x0));ca=(gA-gB)*L;cb=(-bA+bB)*sc
    Au=[];bu=[];n=abs(cb)+abs(ca)
    for G,F,D,r0 in((GA,fA,dA,rA),(GB,fB,dB,rB)):
        c1=G*(fm-F-D*(x0-r0))/q;u1=-G*D*L/q;u2=G*sc/q
        Au+=[[u1,u2,-1],[-u1,-u2,-1]];bu+=[-c1,c1]
    Au.append([-sgn*ca/n,-sgn*cb/n,0]);bu.append(sgn*c0/n)
    res=linprog([0,0,1],A_ub=Au,b_ub=bu,bounds=[(None,None)]*3,method='highs')
    print(f"{T1}-{T2},{q/1e6:.0f}MPa | {Pp:+.4e} | {lb/q:.6e} | {res.x[2]:.6e} | {res.x[2]*q/lb:.6f}")
print('(4) asymptotics P ~ D^3 rho phi"^2/(12X^3) d2(1/T)/d(1/X)2')
for T0,q in((150,6e6),(110,4e6),(250,4e6)):
    r0=brentq(lambda x:P(x,T0)-q,1,1100);x=np.linspace(r0*.99,r0*1.01,41);T=Tp(x,q);H=x*en(x,T)+q;D1=eps(x,T);XX=H-x*D1;o=(1/XX)
    c=np.polyfit((o-o[20])/np.ptp(o),1/T,4);d2=2*c[-3]/np.ptp(o)**2;f2=np.polyfit(x-r0,D1,4)[-2]
    lead=r0*f2**2/(12*XX[20]**3)*d2;out=[]
    for e_ in(.04,.02,.01):
        A,B=r0*(1-e_),r0*(1+e_);v=[]
        for xx in(A,B):
            xx=np.array([xx]);t=Tp(xx,q);v.append((xx[0],(xx*en(xx,t))[0],eps(xx,t)[0],(xx*s(xx,t))[0],((eps(xx,t)-gT(xx,t)*t)/t)[0]))
        (a,fa,da,sa,ta),(b2,fb,db,sb,tb)=v;z=(fa-fb+db*b2-da*a)/(db-da);out.append(((sb+tb*(z-b2))-(sa+ta*(z-a)))/(b2-a)**3/lead)
    print(T0,'K',q/1e6,'MPa : P/P_asympt for D/rho=8%,4%,2% :',np.round(out,3))
print('(5) sign of d2(1/T)/d(1/X)2 and X>0 along the isobars N2-PR')
for q in(4e6,6e6,1e7):
    Tg=np.linspace(85,300,1500);x=np.array([brentq(lambda y:P(y,t)-q,1,1100) for t in Tg]);XX=x*en(x,Tg)+q-x*eps(x,Tg)
    ph2=np.gradient(eps(x,Tg),x);b=1/Tg;s2=np.gradient((eps(x,Tg)-gT(x,Tg)*Tg)/Tg,x);k=s2/ph2;dk=np.gradient(k,x);wd=ph2**2*dk
    ch=lambda y:[round(float(Tg[i]),1) for i in np.where(np.diff(np.sign(y[5:-5])))[0]+5]
    print(f"{q/1e6:.0f} MPa X>0:{(XX>0).all()} zeros of phi'' at T={ch(ph2)} ; zeros of the torsion W at T={ch(wd)}")
