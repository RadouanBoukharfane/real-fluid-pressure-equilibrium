"""Peng-Robinson equation of state (N2 by default, CO2 with FLUID=CO2). Run as a program: consistency checks."""
import numpy as np, sys, os
np.seterr(all='ignore')
R=296.787;Tc=126.19;pc=3.3958e6;w=.0372;ncv=2.5
if os.environ.get('FLUID')=='CO2':R=188.92;Tc=304.13;pc=7.3773e6;w=.2239;ncv=3.5  # constant ideal-gas cv (approximation)
ac=.457236*(R*Tc)**2/pc;b=.077796*R*Tc/pc;k=.37464+1.54226*w-.26992*w*w;cv0=ncv*R;r2=2**.5
def a(T):
    s=1+k*(1-np.sqrt(T/Tc)); a1=-ac*k*s/np.sqrt(T*Tc); return ac*s*s,a1,ac*k*(1+k)/(2*T*np.sqrt(T*Tc))
def L(r): return np.log((1+(1-r2)*b*r)/(1+(1+r2)*b*r))/(2*r2*b)
def P(r,T): return r*R*T/(1-b*r)-a(T)[0]*r*r/(1+2*b*r-(b*r)**2)
def e(r,T): A,A1,_=a(T); return cv0*T+(A-T*A1)*L(r)
def s(r,T): return cv0*np.log(T)+R*np.log((1-b*r)/r)-a(T)[1]*L(r)
def cv(r,T): return cv0-T*a(T)[2]*L(r)
def Tp(r,p): # quadratic in sqrt(T)
    D=r*r/(1+2*b*r-(b*r)**2); m=k/np.sqrt(Tc)
    A=r*R/(1-b*r)-ac*D*m*m; B=2*ac*D*(1+k)*m; C=-ac*D*(1+k)**2-p
    return ((-B+np.sqrt(B*B-4*A*C))/(2*A))**2
def Te(r,ei,T):
    for _ in range(30):
        d=(e(r,T)-ei)/cv(r,T); T=np.clip(T-d,20,3000)
        if np.max(abs(d))<1e-10: break
    return T
def pT(r,T): return r*R/(1-b*r)-a(T)[1]*r*r/(1+2*b*r-(b*r)**2)
def eps_(r,T,p):  # d(rho e)/d rho |p , finite difference
    h=1e-4*r; return ((r+h)*e(r+h,Tp(r+h,p))-(r-h)*e(r-h,Tp(r-h,p)))/(2*h)
def c2(r,T):
    h=1e-5*r; return (P(r+h,T)-P(r-h,T))/(2*h)+T*pT(r,T)**2/(r*r*cv(r,T))
if __name__=="__main__":
    r,T=400.,140.; h=1e-3
    print("ds/de*T",(s(r,T+h)-s(r,T-h))/(e(r,T+h)-e(r,T-h))*T, "gibbs rho:",(s(r+h,T)-s(r-h,T))/(2*h)*T-(e(r+h,T)-e(r-h,T))/(2*h), -P(r,T)/r**2)
    print("rho(T)", [P(785.5,100)/1e6,P(126.4,150)/1e6])
