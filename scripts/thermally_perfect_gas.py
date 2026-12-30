"""Thermally perfect gas p=rho R T, e=e(T): phi(rho)=rho e(p/(rho R)), hence phi''=T^2 cv'(T)/rho.
Symbolic check, then pressure error of a conservative mixing at constant volume (N2, harmonic oscillator)."""
import sympy as S, numpy as np
from scipy.optimize import brentq
r,k=S.symbols('rho k',positive=True);f=S.Function('e');x=S.symbols('x',positive=True)
d=S.diff(r*f(k/r),r,2).doit();d2=(k/r)**2/r*S.diff(f(x),x,2).subs(x,k/r).doit()
for g in(S.exp(-x),x**3,1/(S.exp(1/x)-1)):
    print('phi\'\' - T^2 cv\'/rho =',S.simplify(S.diff(r*g.subs(x,k/r),r,2)-(k/r)**2/r*S.diff(g,x,2).subs(x,k/r)))
R=296.8;th=3393.;e=lambda T:2.5*R*T+R*th/np.expm1(th/T)
for A,B in((300,1000),(300,1500),(300,3000),(1000,3000)):
    p=1e5;ra,rb=p/R/A,p/R/B;m=[]
    for a in np.linspace(.01,.99,99):
        q=a*ra+(1-a)*rb;c=a*ra*e(A)+(1-a)*rb*e(B);T=brentq(lambda T:q*e(T)-c,50,4000);m.append((q*R*T/p-1,a))
    print(A,B,'K: max pressure error %+.2f %% (cold volume fraction %.2f), min %+.4f'%(100*max(m)[0],max(m)[1],100*min(m)[0]))
