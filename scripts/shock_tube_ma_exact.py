"""Shock tube of Ma, Lv and Ihme (2017), eq. 33: exact intermediate pressure (expansion on the left, shock on the right)."""
from eos import *
from scipy.optimize import brentq
f=lambda F,r,T:float(np.ravel(F(np.array([r]),np.array([T])))[0])
TT=lambda r,p:float(np.ravel(Tp(np.array([r]),np.array([p])))[0])
def left(ps,n=1500):
    r,p,u=800.,6e7,0.;h=(ps-6e7)/n
    for _ in range(n):
        c=f(c2,r,TT(r,p))**.5;rm=r+h/2/c**2;cm=f(c2,rm,TT(rm,p+h/2))**.5;r+=h/cm**2;u-=h/(rm*cm);p+=h
    return u
def right(ps):
    r1,p1=80.,6e6;e1=f(e,r1,TT(r1,p1));h=lambda r:f(e,r,TT(r,ps))-e1-.5*(p1+ps)*(1/r1-1/r);r=brentq(h,r1*1.0001,r1*4);return ((ps-p1)*(1/r1-1/r))**.5
ps=brentq(lambda p:left(p)-right(p),6.3e6,2e7,xtol=1e3);print('p* %.3f MPa PR %.3f u* %.1f T1 %.2f'%(ps/1e6,ps/6e6,right(ps),TT(80.,6e6)))
