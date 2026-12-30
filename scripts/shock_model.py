"""Viscous shock of the double flux: dp=c2 drho+(g*-1) rho dQ, dQ=-q dv>=0, q=p1+m2(v1-v)-p (mass and momentum conserved). No free parameter.
usage: shock_model.py T1 ratio [p1_Pa] | shock_model.py table ratio [ratio ...] ; control with Gamma (0 expected): GAMMA=1"""
import sys, math, os
import eos as E
from scipy.optimize import brentq
b,R,ac,k,Tc,cv0=E.b,E.R,E.ac,E.k,E.Tc,E.cv0;r2=2**.5;q0=1e7
def A(T):
    s_=1+k*(1-math.sqrt(T/Tc));z=math.sqrt(T*Tc);return ac*s_*s_,-ac*k*s_/z,ac*k*(1+k)/(2*T*z)
L=lambda r:math.log((1+(1-r2)*b*r)/(1+(1+r2)*b*r))/(2*r2*b)
D=lambda r:1+2*b*r-(b*r)**2
P=lambda r,T:r*R*T/(1-b*r)-A(T)[0]*r*r/D(r)
def e(r,T):x=A(T);return cv0*T+(x[0]-T*x[1])*L(r)
Tp=lambda r,p:float(E.Tp(r,p))
def cg(r,T): # c2, Gamma
    x=A(T);cv=cv0-T*x[2]*L(r);pt=r*R/(1-b*r)-x[1]*r*r/D(r);pr=R*T/(1-b*r)**2-x[0]*(2*r*D(r)-r*r*(2*b-2*b*b*r))/D(r)**2
    return pr+T*pt*pt/(r*r*cv),pt/(r*cv)
def racine(T):
    '''density at (T,q0) ; q0>pc : a single root'''
    lo,hi=.5,.985/b
    x=[lo*(hi/lo)**(i/400) for i in range(401)];y=[P(r,T)-q0 for r in x];i=[i for i in range(400) if y[i]<0<=y[i+1]][-1]
    return brentq(lambda r:P(r,T)-q0,x[i],x[i+1])
def pred(T1,PR,gam=True,n=4000):
    r1=racine(T1);v1=1/r1;p1=q0;p2=PR*q0;e1=e(r1,T1)
    h=lambda r:e(r,Tp(r,p2))-e1-.5*(p1+p2)*(v1-1/r);r_=brentq(h,r1*1.00001,min(r1*3.2,.98/b));us=math.sqrt((p2-p1)/r1/(1-r1/r_));m0=(r1*us)**2
    def end(m2):
        """integrates dq/dv (q=viscous stress) from v1 until q=0"""
        def f(v,q):
            p=p1+m2*(v1-v)-q;r=1/v;c,G=cg(r,Tp(r,p))
            if gam:G=r*c/p-1
            return -m2+r*r*c+G*r*q   # q'=-m2-p'
        dv=(v1-1/r_)/n;v=v1;q=0.
        for i in range(4*n):
            k1=f(v,q);k2=f(v-dv/2,q-dv/2*k1);k3=f(v-dv/2,q-dv/2*k2);k4=f(v-dv,q-dv*k3);w=q-dv*(k1+2*k2+2*k3+k4)/6
            if i>3 and w<=0:s=q/(q-w) if q!=w else 0;v-=s*dv;return v,p1+m2*(v1-v)
            v-=dv;q=w
        return None
    def g(x):o=end(m0*x);return (o[1]-p2)/p2 if o else -1
    lo=None
    X=[.9+.01*i for i in range(41)];Y=[]
    for x in X:
        y=g(x);Y.append(y)
        if len(Y)>1 and Y[-2]<0<=y:lo=(X[len(Y)-2],x);break
    if not lo:print(T1,PR,'no root',Y[::8]);return
    x=brentq(g,*lo,xtol=1e-8);v2,_=end(m0*x);d=e(1/v2,Tp(1/v2,p2))-e1-.5*(p1+p2)*(v1-v2)
    print('T1 %g PR %.4f %s | us exact %.2f predicted %.2f (%+.2f%%) | rho2 exact %.2f predicted %.2f | defect %.4f %% p0 per swept volume'%(T1,PR,'g*' if gam else 'Gamma (control: 0 expected)',us,us*math.sqrt(x),100*(math.sqrt(x)-1),r_,1/v2,100*r1*d/q0),flush=True)
    return 100*r1*d/q0,100*(math.sqrt(x)-1)
if __name__=='__main__':
    c=sys.argv[1:]
    if c[0]=='table':       # the two states of the paper, for a list of pressure ratios
        for T in(230,120):
            pred(T,2.5,False,1000)
            for x in c[1:]:pred(T,float(x),True,1000)
        sys.exit()
    if len(c)>2:q0=float(c[2])
    pred(float(c[0]),float(c[1]),not os.environ.get('GAMMA'),1000)
