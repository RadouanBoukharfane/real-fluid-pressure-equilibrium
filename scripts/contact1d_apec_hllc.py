"""Upwind APEC (Terashima et al. 2025, appendix A, eq. A.4): HLLC flux for mass and momentum,
total-energy flux rebuilt for pressure equilibrium. Same contacts and diagnostics as contact1d.py, which must be run first."""
import sys, json
import contact1d as C
from contact1d import *
from central1d import eps
_old=C.rhsU
def rhsU(U,T,m):
    if m!='APEC-HLLC':return _old(U,T,m)
    r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T);F=np.array([U[1],U[1]*u+p,(U[2]+p)*u])
    W=recon(r,u,p);E=[];c=[]
    for k in(0,1):
        t=Tp(W[0][k],W[2][k]);E.append(W[0][k]*(en(W[0][k],t)+W[1][k]**2/2));c.append(snd(W[0][k],t))
    H=hllc(W,*E,*c);z=eps(r,T)-u*u/2;D=lambda a:a[2]
    H[2]=.5*(F[2]+j_(F[2]))+.5*(z*(H[0]-F[0])+u*(H[1]-F[1]))-.5*(j_(z)*(j_(F[0])-H[0])+j_(u)*(j_(F[1])-H[1]))
    return -(H-np.roll(H,1,1)),T
C.rhsU=rhsU
if __name__=='__main__':
    k=int(sys.argv[1]);c=[(120,230,1e7),(180,280,4e6),(100,150,4e6),(290,360,1e7),(400,500,1e7),(300,400,1.5e7)][k]
    # check: eps = phi'(rho) by finite difference
    r0=C.rh(c[0]+30,c[2]);d=r0*1e-5;f=lambda x:x*en(x,Tp(x,c[2]));print('eps/phi\' -1 = %.1e'%(eps(r0,Tp(r0,c[2]))/((f(r0+d)-f(r0-d))/(2*d))-1))
    R_=[C.run((*c,w,'APEC-HLLC')) for w in(0,1,2,4,8)];json.dump(R_,open(res(f'contacts/apec_hllc_{k}.json'),'w'))
    old=[x for x in json.load(open(res(f'contacts/contact1d_{k}.json'))) if x['a'][4] in('HLLC','APEC')]
    for x in sorted(R_+old,key=lambda x:(x['a'][3],x['a'][4])):print(c,'w',x['a'][3],x['a'][4],'| crash',x['bad'] and round(x['bad'],2),f"| bounds {100*x['os']:.2f} % | pressure {100*x['pk']:.3f} % | err",x['err'] and round(x['err'],3),'| spreading, residual',[f"{x['hist'][-1][j]:.1e}" for j in(1,5)] if x['hist'] else '')
