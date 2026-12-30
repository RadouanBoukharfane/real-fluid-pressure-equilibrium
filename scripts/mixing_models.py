"""Numerical mixing of a volume fraction a of A and 1-a of B at pressure p:
 double flux: isobaric-isochoric (mean rho, on the isobar). Conservative, relaxed to p: isobaric-adiabatic (mass-averaged h).
 Predicted difference: h_iso - h_ad = (phi-c)(rho_mean)/rho_mean ; and temperature difference. usage: [FLUID=CO2] mixing_models.py"""
import os
from central1d import *
from scipy.optimize import minimize_scalar
rh=lambda T,q:brentq(lambda x:P(x,T)-q,1,1100)
h=lambda T,q:(lambda r:e(r,T)+q/r)(rh(T,q))
J=[(290,360,1e7),(300,400,1.5e7),(400,500,1e7)] if os.environ.get('FLUID')=='CO2' else [(120,230,1e7),(180,280,4e6),(100,150,4e6)]
for T1,T2,q in J:
    A,B=rh(T1,q),rh(T2,q);HA,HB=h(T1,q)*A,h(T2,q)*B;phi=lambda x:x*e(x,Tp(x,q))
    def mix(a_):
        r=a_*A+(1-a_)*B;had=(a_*HA+(1-a_)*HB)/r;Ti=float(Tp(r,q));return Ti,brentq(lambda T:h(T,q)-had,T1-1,T2+1),h(Ti,q)-had,(phi(r)-a_*phi(A)-(1-a_)*phi(B))/r
    x=np.linspace(.02,.98,49);k=max(x,key=lambda a_:abs(mix(a_)[0]-mix(a_)[1]))                      # scan, then refinement of the maximum
    a_=minimize_scalar(lambda a_:-abs(mix(a_)[0]-mix(a_)[1]),bounds=(k-.02,k+.02),method='bounded',options=dict(xatol=1e-6)).x
    Ti,Ta,dh,D=mix(a_);er=max(abs(m[2]/m[3]-1) for m in map(mix,x))
    print(T1,T2,q/1e6,'max T_isochoric-T_adiabatic = %.1f K (%.1f against %.1f K, cold vol. frac. %.2f, dh=%.1f kJ/kg) ; identity %.0e'%(Ti-Ta,Ti,Ta,a_,dh/1e3,er))
