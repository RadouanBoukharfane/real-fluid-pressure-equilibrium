"""Published drop: effect of the reference energy on the relative defect. usage: published_normalisation.py code_dir"""
import sys, numpy as np
from scipy.special import expit
sys.path.insert(0,sys.argv[1]+'/src')
import thermo_binary_pr as b
trapz=getattr(np,'trapezoid',None) or np.trapz
p=6e6;rd=float(b.density_from_T_p_Y(363.,p,1.));rg=float(b.density_from_T_p_Y(900.,p,0.))
def phi(r,Y):
    T=b.temperature_from_p_rho_Y(p,r,Y);return r*b.internal_energy_from_T_rho_Y(T,r,Y),T
a=np.linspace(0,1,4001);r=a*rd+(1-a)*rg;Y=a*rd/r;F,T=phi(r,Y);G=(F-a*F[-1]-(1-a)*F[0])/p
A=np.pi/16;k=.5*2500
def E0(shift):return A*abs(F[-1]+shift*rd+k*rd)/p+(1-A)*abs(F[0]+k*rg)/p
print('reference of the code: sum|E0|/(p L2)=%.3f'%E0(0))
h=-290.9e3/.17033484   # enthalpy of formation of gaseous n-dodecane (J/kg), usual value
print('with enthalpy of formation : %.2f'%E0(h),'; zero energy in the drop : %.3f'%E0(-F[-1]/rd))
for d,nom in((.18,'complete'),(.40,'DF+HO')):print(nom,'%.0f %% of the code = %.2f p L2 = %.1f %% (formation) = %.0f %% (drop at 0)'%(100*d,d*E0(0),100*d*E0(0)/E0(h),100*d*E0(0)/E0(-F[-1]/rd)))
# tanh profile in alpha : alpha=(1+tanh(x/w))/2 ; width 0.05<Y<0.95 in cells
def prof(W):
    x=np.linspace(-60,60,60001);
    Yt=lambda al:al*rd/(al*rd+(1-al)*rg)
    al=expit(4*x/W);y=Yt(al);wY=np.ptp(x[(y>.05)&(y<.95)]);return trapz(np.interp(al,a,G),x),wY,np.ptp(x[(al>.1)&(al<.9)])
for W in(1,2,3,4,5,6,8):
    q,wY,w1=prof(W);print('W=%d : cost %.1f p h per unit perimeter ; width Y %.2f ; 10-90%% %.2f ; defect N=100 : %.3f'%(W,q,wY,w1,np.pi*.5/100*q/E0(0)))
