"""Contact with uniform p and u, exactly PEP wide-stencil scheme. Everything reduces to rho_t + u Z_x = 0 with
Z = z* + (g_{j+1}-g_j)/(phi'_j-phi'_{j+1}), g_j(rho_{j-1},rho_j,rho_{j+1}) free, zero if rho_j equals a neighbour.
Local entropy: Pi_j = u[ (P_{j-1/2}+P_{j+1/2})/2 + g_j (kap_{j+1/2}-kap_{j-1/2}) ].
 As a program: A convexity of phi along isobars; B identities; C one intermediate state."""
import sys, json
from entropy1d import *
j_=lambda q:np.roll(q,-1); _j=lambda q:np.roll(q,1)
rh=lambda T,q:brentq(lambda x:P(x,T)-q,1,1100)
def iso(r,q):
    T=Tp(r,q+0*r);E=eps(r,T);ph=r*en(r,T);h=1e-3*r
    f2_=(eps(r+h,Tp(r+h,q+0*r))-eps(r-h,Tp(r-h,q+0*r)))/(2*h)
    S=r*s(r,T);sp=E/T-gT(r,T);return ph,E,f2_,S,sp
def faces(r,q):
    ph,E,f2_,S,sp=iso(r,q);D=j_(r)-r;eq=abs(D)<1e-7*r;dE=np.where(eq,1,j_(E)-E)
    z=np.where(eq,(r+j_(r))/2,(ph-j_(ph)+j_(E)*j_(r)-E*r)/dE)
    Pf=np.where(eq,0,j_(S)+j_(sp)*(z-j_(r))-S-sp*(z-r))
    h=1e-3*r;ka=(iso(r+h,q)[4]-iso(r-h,q)[4])/(iso(r+h,q)[1]-iso(r-h,q)[1])
    kap=np.where(eq,ka,(j_(sp)-sp)/dE);return ph,E,f2_,S,sp,z,Pf,kap,eq,dE
def flux(r,q,mode,c=.5,sg=1):
    ph,E,f2_,S,sp,z,Pf,kap,eq,dE=faces(r,q);dk=kap-_j(kap);cap=c*abs((r-_j(r))*(r-j_(r))*f2_)
    g4=-(r-_j(r))*(r-j_(r))*f2_/12;half=(Pf+_j(Pf))/2*sg
    if mode=='P2':g=0*r
    elif mode=='P4':g=g4
    elif mode=='random':g=cap*np.random.default_rng(1).uniform(-1,1,r.size)
    else: # ES: smallest correction of g4 giving Pi_j>=0, bounded by cap
        need=np.maximum(0,-(half+sg*g4*dk));g=np.clip(g4+np.where(dk==0,0,sg*need/np.where(dk==0,1,dk)),-cap,cap)
    Z=z-np.where(eq,0,(j_(g)-g)/dE);Pi=half+sg*g*dk
    # Z=z*+(g+ - g)/(phi'_j-phi'_{j+1}) ; entropy flux: mean of the tangents + kap*(g+g+)/2
    t0=S+sp*(Z-r);t1=j_(S)+j_(sp)*(Z-j_(r));Sf=(t0+t1)/2+kap*(g+j_(g))/2
    Y=ph+E*(Z-r)+g          # internal-energy flux/u, left side
    Yr=j_(ph)+j_(E)*(Z-j_(r))+j_(g)
    return Z,Y,Yr,Sf,Pi,sp,S,ph
if __name__=='__main__':
    print('A. phi\'\' along the isobars (N2: 85-300 K; CO2: 285-600 K): intervals of T where phi\'\'>0 / <0')
    import os
    CO2=os.environ.get('FLUID')=='CO2'
    for q in((1e7,1.5e7) if CO2 else(3.6e6,4e6,6e6,1e7)):
        T=np.linspace(285,600,631) if CO2 else np.linspace(85,300,431);r=np.array([rh(t,q) for t in T]);f=iso(r,q)[2];ch=np.where(np.sign(f[1:])!=np.sign(f[:-1]))[0]
        print(f'  {q/1e6:.1f} MPa: sign at the lowest T {np.sign(f[0]):+.0f}, changes at T =',[round(float(T[i]),1) for i in ch])
    if CO2:sys.exit()
    print('B. identities on random data (random g)')
    q=4e6;rng=np.random.default_rng(0);r=np.array([rh(t,q) for t in rng.uniform(100,150,40)])
    Z,Y,Yr,Sf,Pi,sp,S,ph=flux(r,q,'random');lo=Sf-_j(Sf)-sp*(Z-_j(Z))
    print('  single energy flux:',np.max(abs(Y-Yr))/np.max(abs(Y)),' Pi_j local :',np.max(abs(lo-Pi))/np.max(abs(Pi)))
    print('C. a single intermediate state M: largest total Pi attainable with Z in [rho_i,rho_i+1], divided by |P(A,B)|')
    for T1,T2,q in((100,150,4e6),(170,290,4e6),(100,250,1e7),(140,180,1e7)):
        a,b=rh(T1,q),rh(T2,q);o=[]
        for th in(.01,.03,.1,.3,.5,.7,.9,.97,.99):
            m=b+(a-b)*th;best=[]
            for A,B in((a,b),(b,a)):
                v=np.array([A]*4+[m]+[B]*4+[B]*0);_,E,_,_,_,z,Pf,kap,_,_=faces(v,q);PAB=faces(np.array([A]*3+[B]*3),q)[6][2]
                P2=Pf[3]+Pf[4];dk=kap[4]-kap[3];l=[]
                # Z3=z3+g/(E3-E4) in [A,m] ; Z4=z4-g/(E4-E5) in [m,B]
                for zc,c_,x,y in((z[3],1/(E[3]-E[4]),A,m),(z[4],-1/(E[4]-E[5]),m,B)):
                    l.append(sorted(((x-zc)/c_,(y-zc)/c_)))
                lo_,hi=max(l[0][0],l[1][0]),min(l[0][1],l[1][1]);best.append(max(P2+lo_*dk,P2+hi*dk)/abs(PAB))
            o.append(min(best))
        print(f'  {T1}-{T2} K {q/1e6:.0f} MPa, position of M 1% ... 99% (worse direction):',' '.join(f'{x:+.2f}' for x in o))
