"""Single contact A(cold)|B(warm), u=+100 or -100 m/s, frozen far fields + sponge layers.
Entropy prediction: the direction with Pi0<0 is the worse one. Dispersive prediction: always the same direction.
usage: single_contact.py w schemes velocity"""
import sys, json, time
import central1d
from central1d import *
from multiprocessing import Pool
from paths import res,NPROC
N=260;DEP=50.
def cas(a):
    T1,T2,q,w,m,sg,U0=a;central1d.CAP=.1 if m=='ME' else 9;dx=1/N;i=np.arange(N)
    rA,rB=[brentq(lambda x:P(x,T)-q,1,1100) for T in(T1,T2)];u=sg*U0
    prof=lambda s:rB+(rA-rB)*.5*(1-np.tanh((i-N/2-s)/w))
    r=prof(0);T=Tp(r,q+0*r);far=lambda U:np.where(i<N/2,U[:,:1],U[:,-1:])
    U=np.array([r,r*u,r*en(r,T)+r*u*u/2]);Uf=far(U);d=np.minimum(i,N-1-i);sig=np.clip((45-d)/33,0,1)**2*600/dx/20;fz=d<12
    def R(V,T):
        k,T=rhs(V,T,dx,m,.01);k=k-sig*(V-Uf);k[:,fz]=0;return k,T
    def sigma(U,T):
        r=U[0];T=TeF(r,U[2]/r-(U[1]/r)**2/2,T);return r*s(r,T),T
    s0,_=sigma(U,T);sA,sB=s0[0],s0[-1];sc=abs(sA/T1*0)+(rA-rB)*296.8
    k,_=R(U,T);h=1e-7;Pi=((sigma(U+h*k,T)[0]-sigma(U-h*k,T)[0])/(2*h)).sum()*dx+u*(sB-sA);Pi0=Pi/(U0*sc)
    t=n=0;pk=0;hist={};nx=5
    out=lambda dep,fin:dict(a=list(a),Pi0=float(Pi0),dep=float(dep),fin=fin,pk=float(pk),hist=hist)
    while t*U0/dx<DEP:
        uu=U[1]/U[0];dt=.3*dx/np.max(abs(uu)+np.sqrt(c2f(U[0],T)))
        if not dt>0:return out(t*U0/dx,'crash')
        k,T=R(U,T);V=U+dt*k;k,T=R(V,T);V=.75*U+.25*(V+dt*k);k,T=R(V,T);U=U/3+2/3*(V+dt*k);t+=dt;n+=1
        if not(np.isfinite(U).all() and np.isfinite(T).all() and U[0].min()>0):return out(t*U0/dx,'crash')
        if n%10==0:
            sg_,T=sigma(U,T);r=U[0];pk=max(pk,np.max(abs(P(r,T)/q-1)));x=t*U0/dx
            if x>=nx:
                ex=prof(sg*x);hist[nx]=dict(dS=float((sg_-s0).sum()-sg*x*(sA-sB))/sc,er=float(np.sqrt(((r-ex)**2).sum())/(rA-rB)),
                    os=float((r.max()-rA)/(rA-rB)),us=float((rB-r.min())/(rA-rB)),p=float(np.max(abs(P(r,T)/q-1))),
                    mass=float((r-ex).sum()/(rA-rB)));nx+=5
    return out(DEP,'ok')
if __name__=='__main__':
    w=float(sys.argv[1]);ms=sys.argv[2].split(',');U0=float(sys.argv[3]);t0=time.time()
    pr=[(100,200),(100,125),(110,140),(135,200),(200,300),(120,160),(90,110),(140,180)]
    A=[(*c,q,w,m,sg,U0) for m in ms for q in(4e6,6e6,1e7) for c in pr for sg in(1,-1)]
    with Pool(NPROC) as p:R_=p.map(cas,A,chunksize=1)
    json.dump(R_,open(res(f'contacts/single_{w}.json'),'w'))
    print(f"w={w} cells, u=+-{U0:.0f} m/s ; '+' = front moving to the warm side (wake on the cold side)")
    for m in ms:
        print('--',m,'| pair p | Pi0(+) | distance reached +/- | peak dp/p +/- | density error at 20 cells +/- | dS at 20 +/- | mass')
        L=[x for x in R_ if x['a'][4]==m]
        for a_,b_ in zip(L[::2],L[1::2]):
            g=lambda x,k:x['hist'].get(20,{}).get(k,float('nan'))
            print(f"{a_['a'][0]}-{a_['a'][1]} {a_['a'][2]/1e6:.0f} | {a_['Pi0']:+.1e} | {a_['dep']:.0f}/{b_['dep']:.0f} | {a_['pk']:.1e}/{b_['pk']:.1e} | {g(a_,'er'):.3f}/{g(b_,'er'):.3f} | {g(a_,'dS'):+.1e}/{g(b_,'dS'):+.1e} | {g(a_,'mass'):+.0e}")
    print(f'{time.time()-t0:.0f}s')
