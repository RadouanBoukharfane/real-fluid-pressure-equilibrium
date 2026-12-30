"""Sharp front, exactly PEP scheme: the density leaves its bounds from the first steps, before any divergence.
Also checks the balance sum(chord-phi)=0 (inside + outside)."""
from pep_fronts import *
from pep_fronts import _j
N=60;i=np.arange(N)
print('pair | scheme | first exit (cells) | overshoot/jump at 0.02 and 0.1 cell | |balance|/sum|chord-phi|')
for T1,T2,q in((100,150,4e6),(120,230,1e7),(180,280,4e6)):
    A,B=rh(T1,q),rh(T2,q);fA,fB=iso(np.array([A,B]),q)[0];sc=A-B
    for m in('P2','P4','ES'):
        r=np.where((i>=15)&(i<45),A,B);c=.002;out=None;o=[]
        R=lambda v:-(lambda Z:Z-_j(Z))(flux(v,q,m)[0])
        for k in range(1,51):
            v=r+c*R(r);v=.75*r+.25*(v+c*R(v));r=r/3+2/3*(v+c*R(v));x=max(r.max()-A,B-r.min())/sc
            if out is None and x>1e-9:out=k*c
            if k in(10,50):o.append(x)
        d=fB+(fA-fB)*(r-B)/(A-B)-iso(r,q)[0]
        print(f'{T1}-{T2} {q/1e6:.0f} | {m} | {out} | {o[0]:.3f} {o[1]:.3f} | {abs(d.sum())/abs(d).sum():.1e}')
