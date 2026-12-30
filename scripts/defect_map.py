"""Map (T,p) of the predicted defect and shock-speed error, nitrogen, pressure ratio 2."""
import numpy as np, multiprocessing as mp, shock_model as V
from paths import res,NPROC
T=np.r_[np.arange(95,200,7.5),np.arange(200,501,20)];p=np.r_[4,5,6,8,10,12.5,15,17.5,20,22.5,25,27.5,30]*1e6
def f(z):
    V.q0=z[1]
    try:o=V.pred(z[0],2.,True,500);return o or (np.nan,)*2
    except Exception as e:print(z,repr(e));return (np.nan,)*2
if __name__=='__main__':
    with mp.Pool(NPROC) as P:o=np.array(P.map(f,[(t,q) for q in p for t in T],1)).reshape(len(p),len(T),2)
    np.savez(res('maps/defect_PR2.npz'),T=T,p=p,D=o[...,0],V=o[...,1]);print('MAP nan',np.isnan(o).sum(),'min max',np.nanmin(o,(0,1)),np.nanmax(o,(0,1)))
