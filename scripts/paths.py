"""Location of the results. All scripts read and write under RESULTS (default: <repository>/results)."""
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS=os.path.abspath(os.environ.get('RESULTS',os.path.join(ROOT,'results')))
NPROC=int(os.environ.get('NPROC',2))
def res(name):
    """path of a result; its folder is created if needed"""
    p=os.path.join(RESULTS,name);os.makedirs(os.path.dirname(p),exist_ok=True);return p
def density(name,ny,nx):
    """final density field: full field written by a solver (name.bin: rho,u,v,p,T in float64) or, in reference/, density only (name.npz, float32)"""
    import numpy as np
    f=os.path.join(RESULTS,name)
    if os.path.exists(f+'.bin'):return np.fromfile(f+'.bin',count=nx*ny).reshape(ny,nx)
    return np.load(f+'.npz')['rho'].astype(float)
def complete(name):
    """True if a solver output exists and reached the final time"""
    f=os.path.join(RESULTS,name);return os.path.exists(f) and '# FIN' in open(f).read()
