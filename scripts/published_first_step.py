"""Published nitrogen interface, conservative scheme: pressures of the first steps. usage: published_first_step.py code_dir"""
import sys, numpy as np
sys.path.insert(0,sys.argv[1]+'/src')
import nitrogen_interface_study as s, numerics_fc as f, thermo as n, corrector as co, mood, hybrid_rhs
log=[]
orig=f.update_primitives_fc
def spy(W):
    V=orig(W);log.append((V[2].min(),V[0][V[2].argmin()],V[2].argmin(),np.abs(V[1]-100).max()));return V
for m in(f,s,co,mood,hybrid_rhs):
    for k,v in list(vars(m).items()):
        if v is orig:setattr(m,k,spy)
A,B=793.095694872481,56.917073243557645
for cfl in(.8,.4,.1):
    log.clear();r=s.run_case(s.StudyConfig(profile='sharp',method='fc',nx=150,velocity=100.,cfl=cfl,limit_ho=False));print('CFL',cfl,r['metrics']['status'],r['metrics']['failure'][:120])
    for q in log[:6]:print('   p min %.3f MPa, alpha %.3f, cell %d, velocity error %.1e'%(q[0]/1e6,(q[1]-B)/(A-B),q[2],q[3]))
    print('   global minimum %.3f MPa over %d evaluations'%(min(q[0] for q in log)/1e6,len(log)))
