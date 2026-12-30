#!/usr/bin/env python3
"""Runs the calculations of the paper. Finished calculations are skipped, so that an interrupted run can be resumed.

  python3 reproduce.py build                      compile the C solvers (CC, CFLAGS can be set)
  python3 reproduce.py list  [selection]          show the tasks
  python3 reproduce.py run   [selection] [-j N]   run them on N cores (default: all)
selection: --tier quick|standard|heavy (each tier includes the previous ones), --group G [G ...], --task T [T ...] (shell patterns)
"""
import argparse,fnmatch,importlib.util,os,subprocess,sys,time
ROOT=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(ROOT,'scripts'))
from paths import RESULTS
BIN=os.path.join(ROOT,'bin');TIERS=('quick','standard','heavy');ALL=0
SRC=('shock_drop','jet','shear_layer','shock_defect','shock_tube_ma')
CFLAGS='-O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp -w'
DATA=os.path.join(ROOT,'data','published');CODE=os.environ.get('PUBLISHED_CODE','')
TASKS={}

def add(group,name,cmd,tier='quick',cores=1,env=None,after=(),need=None):
    """cmd[0]: 'x.py' for a script, otherwise a solver. The standard output goes to RESULTS/group/name.txt"""
    TASKS[f'{group}/{name}']=dict(cmd=[str(c) for c in cmd],tier=tier,cores=cores,env={k:str(v) for k,v in (env or {}).items()},after=list(after),need=need)
def r(p):return os.path.join(RESULTS,p)

# --- 1. Theorems: identities, bounds, hypotheses (Sections 2-4, 5.2)
def theory():
    g='theory'
    add(g,'mixing_N2',['mixing_models.py']);add(g,'mixing_CO2',['mixing_models.py'],env=dict(FLUID='CO2'))
    add(g,'thermally_perfect_gas',['thermally_perfect_gas.py'],need='sympy')
    add(g,'hypotheses',['hypotheses.py']);add(g,'mixtures_ideal',['mixtures_ideal.py']);add(g,'mixtures_real',['mixtures_real.py'])
    add(g,'density_bounds_first_steps',['density_bounds_first_steps.py']);add(g,'density_bounds',['density_bounds.py'],'standard',8)
    add(g,'minimal_error',['minimal_error.py']);add(g,'minimal_error_attained',['minimal_error_attained.py'])
    add(g,'entropy_identity',['entropy_identity.py']);add(g,'proof_checks',['proof_checks.py'],need='sympy')
    add(g,'isobars_N2',['pep_fronts.py']);add(g,'isobars_CO2',['pep_fronts.py'],env=dict(FLUID='CO2'))
    add(g,'eos_comparison',['eos_comparison.py'],need='CoolProp')

# --- 2. One-dimensional contacts (Sections 5.3, 5.4, 6)
def contacts():
    g='contacts'
    for k in range(6):
        e=dict(FLUID='CO2') if k>2 else {}
        add(g,f'contact1d_{k}',['contact1d.py',k],cores=4,env=e)
        add(g,f'apec_hllc_{k}',['contact1d_apec_hllc.py',k],env=e,after=[f'{g}/contact1d_{k}'])
    add(g,'active_flux_ref',['active_flux_table.py','ref'],after=[f'{g}/contact1d_0'])
    for w in('.5','1','2'):add(g,f'active_flux_coupled+B_{w}',['active_flux_table.py','coupled+B',w],after=[f'{g}/contact1d_0'])
    for m in('order','coupled','coupled+B','points','points+B'):add(g,f'active_flux_{m}',['active_flux.py',m],'standard')
    for w in('1.5','3.0'):add(g,f'single_{w}',['single_contact.py',w,'apec,ME',100],'standard',28)
    add(g,'single_stats',['single_contact_stats.py'],'standard',after=[f'{g}/single_1.5',f'{g}/single_3.0'])

# --- 3. Two-dimensional advection and shear layers (Sections 5.5-5.7, Appendix D)
def shear():
    add('flow2d','drop',['flow2d.py','drop',4,'48:1,48:2,48:4'],cores=4)
    for n,w,s in((64,1,'HLLC,DF,WENO5,APEC'),(128,2,'HLLC,DF,WENO5,APEC'),(192,3,'HLLC,DF,WENO5')):add('flow2d',f'shear_{n}',['flow2d.py','shear',4,f'{n}:{w}',s],'quick' if n==64 else 'standard',4)
    g='shear_layer';S=('HLLC','DF','WENO5','APEC')
    for s in S:add(g,f'inviscid_64_{s}',['shear_layer',64,s,0,0],cores=4)
    for n in(64,128,256,512,1024):
        for s in S:add(g,f'{n}_{s}',['shear_layer',n,s,20,4e4,r(f'{g}/{n}_{s}.bin')],'quick' if n<128 else 'standard' if n<1024 else 'heavy',ALL)
    for s in('HLLC','DF','APEC'):
        for l in('1e6','2e5'):add(g,f'thermal_{s}_{l}',['shear_layer',64,s,0,l,r(f'{g}/thermal_{s}_{l}.bin'),'t'],cores=4)
        add(g,f'shear_{s}',['shear_layer',64,s,20,0,r(f'{g}/shear_{s}.bin'),'v'],cores=4)
    add(g,'molecular_terms',['thermal_wave.py'],after=[f'{g}/thermal_{s}_{l}' for s in('HLLC','DF','APEC') for l in('1e6','2e5')]+[f'{g}/shear_{s}' for s in('HLLC','DF','APEC')])
    add(g,'distances',['shear_layer_distances.py'],'heavy',after=[f'{g}/{n}_{s}' for n in(64,128,256,512,1024) for s in S])

# --- 4. Transcritical jet (Section 5.8)
def jet():
    g='jet'
    for n in(10,20,40):
        for s in('HLLC','DF','WENO5')+(('APEC','APECH') if n<40 else ()):add(g,f'{n}_{s}',['jet',n,s,r(f'{g}/{n}_{s}')],'heavy' if n==40 else 'standard',ALL)
    d=[f'{g}/{n}_{s}' for n in(10,20,40) for s in('HLLC','DF','WENO5')]
    add(g,'balance',['jet_balance.py'],'heavy',after=d);add(g,'boundary',['jet_boundary.py'],'heavy',after=d)

# --- 5. Shock-drop interaction (Sections 5.9, 5.11)
def shock_drop():
    g='shock_drop';t=lambda n:'quick' if n<512 else 'standard' if n<1024 else 'heavy'
    for n in(64,128,256,512,1024,2048):
        for s in('HLLC','DF','WENO5')+(('APEC',) if n<256 else ()):add(g,f'{n}_{s}',['shock_drop',n,s,2,r(f'{g}/{n}_{s}.bin')],t(n),ALL)
        if n<2048:add(g,f'control_{n}_DF',['shock_drop',n,'DF',2,r(f'{g}/control_{n}_DF.bin'),-1],t(n),ALL)
    e=dict(SG=0,CFL=.4)
    for n in(256,512,1024):
        for l in(2,4,8,16):add(g,f'mask_{n}_{l}',['shock_defect',n,'drop',2,.15,1],t(n),ALL,dict(e,LARG=l))
    add(g,'mask_2048_4',['shock_defect',2048,'drop',2,.15,1],'heavy',ALL,e);add(g,'control_defect_2048',['shock_defect',2048,'control',2,0,1],'heavy',ALL,e)
    for n in(64,128,256,512,1024):
        add(g,f'corrected_{n}',['shock_defect',n,'drop',2,.15,1],t(n),ALL,dict(SG=1,CFL=.4,CHB=r(f'{g}/corrected_{n}.bin')));add(g,f'corrected_control_{n}',['shock_defect',n,'control',2,0,1],t(n),ALL,dict(SG=1,CFL=.4))
    add(g,'fields',['shock_drop_fields.py'],'heavy',after=[k for k in TASKS if k.startswith(g+'/') and 'mask' not in k and 'APEC' not in k])

# --- 6. Shock-contact interaction in one dimension (Section 5.10)
def shock_contact():
    for m,w in((200,2),(400,2),(800,2),(200,'1e-12'),(400,'1e-12'),(800,'1e-12'),(200,4),(400,4),(800,4),(800,8)):add('shock_contact',f'{m}_{w}',['shock_contact.py',m,w],'quick' if m<800 else 'standard',5)

# --- 7. Isolated shocks, model and correction (Section 5.11, Appendix C)
def isolated_shocks():
    g='isolated_shocks';A=[('gas',x) for x in('1.5','2','4')]+[('dense',x) for x in('1.5','2','2.9814','4')];B=[('gas',x) for x in('1.1','1.25','2.5')]+[('dense','1.25')];d=[]
    for sg,pre in((0,'flux'),(1,'sgflux')):
        for c,x in A+(B if not sg else []):
            for v in('00','10','01','11') if (c,x) in A else('00',):
                for q in('.4','.2','.1','.05','.025'):
                    if sg and q=='.2':continue
                    n=f'{pre}_{v}_{c}_{x}_{q}';add(g,n,['shock_defect',400,c,x,0,.5],env=dict(SG=sg,RUS=v[0],ORD1=v[1],CFL=q));d.append(f'{g}/{n}')
    for sg in(0,1):
        for c,x in(('gas','2'),('gas','4'),('dense','2.9814'),('dense','4'),('planar','2')):
            for m in(400,1600):
                for q in('.4','.2','.1','.05'):n=f'pos_{sg}_{c}_{x}_{m}_{q}';add(g,n,['shock_defect',m,c,x,0,.5],'quick' if m==400 else 'standard',env=dict(SG=sg,CFL=q,CH=r(f'{g}/{n}.dat')));d.append(f'{g}/{n}')
    for v in('00','10','01','11'):add(g,f'contact_{v}',['shock_defect',400,'contact',2,0,.5],env=dict(SG=1,RUS=v[0],ORD1=v[1],CFL='.4'))
    P=sorted({1.05,1.1,1.17,1.25,1.35,1.5,1.7,2,2.3,2.5,2.6,2.9814,3,3.5,4})
    add(g,'model',['shock_model.py','table']+P);add(g,'model_convergence',['shock_model_convergence.py'])
    add(g,'table',['isolated_shocks.py'],'standard',after=d+[f'{g}/model'])
    for n in(100,200,400,800,1600,3200,6400):add(g,f'tube_ma_{n}',['shock_tube_ma',n,'gas',2,0,1],'quick' if n<3200 else 'standard')
    add(g,'tube_ma_exact',['shock_tube_ma_exact.py']);add(g,'tube_ma_model',['shock_model.py',262.97,1.6637,6e6])
    add('maps','ratio_N2',['heating_ratio_map.py']);add('maps','ratio_CO2',['heating_ratio_map.py'],env=dict(FLUID='CO2'));add('maps','defect_PR2',['defect_map.py'],'standard',ALL)

# --- 8. Published results revisited (Section 5.12); needs the public code of that paper
def published():
    for n,a in(('nitrogen',(CODE,DATA)),('minimum_pressure',(CODE,)),('first_step',(CODE,)),('drop',(CODE,DATA)),('drop_estimate',(CODE,DATA)),('normalisation',(CODE,))):add('published',n,[f'published_{n}.py',*a],need='PUBLISHED_CODE')
for f in(theory,contacts,shear,jet,shock_drop,shock_contact,isolated_shocks,published):f()

def missing(t):
    n=t['need'];return bool(n) and (not CODE if n=='PUBLISHED_CODE' else importlib.util.find_spec(n) is None)
def build():
    os.makedirs(BIN,exist_ok=True);cc=os.environ.get('CC','gcc').split();fl=os.environ.get('CFLAGS',CFLAGS)
    if '-ffast-math' in fl or '-Ofast' in fl:sys.exit('-ffast-math and -Ofast break the detection of divergence (isfinite)')
    for s in SRC:c=cc+fl.split()+[os.path.join(ROOT,'src',s+'.c'),'-o',os.path.join(BIN,s),'-lm'];print(' '.join(c));subprocess.run(c,check=True)
def select(a):
    sel=[k for k,t in TASKS.items() if (a.task and any(fnmatch.fnmatch(k,p) for p in a.task)) or (not a.task and TIERS.index(t['tier'])<=TIERS.index(a.tier) and (not a.group or k.split('/')[0] in a.group))]
    return sel
def done(k):return os.path.exists(r(k+'.txt'))
def start(k,n):
    t=TASKS[k];o=r(k+'.txt');os.makedirs(os.path.dirname(o),exist_ok=True);c=t['cmd']
    c=[sys.executable,'-B',os.path.join(ROOT,'scripts',c[0])]+c[1:] if c[0].endswith('.py') else [os.path.join(BIN,c[0])]+c[1:]
    e=dict(os.environ,RESULTS=RESULTS,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(n),NPROC=str(n),PYTHONUNBUFFERED='1')
    for v in('FLUID','GAMMA','CFL','SG','RUS','ORD1','LARG','CH','CHB','OMP_PLACES','OMP_PROC_BIND'):e.pop(v,None)
    if not t['cores']:e.update(OMP_PROC_BIND='spread',OMP_PLACES='cores')   # never for the serial tasks: they would all share one core
    e.update(t['env']);return subprocess.Popen(c,stdout=open(o+'.part','w'),stderr=open(o+'.err','w'),env=e),time.time()
def finish(k,p,t0):
    o=r(k+'.txt');err=open(o+'.err').read();ok=p.returncode==0
    if ok and not TASKS[k]['cmd'][0].endswith('.py'):
        L=open(o+'.part').read().splitlines();ok=any(l.startswith(('# FIN','# DIVERGENCE')) for l in L[-1:])
    if ok:os.replace(o+'.part',o);os.remove(o+'.err')
    print(f"{'done  ' if ok else 'FAILED'} {k} ({time.time()-t0:.0f} s)"+('' if ok else ' '+(err.strip().splitlines() or ['no final line'])[-1][:200]+f'  [see {o}.err]'),flush=True);return ok
def run(sel,ncpu):
    todo=[];bad=[]
    for k in sel:
        if done(k):continue
        if missing(TASKS[k]):print('skip  ',k,'(needs',TASKS[k]['need']+')')
        else:todo.append(k)
    print(f'{len(sel)} tasks selected, {len(todo)} to run on {ncpu} cores',flush=True);live={}
    while todo or live:
        for k in list(todo):
            if done(k):todo.remove(k);continue        # finished meanwhile by another job
            dep=[d for d in TASKS[k]['after'] if not done(d)]
            if any(d not in todo and d not in live for d in dep):print('skip  ',k,'(needs',next(d for d in dep if d not in todo and d not in live)+')');todo.remove(k);bad.append(k);continue
            if dep:continue
            n=min(TASKS[k]['cores'] or ncpu,ncpu)
            if sum(x[2] for x in live.values())+n<=ncpu:todo.remove(k);live[k]=(*start(k,n),n)
        time.sleep(.05)
        for k in list(live):
            p,t0,n=live[k]
            if p.poll() is not None:
                del live[k]
                if not finish(k,p,t0):bad.append(k)
    print('all selected tasks are done' if not bad else f'{len(bad)} tasks not done: '+' '.join(bad));return not bad
if __name__=='__main__':
    P=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);P.add_argument('action',choices=('build','list','run'))
    P.add_argument('--tier',choices=TIERS,default='quick');P.add_argument('--group',nargs='+');P.add_argument('--task',nargs='+');P.add_argument('-j',type=int,default=len(os.sched_getaffinity(0)));a=P.parse_args()
    if a.action=='build':build();sys.exit()
    sel=select(a)
    if a.action=='run':sys.exit(0 if run(sel,a.j) else 1)
    for k in sel:t=TASKS[k];print('x' if done(k) else ' ',f"{k:44s} {t['tier']:9s} {'all' if not t['cores'] else t['cores']:>3} ",' '.join([f'{x}={y}' for x,y in t['env'].items()]+t['cmd']).replace(RESULTS,'$RESULTS').replace(ROOT,'.'))
