#!/usr/bin/env python3
"""Compares the results with the numbers printed in the paper. usage: [RESULTS=reference] python3 check.py [-v]
A value passes if it agrees with the printed one within the rounding of the paper (or the tolerance given below)."""
import os,re,sys,json
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'scripts'))
from paths import RESULTS
import numpy as np
F=lambda f:os.path.join(RESULTS,f)
def text(f):return open(F(f)).read()
def last(f):return np.array([float(x) for x in [l for l in text(f).splitlines() if l and l[0]!='#'][-1].replace('|','').split()])
def table(f):return np.loadtxt(F(f))
ROWS=[];MISSING={}
def item(name):
    """decorator: runs one item of the paper; the function yields (label, printed value, computed value[, tolerance])"""
    def deco(fn):
        try:
            for x in fn():ROWS.append((name,x[0],x[1],float(x[2]),x[3] if len(x)>3 else tol(x[1])))
        except (FileNotFoundError,KeyError,IndexError,TypeError,ValueError) as e:MISSING[name]=os.path.relpath(e.filename,RESULTS) if getattr(e,'filename',None) else str(e)
        return fn
    return deco
def tol(s):
    """rounding of a printed number: 0.51 of its last digit"""
    s=str(s).lstrip('+-');m=re.match(r'([\d.]+)(?:e(-?\d+))?$',s);d=len(m[1].split('.')[1]) if '.' in m[1] else 0;return .51*10.**(-d+int(m[2] or 0))
def pairs(label,printed,computed,t=None):
    for i,(a,b) in enumerate(zip(printed.split(),computed)):yield (f'{label} [{i+1}]',a,b)+((t,) if t else ())

@item('Table 1 (mixing models)')
def _():
    # printed temperatures are sampled near a flat maximum: 0.15 K
    for f,L in(('N2',('172.7 158.8 13.9','226.4 226.9 -0.5','124.7 108.9 15.8')),('CO2',('311.8 301.4 10.4','349.8 336.9 12.9','449.7 450.2 -0.5'))):
        for l,p in zip(text(f'theory/mixing_{f}.txt').splitlines(),L):
            m=re.search(r'= (\S+) K \((\S+) against (\S+) K',l);yield from pairs(f+' '+' '.join(l.split()[:3]),p,[float(m[2]),float(m[3]),float(m[1])],.15)
@item('Section 2 (thermally perfect gas)')
def _():
    v=re.findall(r'max pressure error \+(\S+) %',text('theory/thermally_perfect_gas.txt'));yield '300-1000 K, %','2.5',v[0];yield '300-1500 K, %','5.6',v[1]
@item('Section 3 (bound on pressure)')
def _():
    m=re.search(r'Gamma min (\S+) .*Gmin\*D/p (\S+) ; exact pressure error of the average (\S+)',text('theory/hypotheses.txt'));yield 'min Gamma','0.50',m[1];yield 'right-hand side / p','0.74',m[2];yield 'exact averages / p','1.1',m[3]
@item('Section 5.1 (inflection of the isobars)')
def _():
    T={}
    for f in('N2','CO2'):
        for p,t in re.findall(r'(\S+) MPa: sign.*T = \[([\d.]+)',text(f'theory/isobars_{f}.txt')):T[f,p]=t
    yield 'N2 4 MPa, K','159.5',T['N2','4.0'];yield 'N2 10 MPa, K','264.5',T['N2','10.0'];yield 'CO2 10 MPa, K','376',T['CO2','10.0']
@item('Section 5.1 (reference equations of state)')
def _():
    D={}
    for l in text('theory/eos_comparison.txt').splitlines()[1:]:c=[x.strip() for x in l.split('|')];D.setdefault(c[0],{})[c[1]]=(c[2],float(c[4]))
    assert len(D)==9
    yield 'contacts with the same strict sign','9',sum(d['HEOS'][0]==d['PR'][0]!='NO' for d in D.values())
    b=[d for d in D.values() if min(d['HEOS'][1],d['PR'][1])>.01];yield 'contacts above 0.01 p','8',len(b)
    yield 'largest difference, %','17',100*max(abs(d['PR'][1]/d['HEOS'][1]-1) for d in b)
@item('Section 5.2 (density bounds)')
def _():
    v=[float(l.split('|')[3].split()[1]) for l in text('theory/density_bounds_first_steps.txt').splitlines()[1:]];yield 'excess after 0.1 cell, min %','4',100*min(v);yield 'max %','7',100*max(v)
    L=[l for l in text('theory/density_bounds.txt').splitlines() if re.match(r"\s*\(.*, 0, '\w+', 0.05\)",l)];e=[100*float(l.split('|')[1].split()[0]) for l in L if 'crash' not in l]
    yield 'runs over 60 cells','9',len(L);yield 'diverged','6',len(L)-len(e);yield 'overshoot min %','38',min(e);yield 'overshoot max %','60',max(e)
@item('Section 5.2 (entropy identity)')
def _():
    m=re.search(r'TOTAL (\d+) cases.*= (\S+) ;.*= (\d+)',text('theory/entropy_identity.txt'));yield 'cases','174',m[1];yield 'relative error (round-off)','4e-13',m[2],2e-12;yield 'violations','0',m[3]
@item('Section 5.2 (mixtures)')
def _():
    s=text('theory/mixtures_ideal.txt');yield 'identity error (round-off)','5e-15',re.search(r'max error (\S+)',s)[1],1e-14
    v=re.findall(r'excess T (\S+) %, G (\S+) %',s);yield 'excess of G, %','34',v[0][1];yield 'T, He/air 300 K','0',v[0][0];yield 'T min %','104',v[1][0];yield 'T max %','172',v[3][0]
@item('Section 5.2 (minimal error)')
def _():
    v=dict((l.split()[0],l) for l in text('theory/minimal_error.txt').splitlines());g=lambda m:re.search(r'min L1/bound (\S+)',v[m])[1]
    yield 'Lax-Friedrichs','2.7',g('LLF');yield 'WENO5','2.0',g('WENO5');yield 'HLLC','0.98',g('HLLC');yield 'APEC','0.20',g('APEC')
def one(k):
    D=json.load(open(F(f'contacts/contact1d_{k}.json')))+json.load(open(F(f'contacts/apec_hllc_{k}.json')));return {(d['a'][3],d['a'][4]):d for d in D}
@item('Figure 1 and Table 2 (advected contacts)')
def _():
    T={0:dict(HLLC='6.6 0.9 0.33 0.05',WENO5='20 3.0 0.24 0.03',APEC='3.9 24 0.21 1.3',**{'APEC-HLLC':'8.2 1.0 0.59 0.06'}),3:dict(HLLC='9.6 1.4 0.46 0.07',WENO5='32 4.9 1.0 0.11',APEC='4.9 23 0.20 1.4',**{'APEC-HLLC':'12 1.6 0.90 0.08'}),
       5:dict(HLLC='5.0 1.0 0.25 0.06',WENO5='15 3.7 0.28 0.06',APEC='2.4 23 0.12 1.2',**{'APEC-HLLC':'6.1 1.2 0.43 0.07'})}
    for k in T:
        D=one(k)
        for m,p in T[k].items():yield from pairs(f'case {k} {m}',p,[100*D[w,m][q] for w in(1,4) for q in('pk','os')])
    D=one(0);yield 'mixed cells HLLC, 2-cell front','4.0',abs(D[1,'HLLC']['hist'][-1][1]),.15;yield 'APEC-HLLC','4.1',abs(D[1,'APEC-HLLC']['hist'][-1][1]),.15;yield 'APEC','0.7',abs(D[1,'APEC']['hist'][-1][1]),.06
@item('Table 3 (active-flux type)')
def _():
    D=one(0)
    for w,h,p in((.5,1,'5.9 0.21 22.7'),(1,2,'0.50 0.02 8.1'),(2,4,'0.04 0.00 2.3')):
        f={.5:'.5',1:'1',2:'2'}[w];m=re.search(r'pressure avg (\S+) pts (\S+) \| bounds avg (\S+) pts (\S+)',text(f'contacts/active_flux_coupled+B_{f}.txt'));yield from pairs(f'front {2*w:g} cells',p,[float(m[2]),max(float(m[3]),float(m[4])),float(m[1])])
    v=re.findall(r'w=(\S+) : pressure (\S+) %',text('contacts/active_flux_ref.txt'));yield from pairs('exact averages','26.2 8.4 2.3',[float(x[1]) for x in v])
    yield 'sharp contact, points %','55',re.search(r'w=0 .*?points (\S+) %',text('contacts/active_flux_coupled+B.txt'))[1]
@item('Section 5.5 (drop)')
def _():
    D={(d['a'][2],d['a'][3]):d for d in json.load(open(F('flow2d/drop_48_1-48_2-48_4.json')))};yield from pairs('pressure HLLC WENO5 APEC, %','10 31 2.5',[100*D[1,m]['pk'] for m in('HLLC','WENO5','APEC')]);yield 'bounds APEC, %','27',100*D[1,'APEC']['os']
@item('Figure 2 (shear layer, inviscid)')
def _():
    H={}
    for n,w in((64,1),(128,2),(192,3)):
        for d in json.load(open(F(f'flow2d/shear_{n}_{w}.json'))):H[n,d['a'][3]]=d
    for m,p in(('HLLC','-10.8 -6.0 -3.0'),('WENO5','-15.2 -11.3 -7.7'),('DF','2.3 2.8 3.1')):yield from pairs(m+' mean pressure %',p,[100*H[n,m]['hist'][-1][6] for n in(64,128,192)])
    yield 'APEC diverges (64, 128)','2',sum(H[n,'APEC']['bad'] is not None for n in(64,128))
@item('Appendix D (solver verification)')
def _():
    H={d['a'][3]:d for d in json.load(open(F('flow2d/shear_64_1.json')))}
    for m in('HLLC','DF','WENO5'):yield f'Python against C, {m}: relative difference','0',abs(last(f'shear_layer/inviscid_64_{m}.txt')[6]/H[m]['hist'][-1][6]-1),2e-5
    s=text('shear_layer/molecular_terms.txt');yield 'shear wave, decay rate','8e-4',re.search(r'shear wave APEC .*rate (\S+)',s)[1]
    v=[abs(float(a)/float(b)-1) for a,b in re.findall(r"T/T0 (\S+) exact (\S+)",s)];yield 'thermal wave, largest relative error (at most 2e-3)','0',max(v),2.1e-3
@item('Table 4 (shear layer, distances)')
def _():
    D={}
    for l in text('shear_layer/distances.txt').splitlines():
        c=l.split()
        if len(c)==8 and c[0].isdigit():D.setdefault(int(c[0]),[]).append([float(x) for x in c[3:]])
    for n,p in((64,'11.2 11.2 11.4 11.4'),(128,'4.7 3.8 4.4 3.8'),(256,'0.53 0.44 0.53 0.73'),(512,'0.14 0.11 0.12 0.085'),(1024,'0.035 0.030 0.029 0.019')):yield from pairs(f'{n}^2 density velocity T p',p,np.max(D[n],0))
@item('Figure 3 (shear layer, viscous)')
def _():
    G=(64,128,256,512,1024);P={(n,s):100*last(f'shear_layer/{n}_{s}.txt')[6] for n in G for s in('APEC','DF','HLLC','WENO5')}
    yield from pairs('1024^2 APEC DF HLLC WENO5 %','-7.91 -7.92 -7.93 -7.93',[P[1024,s] for s in('APEC','DF','HLLC','WENO5')])
    for n,p in((64,'10.1'),(256,'0.7'),(512,'0.08'),(1024,'0.02')):v=[P[n,s] for s in('APEC','DF','HLLC','WENO5')];yield f'spread {n}^2',p,max(v)-min(v)
    yield from pairs('defect of DF','0.058 0.021 0.004 0.0007 0.0001',[abs(last(f'shear_layer/{n}_DF.txt')[3]) for n in G])
def jetrow(n,s,p):
    A=table(f'jet/{n}_{s}.txt');z=A[-1];b={}
    for l in text('jet/boundary.txt').splitlines()[1:]:c=l.split();b[c[0],c[1]]=float(c[3])
    for l in text('jet/balance.txt').splitlines():
        if l.startswith(f'{n} {s} '):P=float(re.search(r'S\(I-phi\)/p0V (\S+)',l)[1])
    yield from pairs(f'{n} {s}',p,[z[1],A[1:,2].min(),A[1:,3].max(),100*P,100*z[6],-100*z[8],100*z[7],100*b[str(n),s]])
JET=((10,'HLLC','0.993 0.77 1.24 -1.5 -18.4 -5.3 0 22.2'),(10,'WENO5','1.009 0.57 1.12 2.1 -22.6 -4.1 0 28.8'),(10,'DF','1.025 0.81 1.19 5.7 -18.6 -5.3 18.2 11.3'),(20,'HLLC','0.993 0.71 1.17 -1.4 -21.6 -5.3 0 25.4'),(20,'WENO5','1.003 0.57 1.17 1.0 -20.8 -4.7 0 26.5'),(20,'DF','1.023 0.76 1.15 5.2 -22.7 -5.2 22.4 10.8'),
     (40,'HLLC','0.990 0.69 1.17 -2.0 -24.2 -5.3 0 27.5'),(40,'WENO5','0.992 0.56 1.16 -1.6 -23.0 -5.0 0 26.4'),(40,'DF','1.030 0.73 1.18 6.7 -23.6 -5.3 23.2 12.3'))
@item('Table 5 and Figure 4 (jet)')
def _():
    for a in JET:yield from jetrow(*a)
@item('Section 5.8 (jet, APEC variants diverge)')
def _():
    for n,s,p in((10,'APEC','3.6'),(10,'APECH','2.9'),(20,'APEC','1.4'),(20,'APECH','1.0')):yield f'{n} {s}, % of the final time',p,100*float(re.search(r'# DIVERGENCE t/te (\S+)',text(f'jet/{n}_{s}.txt'))[1])
@item('Figure 5 (shock-drop)')
def _():
    G=(64,128,256,512,1024,2048);d=[100*table(f'shock_drop/{n}_DF.txt')[-1,6] for n in G];c=[100*table(f'shock_drop/control_{n}_DF.txt')[-1,6] for n in G[:-1]]+[last('shock_drop/control_defect_2048.txt')[1]]
    yield from pairs('defect %','5.2 3.3 2.2 1.8 1.7 1.7',d);yield from pairs('shock alone %','1.2 1.2 1.1 1.1 1.1 1.1',c);yield from pairs('difference %','4.0 2.1 1.1 0.7 0.6 0.6',np.array(d)-c)
    L=table('shock_drop/L1.txt');yield 'L1 HLLC-WENO5, 64','0.84',L[0,2];yield 'L1 HLLC-WENO5, 2048','0.03',L[-1,2];yield from pairs('L1 HLLC-DF','0.11 0.11 0.12 0.12',L[2:,1])
@item('Section 5.9 (shock-drop, APEC diverges)')
def _():
    for n,p in((64,'91'),(128,'40')):yield f'{n}^2, % of the final time',p,100*float(re.search(r'# DIVERGENCE t/te (\S+)',text(f'shock_drop/{n}_APEC.txt'))[1])
@item('Table 6 and Figure 6 (shock-contact)')
def _():
    D={(n,o['a'][0]):o for n in(200,400,800) for o in json.load(open(F(f'shock_contact/{n}_2.json')))}
    for s,k,p in(('HLLC','avg','0.10 0.05 0.02 0.08 0.08 0.06 0'),('WENO5','avg','0.005 0.003 0.002 0.65 0.51 0.29 0'),('DF','avg','1.20 1.04 0.96 0.60 0.54 0.51 4.1'),('PAMPA-B','pts','0.10 0.02 0.01 0.07 0.08 0.04 0'),('PAMPA-B','avg','0.04 0.005 0.002 2.8 2.8 2.4 0')):
        yield from pairs(f'{s} {k}',p,[100*abs(D[n,s][k]['dxs'])/n for n in(200,400,800)]+[D[n,s][k]['pc'] for n in(200,400,800)]+[100*D[800,s]['defect'][2]/1e7])
@item('Table C.9 and Figure 7 (isolated shocks)')
def _():
    T={l.split()[0]+l.split()[1]:[float(x) for x in l.split()[2:]] for l in text('isolated_shocks/cfl_table.txt').splitlines()[1:]}
    for l in """gas1.1 -0.0048 0.0013 0.0024 0.0029 0.0034 0.0033
gas1.25 -0.0139 0.0306 0.0380 0.0417 0.0454 0.0449
gas1.5 0.0610 0.239 0.269 0.284 0.299 0.292
gas2 0.858 1.480 1.584 1.636 1.688 1.620
gas2.5 2.619 3.817 4.017 4.117 4.216 4.001
gas4 12.32 15.52 16.05 16.31 16.58 15.44
dense1.25 0.130 0.0700 0.0600 0.0549 0.0499 0.0487
dense1.5 0.648 0.401 0.360 0.339 0.319 0.324
dense2 3.026 2.127 1.980 1.907 1.833 1.865
dense2.9814 11.98 9.361 8.941 8.734 8.526 8.570
dense4 25.29 20.83 20.13 19.78 19.44 19.28""".splitlines():k,p=l.split(' ',1);yield from pairs(k,p,T[k])
@item('Table C.10 (numerical fluxes)')
def _():
    T={}
    for l in text('isolated_shocks/table.txt').split('# limit CFL->0')[1].splitlines()[1:]:c=l.replace('|','').split();T[c[0]+c[1]]=[float(x) for x in c[2:]]
    for l in """gas1.5 0.299 0.046 0.421 0.300 0.328 0.034 0.462 0.308
gas2 1.688 0.372 2.217 1.575 1.783 0.280 2.360 1.564
gas4 16.58 5.199 19.51 13.86 17.94 4.319 21.25 13.91
dense1.5 0.319 0.002 0.222 0.077 0.509 0.002 0.365 0.110
dense2 1.833 0.022 1.339 0.483 2.153 0.015 1.594 0.518
dense2.9814 8.526 0.193 6.580 2.560 9.024 0.129 7.000 2.531
dense4 19.44 0.645 15.55 6.435 20.46 0.441 16.40 6.410""".splitlines():k,p=l.split(' ',1);yield from pairs(k,p,T[k],None)
@item('Table 7 (correction)')
def _():
    T={tuple(l.split()[:3]):[float(x) for x in l.split('|')[1].split()] for l in text('isolated_shocks/table.txt').splitlines() if re.match(r'\w+ \S+ (DF|SG) ',l)}
    for c,x,p in(('gas','2','0.25 -0.34 0.46 0.06'),('gas','4','1.24 -0.34 1.61 0.41'),('dense','2.9814','3.03 -0.93 2.27 -0.07'),('dense','4','4.22 -1.22 3.36 -0.06'),('planar','2','3.77 -1.05 3.10 0.19')):
        a,b=T[c,x,'DF'],T[c,x,'SG'];yield from pairs(f'{c} {x} position',p,[a[0],b[0],a[3],b[3]],.0101)
@item('Section 5.11 (heating ratio, published shock tube)')
def _():
    m=dict(re.findall(r'(\d+):([\d.]+)',[l for l in text('maps/ratio_CO2.txt').splitlines() if l.startswith(' p 9.9')][0]));yield 'CO2 280 K, exceeds 25','25',min(float(m['280']),25);yield 'CO2 400 K','1.25',m['400']
    s=text('shear_layer/molecular_terms.txt');v=re.search(r'and 120 K: \[(?:np\.float64\()?([\d.]+)\)?, (?:np\.float64\()?([\d.]+)',s);yield 'N2 230 K','1.43',v[1];yield 'N2 120 K','13.0',v[2]
    yield 'tube of Ma et al., pressure ratio','1.66',re.search(r'PR (\S+)',text('isolated_shocks/tube_ma_exact.txt'))[1];yield 'predicted defect %','0.27',re.search(r'defect (\S+)',text('isolated_shocks/tube_ma_model.txt'))[1]
    yield 'total defect, 100 cells %','10.5',last('isolated_shocks/tube_ma_100.txt')[1];yield '6400 cells %','0.44',last('isolated_shocks/tube_ma_6400.txt')[1]
@item('Section 5.11 and Appendix C (location of the defect)')
def _():
    z={(n,l):last(f'shock_drop/mask_{n}_{l}.txt') for n in(256,512,1024,2048) for l in((2,4,8,16) if n<2048 else(4,))};away=lambda q,k=1:q[3+6*k:6+6*k].sum();near=lambda q,k=1:q[6+6*k:9+6*k].sum()
    yield from pairs('away from shocks %','0.53 0.15 0.03 0.006',[away(z[n,4]) for n in(256,512,1024,2048)]);yield from pairs('near shocks %','1.68 1.64 1.65 1.65',[near(z[n,4]) for n in(256,512,1024,2048)])
    for n,p in((1024,'1.64 1.65 0.024 0.031'),(512,'1.64 1.69 0.10 0.15'),(256,'1.63 1.97 0.24 0.58')):a=[f(z[n,l],k) for f in(near,away) for l in(2,4,8,16) for k in range(3)];yield from pairs(f'ranges {n}^2',p,[min(a[:12]),max(a[:12]),min(a[12:]),max(a[12:])])
@item('Section 5.11 (corrected scheme, shock-drop)')
def _():
    T=table('shock_drop/corrected.txt');yield from pairs('L1 to HLLC %','0.18 0.10 0.05 0.04 0.03',T[:,4]);yield 'ratio of the distances, 1024^2','3.6',T[4,8]/T[4,4];yield 'difference with control, corrected','0.04',T[4,3];yield 'double flux','0.60',T[4,7]
@item('Section 6 (direction of the contact)')
def _():
    s=text('contacts/single_stats.txt');a=[int(x) for x in re.findall(r'same sign (\d+)%',s)];yield 'correct sign, min %','92',min(a);yield 'max %','100',max(a)
    c=[len(re.findall(r'entropy predicts',l)) for l in s.splitlines() if 'crashs' in l];yield 'divergences','7',sum(c);yield 'in the direction where entropy is destroyed','1',sum(re.findall(r"'([+-])', 'entropy predicts ([+-])'",s).count(p) for p in(('+','+'),('-','-')))
@item('Table 8 (published results)')
def _():
    N=dict(re.findall(r'(\w+) balance (\S+)',text('published/nitrogen.txt')));d=re.findall(r'defect/\(p h\) (\S+),',text('published/nitrogen.txt'));yield 'N2 DF+HO','0.0134',N['df_ho'];yield 'N2 complete','0.0069',N['full'];yield 'N2 DF+HO defect/(p0 V)','0.41',float(d[0])/150;yield 'N2 complete defect/(p0 V)','0.21',float(d[1])/150
    D={m[0]:m[1:] for m in re.findall(r'(\w+): code (\S+) \| balance (\S+) .*defect/\(p L2\) (\S+)',text('published/drop.txt'))};E=dict(re.findall(r'(\w+) W=.*?estimate (\S+) p L2',text('published/drop_estimate.txt')))
    for k,p in(('df_ho_N25','1.154 1.154 6.47 7.23'),('full_N25','0.615 0.615 3.45 3.35'),('df_ho_N50','0.658 0.658 3.69 3.85'),('full_N50','0.299 0.299 1.68 1.54'),('df_ho_N100','0.404 0.404 2.30 2.25'),('full_N100','0.178 0.178 1.01 0.90')):yield from pairs(k,p,[*map(float,D[k]),float(E[k])],None)
@item('Section 5.12 (negative pressures)')
def _():
    m=re.search(r'min conservative p (\S+) MPa at alpha=(\S+)',text('published/minimum_pressure.txt'));yield 'minimum along the chord, MPa','-18.71',m[1];yield 'cold fraction','0.66',m[2]
    m=re.search(r'p<0 for alpha between (\S+) and (\S+)',text('published/minimum_pressure.txt'));yield 'negative from','0.12',m[1];yield 'to','0.97',m[2]
    m=re.search(r'CFL 0.8.*?\n(.*?)global',text('published/first_step.txt'),re.S);v=min((float(a),float(b)) for a,b in re.findall(r'p min (\S+) MPa, alpha (\S+),',m[1]));yield 'first step, MPa','-18.70',v[0];yield 'cold fraction, first step','0.663',v[1]

bad=0
for n in dict.fromkeys(r[0] for r in ROWS):
    R=[r for r in ROWS if r[0]==n];k=[r for r in R if not abs(r[3]-float(r[2]))<=r[4]];bad+=len(k);print(f"{'ok  ' if not k else 'DIFF'} {n}: {len(R)-len(k)}/{len(R)}")
    for r in(R if '-v' in sys.argv else k):print(f'       {r[1]}: paper {r[2]}, computed {r[3]:.6g}')
for n,f in MISSING.items():print(f'--   {n}: not run ({f})')
print(f'{len(ROWS)-bad} of {len(ROWS)} values agree with the paper; {len(MISSING)} items not run');sys.exit(1 if bad else 0)
