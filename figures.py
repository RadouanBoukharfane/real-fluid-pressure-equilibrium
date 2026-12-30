#!/usr/bin/env python3
"""Figures of the paper, from RESULTS (default: results/). Usage: [RESULTS=reference] python3 figures.py [name ...]
names: tradeoff inviscid viscous jet shock shock1d shockcost shockratio (default: all). Output: figures/fig_<name>.pdf"""
import json,os,sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'scripts'))
from paths import ROOT,RESULTS,density,complete
import numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=RESULTS+'/';OUT=os.path.join(ROOT,'figures','');os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.size':9,'font.family':'serif','mathtext.fontset':'cm','axes.edgecolor':'#9c9c9c','text.color':'#222','axes.labelcolor':'#333','xtick.color':'#444','ytick.color':'#444'})
S=[('HLLC','HLLC, conservative','#257de0','o'),('DF','HLLC, double flux','#f47230','s'),('WENO5','WENO5','#00b894','^'),('APEC','APEC','#f2a600','D'),('PEP4','exact PEP','#ee7fac','v')]
def clean(a):
    for s in('top','right'):a.spines[s].set_visible(False)
    a.grid(axis='y',color='#e8e8e8',lw=.6);a.set_axisbelow(True)
def tradeoff():
    D=json.load(open(R+'contacts/contact1d_0.json'));W=[0,1,2,4,8];x=range(5);FL=1e-5;top=[4,4,40]
    fig,ax=plt.subplots(1,3,figsize=(7.2,3.0),sharex=True)
    val=[lambda r:r['pk'],lambda r:r['os'],lambda r:abs(r['hist'][-1][3]) if r['hist'] else 0.]
    ti=['Pressure error\n(maximum, relative to $p$)','Excursion outside density\nbounds (relative to jump)','Energy defect\n(mixed cells)']
    for k,a in enumerate(ax):
        for j,(m,n,c,mk) in enumerate(S):
            o=(j-2)*.07;Q={r['a'][3]:r for r in D if r['a'][4]==m};ok=[i for i in x if Q[W[i]]['bad'] is None];ko=[i for i in x if i not in ok]
            a.plot([i+o for i in ok],[max(val[k](Q[W[i]]),FL) for i in ok],color=c,marker=mk,ms=5.5,lw=1.6,mec='white',mew=.7,label=n,clip_on=False,zorder=3)
            if k<2 and ko:a.plot([i+o*1.8 for i in ko],[top[k]]*len(ko),ls='',marker='x',color=c,ms=6,mew=1.8,zorder=4)
        clean(a);a.set_yscale('log');a.set_ylim(FL,top[k]*2);a.set_title(ti[k],fontsize=9);a.set_yticks([1e-5,1e-4,1e-3,1e-2,.1,1]);a.set_yticklabels(['0*','$10^{-4}$','$10^{-3}$','$10^{-2}$','$10^{-1}$','1']);a.minorticks_off();a.set_xticks(list(x));a.set_xticklabels(['0','2','4','9','18'])
    ax[0].text(1.55,4,r'$\times$: diverged',fontsize=7.5,color='#555',va='center');fig.supxlabel('Initial front thickness (cells, 10–90 %)',fontsize=9,y=.115)
    h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=5,frameon=False,fontsize=7.8,columnspacing=1.2,handletextpad=.4);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT+'fig_tradeoff.pdf')
def field(a,fig,r,t):
    im=a.imshow(r,origin='lower',extent=(0,1,0,1),cmap='Blues');a.set_xticks([]);a.set_yticks([]);a.set_title(t,fontsize=8.5);c=fig.colorbar(im,ax=a,fraction=.046,pad=.03);c.ax.tick_params(labelsize=7);c.outline.set_visible(False)
def inviscid():
    D={}
    for n,w in((64,1),(128,2),(192,3)):
        for r in json.load(open(f'{R}flow2d/shear_{n}_{w}.json')):D[n,r['a'][3]]=np.array(r['hist'])
    fig,ax=plt.subplots(1,4,figsize=(7.2,2.4),gridspec_kw=dict(width_ratios=[1.15,1,1,1]));field(ax[0],fig,np.load(R+'flow2d/field_shear_192_HLLC.npy')[0],'Density (kg/m$^3$)\nHLLC, $192^2$')
    for a,(m,t) in zip(ax[1:],(('HLLC','HLLC\nconservative'),('WENO5','WENO5\nconservative'),('DF','HLLC\ndouble flux'))):
        for n,cl in((64,'#84b9f3'),(128,'#338ced'),(192,'#0f4a96')):h=D[n,m];a.plot(np.r_[0,h[:,0]]*8,np.r_[0,h[:,6]]*100,color=cl,lw=1.8,label=f'${n}^2$')
        clean(a);a.set_ylim(-17,5);a.axhline(0,color='#9c9c9c',lw=.7);a.set_title(t,fontsize=8.5);a.set_xlabel('$t$ (ms)')
        if a is not ax[1]:a.set_yticklabels([])
    ax[1].set_ylabel('Mean pressure deviation (%)',fontsize=8.5);ax[1].legend(frameon=False,fontsize=7.5,loc='lower left');fig.tight_layout();fig.savefig(OUT+'fig_inviscid.pdf')
def history(n,m):
    f=f'shear_layer/{n}_{m}.txt';return np.loadtxt(R+f) if complete(f) else None
def viscous(N=1024):
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(width_ratios=[1.1,1.15,1.15]))
    field(ax[0],fig,density(f'shear_layer/{N}_APEC',N,N),f'Density (kg/m$^3$)\nAPEC, ${N}^2$')
    G=[64,128,256,512,1024]
    for m,n,c,mk in S[:4]:
        q=[(g,history(g,m)) for g in G];q=[(g,z) for g,z in q if z is not None]
        ax[1].plot([G.index(g) for g,_ in q],[z[-1,6]*100 for _,z in q],color=c,marker=mk,ms=5.5,lw=1.6,mec='white',mew=.7,label=n)
        z=q[0][1];ax[2].plot(z[:,0]*8,z[:,6]*100,color=c,lw=1.6)
    z=history(1024,'APEC')
    if z is not None:ax[2].plot(z[:,0]*8,z[:,6]*100,color='#222',lw=1.4,ls='--');ax[2].text(.3,-13.5,'dashed: APEC, $1024^2$',fontsize=7.5)
    for a in ax[1:]:clean(a)
    ax[1].set_xticks(range(len(G)));ax[1].set_xticklabels([f'${g}^2$' for g in G],fontsize=7.5);ax[1].set_xlabel('Mesh');ax[2].set_xlabel('$t$ (ms)');ax[1].set_ylabel('Mean pressure deviation (%)',fontsize=8.5)
    ax[1].set_title('Final value',fontsize=8.5);ax[2].set_title('History, $64^2$',fontsize=8.5)
    h,l=ax[1].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=7.8);fig.tight_layout(rect=(0,.07,1,1));fig.savefig(OUT+'fig_viscous.pdf')
def jet(nh=40):
    fig=plt.figure(figsize=(7.2,3.9));g=fig.add_gridspec(2,1,height_ratios=[1,1.25],hspace=.38);t=g[0].subgridspec(1,3,wspace=.06);b=g[1].subgridspec(1,2,wspace=.3)
    M=[('HLLC','HLLC'),('WENO5','WENO5'),('DF','HLLC, double flux')];C={m:(c,k) for m,_,c,k in S};A=[]
    for i,(m,n) in enumerate(M):
        a=fig.add_subplot(t[i]);A.append(a);r=density(f'jet/{nh}_{m}_fin',16*nh,32*nh);im=a.imshow(r,origin='lower',extent=(0,32,-8,8),cmap='Blues',vmin=0,vmax=500);a.set_title(n,fontsize=8.5);a.set_xticks([0,10,20,30]);a.set_yticks([-8,0,8]);a.tick_params(labelsize=7)
        if i:a.set_yticklabels([])
        else:a.set_ylabel('$y/h$',fontsize=8.5)
        a.set_xlabel('$x/h$',fontsize=8.5,labelpad=1)
    c=fig.colorbar(im,ax=A,fraction=.012,pad=.015);c.ax.tick_params(labelsize=7);c.outline.set_visible(False);c.set_label('Density (kg/m$^3$)',fontsize=7.5)
    x,y=fig.add_subplot(b[0]),fig.add_subplot(b[1])
    for m,n in M:
        z=np.loadtxt(f'{R}jet/{nh}_{m}.txt');x.plot(z[:,0],100*(z[:,1]-1),color=C[m][0],lw=1.8,label=n);y.plot(z[:,0],-100*z[:,6],color=C[m][0],lw=1.8)
        if m=='DF':y.plot(z[:,0],100*z[:,7],color='#222',lw=1.3,ls='--')
    for a in(x,y):clean(a);a.set_xlabel('$t$ (ms)');a.set_xlim(0,1)
    x.axhline(0,color='#9c9c9c',lw=.7);x.set_title('Mean pressure deviation (%)',fontsize=8.5);y.set_title('Mixing cost (% of $p_0V$)',fontsize=8.5);y.text(.04,.9,'dashed: energy defect of double flux',transform=y.transAxes,fontsize=7.5);x.legend(frameon=False,fontsize=7.5,loc='best');fig.savefig(OUT+'fig_jet.pdf',bbox_inches='tight',dpi=300)
def shock1d(M=400):
    """1D shock-contact figure, from scripts/shock_contact.py."""
    q0=1e7
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(width_ratios=[1.25,1,1]))
    C=[('HLLC','HLLC',S[0][2],'o'),('DF','double flux',S[1][2],'s'),('PAMPA-B','active-flux type',S[4][2],'v')]
    E=np.loadtxt(R+'shock_contact/exact.txt')
    for k,a in enumerate(ax[:2]):
        a.plot(E[:,0],E[:,1],color='#222',lw=1.1,label='exact',zorder=1)
        for s_,n,c,m in C:
            z=np.load(f'{R}shock_contact/{s_}_{M}_2.npz');x,p=(z['xp'],z['V'][2]) if s_=='PAMPA-B' else (z['x'],z['v'][2])
            a.plot(x,p/q0,color=c,lw=1.3,marker=m if k else None,ms=4,mec='white',mew=.5,label=n)
    ax[0].set_xlim(.2,.95);ax[1].set_xlim(.785,.825);ax[0].set_title('Pressure, $p/p_0$',fontsize=8.5);ax[1].set_title('Transmitted shock, $p/p_0$',fontsize=8.5);ax[0].legend(fontsize=7,frameon=False,loc='lower left')
    for a in ax[:2]:a.set_xlabel('$x/L$')
    G=[200,400,800]
    for s_,n,c,m in C:
        y=[]
        for g in G:
            o=[o for o in json.load(open(f'{R}shock_contact/{g}_2.json')) if o['a'][0]==s_][0];y.append(abs(o['pts' if 'pts' in o else 'avg']['dxs'])/g*100)
        ax[2].plot(range(3),y,color=c,marker=m,ms=5.5,lw=1.6,mec='white',mew=.7)
    ax[2].set_yscale('log');ax[2].set_xticks(range(3));ax[2].set_xticklabels(G);ax[2].set_xlabel('Unknowns');ax[2].set_title('Error on the position of the\ntransmitted shock (% of $L$)',fontsize=8.5)
    for a in ax:clean(a)
    fig.tight_layout();fig.savefig(OUT+'fig_shock1d.pdf')
def shock(N=2048):
    """Shock-drop figure. L1 distances computed by scripts/shock_drop_fields.py and stored in shock_drop/L1.txt (N, HLLC-DF, HLLC-WENO5, in % of rho_A)."""
    L=np.loadtxt(R+'shock_drop/L1.txt');G=[int(n) for n in L[:,0]];x=range(len(G));der=lambda f:np.loadtxt(f)[-1,6]*100;D2=R+'shock_drop/control_defect_2048.txt'  # 2048: control run with the instrumented code (total defect in column 2, %)
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.6),gridspec_kw=dict(width_ratios=[1.1,1.1,1.1]));field(ax[0],fig,density(f'shock_drop/{N}_HLLC',N,N),f'Density (kg/m$^3$)\nHLLC, ${N}^2$')
    d=[der(f'{R}shock_drop/{n}_DF.txt') for n in G];H=[n for n in G if os.path.exists(f'{R}shock_drop/control_{n}_DF.txt') and '# FIN' in open(f'{R}shock_drop/control_{n}_DF.txt').read()];t=[der(f'{R}shock_drop/control_{n}_DF.txt') for n in H]
    if 2048 in G and '# FIN' in open(D2).read():H.append(2048);t.append(float(open(D2).read().splitlines()[-2].split()[1]))
    ax[1].plot(x,d,color=S[1][2],marker='s',ms=5.5,lw=1.6,mec='white',mew=.7);ax[1].plot([G.index(n) for n in H],t,color='#555',marker='s',ms=5,lw=1.4,ls='--',mec='white',mew=.7);ax[1].set_ylim(0,6);ax[1].set_title('Energy defect of double flux\n(% of $p_0V$)',fontsize=8.5);ax[1].text(.9,4.1,'shock and drop',fontsize=7.5);ax[1].text(.05,.45,'shock alone',fontsize=7.5)
    ax[2].plot(x,L[:,1],color=S[1][2],marker='s',ms=5.5,lw=1.6,mec='white',mew=.7);ax[2].plot(x,L[:,2],color=S[2][2],marker='^',ms=6,lw=1.6,mec='white',mew=.7);ax[2].set_yscale('log');ax[2].set_ylim(.025,1.5);ax[2].set_yticks([.05,.1,.2,.5,1]);ax[2].set_yticklabels(['0.05','0.1','0.2','0.5','1']);ax[2].minorticks_off();ax[2].set_title('Density difference with HLLC\n($L^1$, % of $\\rho_A$)',fontsize=8.5);ax[2].text(.75,.6,'WENO5',fontsize=7.5);ax[2].text(.0,.068,'HLLC, double flux',fontsize=7.5)
    for a in ax[1:]:clean(a);a.set_xticks(list(x));a.set_xticklabels([f'${n}^2$' for n in G],fontsize=7);a.set_xlabel('Mesh')
    fig.tight_layout();fig.savefig(OUT+'fig_shock.pdf')
def shockratio():
    """Nitrogen: (gamma*-1)/Gamma (scripts/heating_ratio_map.py) and predicted defect at pressure ratio 2 (scripts/defect_map.py)."""
    from matplotlib.colors import LogNorm,Normalize
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8));z=np.load(R+'maps/ratio_N2.npz');d=np.load(R+'maps/defect_PR2.npz')
    for a,x,y,q,nm,lv,tt in((ax[0],z['T'],z['p'],z['Z'],LogNorm(1,30),[1.1,1.2,1.5,2,3,5,10,20],r'Coefficient ratio $(\gamma^*-1)/\Gamma$'),(ax[1],d['T'],d['p'],d['D'],Normalize(0,3.6),[.5,1,1.5,2,2.5,3],'Predicted energy defect, pressure ratio 2\n(% of initial pressure per swept volume)')):
        a.pcolormesh(x,y/1e6,q,norm=nm,cmap='Blues',shading='gouraud',rasterized=True);c=a.contour(x,y/1e6,q,levels=lv,colors='#333',linewidths=.7);a.clabel(c,fmt='%g',fontsize=7,inline_spacing=2);a.set_xlabel('Temperature (K)');a.set_title(tt,fontsize=8.5);a.set_xlim(95,500);a.set_ylim(4,30)
        for T in(230,120):a.plot(T,10,'o',ms=6,color='#f47230',mec='white',mew=.8)
    for T,t in((230,'warm gas'),(120,'dense fluid')):ax[0].text(T+9,10.7,t,fontsize=7.5,color='#111',bbox=dict(fc='white',ec='none',alpha=.75,pad=1))
    ax[0].set_ylabel('Pressure (MPa)');fig.tight_layout();fig.savefig(OUT+'fig_shockratio.pdf',dpi=300)
def shockcost():
    """Energy defect of the double flux at shocks: prediction and runs (isolated_shocks/, shock_drop/mask_*_4)."""
    import re
    D=R+'isolated_shocks/';E=R+'shock_drop/mask_';fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1.15,1]));a=ax[0];C=dict(gas='#8a5a00',dense='#257de0');mk=dict(gas='D',dense='o')
    P={'gas':[],'dense':[]}
    for l in open(D+'model.txt'):
        m=re.search(r'T1 (\d+) PR (\S+) g\*.*defect (\S+) %',l)
        if m:P['gas' if m[1]=='230' else 'dense'].append((float(m[2]),float(m[3])))
    B=[l.split() for l in open(D+'cfl_table.txt') if l[0]!='#']
    for g in P:
        p=np.array(sorted(P[g]));a.plot(p[:,0],p[:,1],color=C[g],lw=1.5);b=np.array([[float(x) for x in l[1:]] for l in B if l[0]==g]);a.plot(b[:,0],b[:,5],ls='',marker=mk[g],ms=6,color=C[g],mec='white',mew=.7);k=b[:,1]>0;a.plot(b[k,0],b[k,1],ls='',marker=mk[g],ms=5.5,mfc='none',mec=C[g],mew=1.1)
    a.set_yscale('log');a.set_ylim(.02,60);a.set_xlim(1,4.2);a.set_xlabel('Pressure ratio of the shock');a.set_title('Energy defect at an isolated shock\n(% of $p_0$ per unit swept volume)',fontsize=8.5);a.set_yticks([.1,1,10]);a.set_yticklabels(['0.1','1','10'])
    from matplotlib.lines import Line2D as L
    a.legend([L([],[],color=C['gas'],marker='D',ms=5),L([],[],color=C['dense'],marker='o',ms=5),L([],[],color='#555',lw=1.5),L([],[],ls='',marker='o',color='#555',ms=5),L([],[],ls='',marker='o',mfc='none',mec='#555',ms=5)],['warm gas','dense fluid','viscous-profile model',r'runs, CFL $\to$ 0','runs, CFL 0.4'],fontsize=7,frameon=False,loc='lower right')
    a=ax[1];Z=[(n,np.array(open(f'{E}{n}_4.txt').read().splitlines()[-2].replace('|','').split(),float)) for n in(256,512,1024,2048) if os.path.exists(f'{E}{n}_4.txt') and '# FIN' in open(f'{E}{n}_4.txt').read()]
    x=range(len(Z));mix=[z[3+6:3+9].sum() for _,z in Z];sg=[z[12] for _,z in Z];sd=[z[13]+z[14] for _,z in Z]
    for y,c,m,t,dy in((sg,'#8a5a00','D','shock in the gas',.06),(sd,'#257de0','o','shocks in the drop and its interface',.06),(mix,'#f47230','s','away from shocks (mixing)',.0)):
        a.plot(x,y,color=c,marker=m,ms=5.5,lw=1.6,mec='white',mew=.7);a.text(x[-1] if t[0]!='a' else .95,y[-1]+dy if t[0]!='a' else .23,t,fontsize=7.5,color=c,ha='right' if t[0]!='a' else 'left')
    a.set_ylim(-.05,1.3);a.set_xticks(list(x));a.set_xticklabels([f'${n}^2$' for n,_ in Z]);a.set_xlabel('Mesh');a.set_title('Shock--drop case: parts of the\ndouble-flux defect (% of $p_0V$)'.replace('--','–'),fontsize=8.5)
    for a in ax:clean(a)
    fig.tight_layout();fig.savefig(OUT+'fig_shockcost.pdf')
if __name__=='__main__':
    F=dict(tradeoff=tradeoff,inviscid=inviscid,viscous=viscous,jet=jet,shock=shock,shock1d=shock1d,shockcost=shockcost,shockratio=shockratio);bad=0
    for n in sys.argv[1:] or F:
        try:F[n]();print('figures/fig_'+n+'.pdf')
        except FileNotFoundError as e:bad=1;print('fig_'+n+': missing result',e.filename)
    sys.exit(bad)
