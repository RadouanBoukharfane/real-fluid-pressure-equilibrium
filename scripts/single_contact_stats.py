"""Statistics on the outputs of single_contact.py: does the direction of entropy destruction predict errors and divergences?"""
import json, sys, numpy as np
from scipy.stats import spearmanr,pearsonr
from paths import res,NPROC
for f in (res('contacts/single_1.5.json'),res('contacts/single_3.0.json')):
    R=json.load(open(f))
    for m in('apec','ME'):
        L=[x for x in R if x['a'][4]==m];pr=list(zip(L[::2],L[1::2]));print('==',f.split('/')[-1],m,len(pr),'pairs')
        pi=np.array([a['Pi0'] for a,b in pr]);bad=np.where(pi<0,1,-1) # direction where entropy is destroyed
        cr=[(a['a'][:3],('+' if x is a else '-'),'entropy predicts '+('+' if s>0 else '-')) for (a,b),s in zip(pr,bad) for x in(a,b) if x['fin']=='crash'];print(' crashs:',cr)
        def test(nm,k):
            v=[(a['hist']['20'][k],b['hist']['20'][k],s) for (a,b),s in zip(pr,bad) if '20' in a['hist'] and '20' in b['hist']]
            w=[1 if x>y else -1 for x,y,_ in v];ag=np.mean([i==s for i,(_,_,s) in zip(w,v)]);print(f"  {nm}: worse direction='-' {np.mean([i<0 for i in w]):.0%} ; worse direction = entropy prediction {ag:.0%} (n={len(v)})")
        test('density error','er');test('pressure','p');test('undershoot on the warm side','us');test('overshoot on the cold side','os')
        v=[(p,(a['hist'].get('5',{}).get('dS',np.nan)-b['hist'].get('5',{}).get('dS',np.nan))/2,(a['hist'].get('5',{}).get('dS',np.nan)+b['hist'].get('5',{}).get('dS',np.nan))/2) for p,(a,b) in zip(pi,pr)]
        v=np.array([x for x in v if np.isfinite(x).all()]);print(f"  Pi0 vs antisymmetric entropy drift at 5 cells : pearson {pearsonr(v[:,0],v[:,1])[0]:.2f}, same sign {np.mean(np.sign(v[:,0])==np.sign(v[:,1])):.0%}, slope {np.polyfit(v[:,0],v[:,1],1)[0]:.1f} ; median symmetric part {np.median(v[:,2]):+.1e}")
