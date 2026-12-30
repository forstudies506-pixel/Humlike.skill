"""Solve the body sliders until a virtual tape measure reads the girths asked for."""
import os; os.environ['NOTUNE']='1'
from measure import *; from scipy.optimize import least_squares
CM=C['height_cm']
# very muscular but human: wrist near the top of the measured range, the rest from classic wrist/chest ratios
goal=C['girths']
names=['measure/measure-wrist-circ','measure/measure-upperarm-circ','armslegs/L-lowerarm-scale','measure/measure-neck-circ','measure/measure-bust-circ','measure/measure-waist-circ','measure/measure-hips-circ','measure/measure-thigh-circ','measure/measure-calf-circ','hand','measure/measure-upperarm-length','measure/measure-lowerarm-length','hip/hip-scale-horiz','hip/hip-scale-depth','hip/hip-trans','measure/measure-upperleg-height','measure/measure-lowerleg-height','oval/waist-breadth','oval/waist-depth','oval/hip-breadth','oval/hip-depth','oval/crest-breadth']
def load(n):
    D=np.zeros_like(V); 
    for l in open(R+'targets/'+n+'.target'):
        if l[0]!='#' and l.strip(): a=l.split(); D[int(a[0])]+=[float(q) for q in a[1:4]]
    return D
def pair(n): return tuple(load(q) for q in SUF[n]) if n in SUF else (load(n+'-incr'),load(n+'-decr'))
DD=[]
OV=[n for n in names if n[:5]=='oval/']; TG=[n for n in names if n not in OV]
for n in TG:
    if n=='hand': a=[pair(f'armslegs/{q}-hand-scale') for q in 'lr']; DD.append((a[0][0]+a[1][0],a[0][1]+a[1][1]))
    elif 'L-lowerarm' in n: a=[pair(f'armslegs/{q}-lowerarm-scale-{h}') for q in 'lr' for h in('vert','depth')]; DD.append((sum(q[0] for q in a),sum(q[1] for q in a)))
    else: DD.append(pair(n))
B0=V.copy()
def make(w): return oval(B0+sum((d[0]*x if x>=0 else d[1]*-x) for d,x in zip(DD,w)),*w[len(TG):])
gk=list(goal); WG={'upper arm length':6,'shin length':9,'hip girth':9,'waist depth':0,'hip depth':0,'chest breadth':0}
def f(w): o,_=tape(make(w),CM,False); return [(o[k]/goal[k]-1)*WG.get(k,10) for k in gk]+list(.05*np.array(w)*np.array([.6 if n in OV else 1. for n in names]))
PF=os.path.join(HERE,'presets.json'); PS=json.load(open(PF)) if os.path.exists(PF) else {}; key=f"{C['sex']}-{C['build']}"; x0=np.clip([PS.get(key,{}).get(n,.05) for n in names],-2.39,2.59)      # start from a solved body of the same sex and build
def go(x0,n): return least_squares(f,x0,bounds=(-2.4,2.6),diff_step=.05,max_nfev=n)
q=go(x0,8 if key in PS else 26); o_,_=tape(make(q.x),CM,False)
if key in PS and max(abs(o_[k]/goal[k]-1) for k in gk if WG.get(k,10)>0)>.03: q=go(q.x,18)
if os.environ.get('PRESET'): json.dump(dict(zip(names,[round(float(v),4) for v in q.x])),open('preset.json','w'))
out={}
for n,w in zip(names,q.x):
    if 'L-lowerarm' in n:
        for s_ in 'lr':
            for h in('vert','depth'): out[f'armslegs/{s_}-lowerarm-scale-{h}']=float(w)
    else: out[n]=float(w)
json.dump(out,open('weights.json','w')); o,k=tape(make(q.x),CM,False)
for k_ in gk: print(f'  {k_:18s} asked {goal[k_]:6.1f}  got {o[k_]:6.1f} cm'+('' if abs(o[k_]/goal[k_]-1)<.035 else '   <-- off by more than 3%'))
