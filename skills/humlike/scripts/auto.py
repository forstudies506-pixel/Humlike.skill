"""Correct the pose until the figure would stay up, then frame it. Everything check.py calls a fault is repaired here, so nobody has to read about it."""
import sys,json,os,copy
if os.path.exists('auto.json'): os.remove('auto.json')
from check import *
from cfg import USER
A=json.loads(sys.argv[1]) if len(sys.argv)>1 else {}; p=copy.deepcopy(C['pose']); fixed=[]
def lst(d,k): d[k]=list(d[k]); return d[k]
def step(p):
    c=stance(p); c=settle(c) if c.get('seat') is not None else c; ps,P,F2,neck,cm,out,f=report(c,False); bad=[o for o in out if o[:3]=='FIX']; w=p.get('weight'); done=[]
    for b in bad:
        if any(q in b for q in('pit of the neck','centre of mass','OUTSIDE')) and 'move' not in done:
            tx=f[w][0] if w in('L','R') else (f['R'][0]+f['L'][0])/2; dx=.6*(neck[0]-tx)+.4*(cm[0]-tx)
            for sd in 'RL': lst(p['leg'+sd],'ank')[0]+=dx
            done.append('move'); fixed.append('balance')
        elif 'hip on the standing side' in b: lst(p,'root')[1]+=4 if w=='L' else -4; fixed.append('hip tilt')
        elif 'shoulder on that side' in b: lst(p,'spine')[0]+=-5 if w=='L' else 5; fixed.append('shoulder tilt')
        elif 'cannot reach' in b:
            sd='L' if b.startswith('FIX left') else 'R'; h=ps.P['upperleg01.'+sd]; a=lst(p['leg'+sd],'ank'); a[0]+=(h[0]-a[0])*.14; a[2]+=(h[2]-a[2])*.14; fixed.append('foot reach')
        elif 'hips, chest and head' in b: lst(p,'neck')[0]+=-9 if p['root'][0]>=0 else 9; fixed.append('head turn')
        elif 'thigh slopes' in b:
            sd='L' if b.startswith('FIX left') else 'R'; u,l,_=ps.leg[sd]; sl=np.degrees(np.arcsin(u[1])); kn=np.degrees(np.arccos(np.clip(u@l,-1,1)))
            if abs(sl)>=22: p['seat']['height']=float(np.clip(p['seat'].get('height',.245)+.0032*sl,.16,.40))
            if not 65<kn<125: lst(p['leg'+sd],'ank')[2]+=.45 if kn>=125 else -.45
            fixed.append('seat height')
    return ps,P,out,bad
for it in range(7):
    ps,P,out,bad=step(p)
    if not bad: break
o=dict(pose={k:p[k] for k in('root','spine','neck','legR','legL','seat') if k in p}) if fixed else {}
# ---- framing: the whole figure, half or head and shoulders, however the pose spreads
fr=A.get('frame') or 'full'; U_=json.loads(json.dumps(C['camera'])); hd=ps.P['head']; Gh=ps.G['head']; wh=U_['W']/U_['H']
if 'camera' not in USER or fr!='full':
    top=(hd+Gh@np.array([0,{'pointed':5.0,'wide':3.4}.get((CO['hat'].get('kind','wide') if isinstance(CO['hat'],dict) else CO['hat']) or '',2.35+.5*(C['hair']['style'] in('curly','afro','windswept')))+1.3*bool(A.get('horns')),0]))
    e=np.array(U_['eye'],float); a0=np.array(U_['at'],float); dr=e-a0
    if fr=='portrait': f3=Gh@np.array([.30,.02,1.]); dr=U(f3*np.array([1,.4,1]))*17.; Q=np.stack([top,hd+Gh@np.array([0,-2.9,0]),hd+Gh@np.array([-2.6,0,0]),hd+Gh@np.array([2.6,0,0])]); mg=.95
    elif fr=='half': pv=ps.P['root'] if 'root' in ps.P else ps.P['upperleg01.L']; k=P[:,1]>pv[1]-.6; Q=np.concatenate([P[k][::40],top[None]]); mg=.94
    else:
        Q=np.concatenate([P[::60],top[None]]); mg=.86
        if A.get('style')=='comic': dr=np.array([dr[0]*1.6,-3.4,22.])
        if CO['cape'] or CO['robe']: Q=np.concatenate([Q,Q*np.array([1.12,1,1])])
    at=Q.mean(0)
    for _ in range(12):
        cam=Cam(at+dr,at,1000.,1000*wh,1000); q=cam(Q); x0,x1,y0,y1=q[:,0].min(),q[:,0].max(),q[:,1].min(),q[:,1].max(); D=np.linalg.norm(dr); at=at+((x0+x1)/2-500*wh)*D/1000*cam.M[0]-((y0+y1)/2-500)*D/1000*cam.M[1]
    k=min(mg*1000/(y1-y0),mg*1000*wh/(x1-x0)); o['camera']=dict(eye=[round(float(v),3) for v in at+dr],at=[round(float(v),3) for v in at],focal=round(1000*k*U_['H']/1000))
json.dump(o,open('auto.json','w')); print(json.dumps(dict(ok=len(out)-len(bad),n=len(out),left=[b[4:] for b in bad],fixed=sorted(set(fixed)))))
