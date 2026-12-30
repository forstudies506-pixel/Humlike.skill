"""Test the pose before any painting: balance, tilt, knees, reach, and the black-silhouette test."""
from pose import *
from cfg import CO
from PIL import Image,ImageDraw
import cfg
def com(P,F): T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]); a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]; v=np.einsum('ij,ij->i',a,np.cross(b,c))/6; return ((a+b+c)/4*v[:,None]).sum(0)/v.sum()
def lower(ps,P,c):
    """the lower body first: if the pelvis, thighs and feet are right the rest of the figure can hang on them"""
    out=[]; ok=lambda t,g: out.append(('ok  ' if g else 'FIX ')+t); g=C['girths']; hb,wb=g['hip breadth'],g['waist breadth']; ok(f'hips {hb:.0f} cm across, waist {wb:.0f} cm: {hb/wb:.2f} to 1 (men about 1.05-1.15, women 1.2-1.35, under 1 with a big belly)',.85<hb/wb<1.45)
    if c.get('seat') is not None:
        for s in 'RL':
            u,l,_=ps.leg[s]; sl=np.degrees(np.arcsin(u[1])); b=np.degrees(np.arccos(np.clip(u@l,-1,1))); ok(f'{"left" if s=="L" else "right"} thigh slopes {sl:+.0f} degrees (near level), knee bent {b:.0f} (near 90)',abs(sl)<22 and 65<b<125)
        t=np.degrees(np.arcsin(np.clip(-(ps.G['root']@np.array([0,1.,0]))[2],-1,1))); ok(f'pelvis rolled back {t:.0f} degrees from standing (people roll back 5 to 25 when they sit)',3<t<28)
        hj=(ps.P['upperleg01.L'][1]+ps.P['upperleg01.R'][1])/2; k=(V2c[:,1]<3.2)&(V2c[:,1]>.3); q=P[k&(P[:,1]<ps.seat_y+.02)&(P[:,2]<ps.seat_z[1])]; ok(f'{len(q)} skin points rest flat on the seat, over {np.ptp(q[:,2])*CM if len(q) else 0:.0f} cm of thigh and buttock',len(q)>150 and np.ptp(q[:,2])*CM>20)
        m=(np.abs(P[:,2]-(ps.P["upperleg01.L"][2]))<1.2)&k; w_=np.ptp(P[m][:,0])*CM; ok(f'seated hips {w_:.0f} cm across, {w_/hb:.2f} of standing (flesh spreads, and so do parted thighs)',w_>hb*1.04)
        ft=[ps.P['foot.'+s]+ps.G['foot.'+s]@np.array([0,0,.75]) for s in 'RL']; cm=com(P,F2r); ok(f'weight falls between the seat and the feet',ps.seat_z[0]-.4<cm[2]<max(f[2] for f in ft)+.8)
    return out
def report(c=None,show=True):
    c=c or CFG; ps,P,F2=surface(c); cm=com(P,F2); neck=ps.pt('neck01',r.head['neck01']+np.array([0,-.45,.95])); f={s:ps.P['foot.'+s]+ps.G['foot.'+s]@np.array([0,0,.75]) for s in 'RL'}; w=c.get('weight'); out=[]; ok=lambda t,g: out.append(('ok  ' if g else 'FIX ')+t)
    show and print('  '+displace.report); out+=lower(ps,P,c)
    if w in('L','R'):
        d=(neck[0]-f[w][0])*CM; ok(f'pit of the neck is {abs(d):.0f} cm from the middle of the standing foot (want under 10)',abs(d)<10); d2=np.hypot(cm[0]-f[w][0],0)*CM; ok(f'centre of mass is {d2:.0f} cm to the side of it (want under 12, more only if a staff or second foot shares the load)',d2<12)
        o_='L' if w=='R' else 'R'; hy=(ps.P['upperleg01.'+w][1]-ps.P['upperleg01.'+o_][1])*CM; sy=(ps.P['upperarm01.'+w][1]-ps.P['upperarm01.'+o_][1])*CM; ok(f'hip on the standing side is {hy:+.1f} cm higher (want +1 to +5)',hy>.5); ok(f'shoulder on that side is {sy:+.1f} cm (want lower, so the tilts oppose)',sy<1)
    elif w=='both': lo,hi=sorted((f['R'][0],f['L'][0])); ok(f'neck falls {"between" if lo<neck[0]<hi else "OUTSIDE"} the feet',lo<neck[0]<hi)
    for s in 'RL':
        u,l,_=ps.leg[s]; b=np.degrees(np.arccos(np.clip(u@l,-1,1))); a=np.array(c['leg'+s]['ank'],float); mis=np.linalg.norm(ps.P['foot.'+s][[0,2]]-a[[0,2]])*CM; ok(f'{"left" if s=="L" else "right"} knee bends {b:.0f} degrees'+(f'; the leg cannot reach its foot by {mis:.0f} cm' if mis>1.5 else ''),b<150 and mis<=1.5)
    yaw=lambda n:np.degrees(np.arctan2(*(ps.G[n]@np.array([0,0,1.]))[[0,2]])); a,b,h=yaw('spine05'),yaw('spine01'),yaw('head'); ok(f'hips, chest and head face {a:.0f}, {b:.0f} and {h:.0f} degrees (alive when they differ)',max(a,b,h)-min(a,b,h)>8)
    show and print('\n'.join('  '+q for q in out)); return (ps,P,F2,neck,cm) if show else (ps,P,F2,neck,cm,out,f)
def picture(ps,P,F2,neck,cm,name='check.png'):
    N=normals(P,F2); T=tri(F2); W_,H_=700,int(700*cfg.H/cfg.W); ims=[]
    for eye,at,f in((cfg.EYE,cfg.AT,cfg.FOC*700/cfg.W),((25,1.5,5),(0,1.7,0),1000)):
        cam=Cam(eye,at,f,W_,H_); Z,FI,B0,B1=raster(cam(P),T,W_,H_); m=interp(N,T,FI,B0,B1); m/=np.maximum(np.linalg.norm(m,axis=2,keepdims=True),1e-6); s=np.clip(m@U([-.55,.58,.62]),0,1)*.8+.14; s[FI<0]=.95; im=Image.fromarray((s*255).astype(np.uint8)).convert('RGB'); d=ImageDraw.Draw(im); pr=lambda p:tuple(cam(np.array(p,float)[None])[0][:2]); d.line([pr(neck),pr([neck[0],-8.2,neck[2]])],fill=(210,40,40),width=2); q=pr([cm[0],-8.2,cm[2]]); d.ellipse([q[0]-6,q[1]-6,q[0]+6,q[1]+6],fill=(30,90,220)); ims.append(im)
        if len(ims)==1: sil=Image.fromarray(np.where(FI>=0,0,245).astype(np.uint8)).convert('RGB')
    # and a closer look at the part that is most often wrong
    st=ps.__dict__.get('seat_z'); a=(ps.P['upperleg01.L']+ps.P['upperleg01.R'])/2; at=a+np.array([0,-1.2 if st is None else -2.2,.0 if st is None else 1.6]); e=np.array(cfg.EYE,float)-np.array(cfg.AT,float); cam=Cam(at+e,at,cfg.FOC*700/cfg.W*(1.75 if st is None else 1.35),W_,H_); Z,FI,B0,B1=raster(cam(P),T,W_,H_); m=interp(N,T,FI,B0,B1); m/=np.maximum(np.linalg.norm(m,axis=2,keepdims=True),1e-6); s=np.clip(m@U([-.55,.58,.62]),0,1)*.8+.14; s[FI<0]=.95; ims.append(Image.fromarray((s*255).astype(np.uint8)).convert('RGB'))
    o=Image.new('RGB',(W_*4,H_)); [o.paste(i,(k*W_,0)) for k,i in enumerate((ims[2],ims[0],sil,ims[1]))]; o.save(name)
if __name__=='__main__':
    fresh=os.path.exists('grip.pkl') and os.path.getmtime('grip.pkl')>os.path.getmtime('character.py')
    g=pickle.load(open('grip.pkl','rb'))[0] if fresh else (settle(CFG) if CO['staff'] else solve()[0])      # the slow finger grip is left for the scene step
    picture(*report(g)); print('  wrote check.png: lower body close up, front with plumb line (red) and centre of mass (blue), silhouette, side')
