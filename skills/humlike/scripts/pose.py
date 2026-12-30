from body import *
from cfg import arm,fem
from scipy.optimize import least_squares
U=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def align(a,b):
    a,b=U(a),U(b); c=np.cross(a,b); s=np.linalg.norm(c); 
    return np.eye(3) if s<1e-9 else rot(c,math.degrees(math.atan2(s,a@b)))
def twist_between(n,m,ax):
    ax=U(ax); n=U(n-ax*(n@ax)); m=U(m-ax*(m@ax)); return math.degrees(math.atan2(np.cross(n,m)@ax,n@m))
class Pose:
    def __init__(s,r): s.r=r; s.G={}; s.P={}; s.over={}
    def run(s):
        r=s.r
        for n in r.order:
            p=r.b[n]['parent']; Gp=s.G[p] if p else np.eye(3); hp=(s.P[p]+Gp@(r.head[n]-r.head[p])) if p else r.head[n]+np.array(getattr(s,'shift',(0,0,0)),float)
            s.P[n]=hp; f=s.over.get(n); s.G[n]=f(Gp,hp) if f else Gp
    def pt(s,n,x): return s.P[n]+s.G[n]@(x-s.r.head[n])
    def skin(s,V,W):
        o=np.zeros_like(V)
        for n in s.r.order:
            w=W[:,s.r.ix[n]]; m=w>0
            if m.any(): o[m]+=w[m][:,None]*((V[m]-s.r.head[n])@s.G[n].T+s.P[n])
        for sd in 'RL':      # hip: each point turns about the joint by its own share of the swing, so the buttock and groin keep their bulk instead of collapsing
            lg=[n for n in s.r.order if n.endswith('.'+sd) and (n[:8] in('upperleg','lowerleg') or n[:4] in('foot','toe1','toe2','toe3','toe4','toe5'))]; w=W[:,[s.r.ix[n] for n in lg]].sum(1); m=(w>1e-4)&(w<.9999)&(W[:,[s.r.ix[n] for n in lg if n[:8]!='upperleg']].sum(1)<1e-3)
            if not m.any(): continue
            j='upperleg01.'+sd; Rr=s.G[j]@s.G['root'].T; c=np.clip((np.trace(Rr)-1)/2,-1,1); a=math.acos(c); ax=np.array([Rr[2,1]-Rr[1,2],Rr[0,2]-Rr[2,0],Rr[1,0]-Rr[0,1]]); ax=ax/max(np.linalg.norm(ax),1e-9)
            P0=np.zeros((m.sum(),3)); t=np.zeros(m.sum())
            for n in s.r.order:
                if n in lg: continue
                q=W[m,s.r.ix[n]]; k=q>0
                if k.any(): P0[k]+=q[k][:,None]*((V[m][k]-s.r.head[n])@s.G[n].T+s.P[n]); t+=q
            P0/=np.maximum(t,1e-9)[:,None]; e=P0-s.P[j]; th=(a*w[m])[:,None]; o[m]=s.P[j]+e*np.cos(th)+np.cross(ax,e)*np.sin(th)+ax*(e@ax)[:,None]*(1-np.cos(th))
        return o
def hip_weights(W,V):
    """how much each point of the hip follows the thigh. In front the change is quick, along the groin line from the hip bone to the crotch;
    at the side it passes above the great trochanter; behind it is slow, spread over the whole buttock. V: the reference body"""
    W=W.copy(); x,y,z=V.T; ss=lambda t:(lambda q:q*q*(3-2*q))(np.clip(t,0,1)); arm_=sum(W[:,r.ix[n]] for n in r.ix if n[:8] in('upperarm','lowerarm') or n[:5] in('wrist','finge','metac'))
    for sd,k in(('L',1),('R',-1)):
        X=np.clip(x*k,0,1.9); f=ss((z-.02)/.55); b_=ss((-z-.12)/.55); m_=1-f-b_; yc=f*(1.22+1.0*(X-.10))+m_*(1.45+.62*X)+b_*1.62; bd=f*.60+m_*.80+b_*1.05
        h=ss((yc-y+bd)/(2*bd))*np.where(y>.75,ss((x*k+.02)/.20),(x*k>0)*1.); lg=[n for n in r.order if n.endswith('.'+sd) and (n[:8] in('upperleg','lowerleg') or n[:4] in('foot','toe1','toe2','toe3','toe4','toe5'))]; ii=[r.ix[n] for n in lg]; ot=np.setdiff1d(np.arange(W.shape[1]),ii); L=W[:,ii].sum(1); z_=(y>-1.6)&(y<4.4)&(arm_<.05)&(x*k>-.03); h=np.where(z_,h,L)
        A=np.zeros_like(W[:,ii]); g=L>1e-4; A[g]=W[g][:,ii]/L[g][:,None]; A[~g,lg.index('upperleg01.'+sd)]=1; B=np.zeros_like(W[:,ot]); q=W[:,ot].sum(1); g=q>1e-4; B[g]=W[g][:,ot]/q[g][:,None]; B[~g,list(ot).index(r.ix['root'])]=1
        N=np.zeros_like(W); N[:,ii]=A*h[:,None]; N[:,ot]=B*(1-h)[:,None]; W=np.where(z_[:,None],N,W)
    return W
def press(P,sy,zone,F):
    """flesh meeting a seat: what would sink through is flattened and pushed out sideways, so sitting hips are about a tenth wider"""
    E=np.unique(np.sort(np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2),1),axis=0); dg=np.zeros(len(P)); np.add.at(dg,E.ravel(),1); d=np.clip(sy-P[:,1],0,None)*(zone>0)*np.clip(zone*1.5,0,1); q=d.copy()
    for _ in range(26): S_=np.zeros(len(P)); np.add.at(S_,E[:,0],q[E[:,1]]); np.add.at(S_,E[:,1],q[E[:,0]]); q=np.maximum(.4*q+.6*S_/np.maximum(dg,1),0)
    N=normals(P,F); N[:,1]=0; N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),.35); out=P+N*(np.minimum(q,.40)*.75*np.exp(-np.clip(P[:,1]-sy,0,None)/.75))[:,None]; over=np.clip(sy-out[:,1],0,None); flat=sy-.03*(1-np.exp(-over/.3)); out[:,1]=np.where(over>0,out[:,1]*(1-zone)+flat*zone,out[:,1]); return out
def rel(ax,deg): return lambda Gp,h: Gp@rot(ax,deg)               # axis in rest space
def rels(*l):
    M=np.eye(3)
    for ax,d in l: M=M@rot(ax,d)
    return lambda Gp,h: Gp@M
def spot(ps,at):
    """a place to put a wrist: an (x,y,z) point, or ('thigh','L',t,out,up): t of the way from hip to knee, lifted clear of the leg"""
    if not isinstance(at[0],str): return np.array(at,float)
    _,sd,t,out,up=at; a,b=ps.P.get('upperleg01.'+sd,r.head['upperleg01.'+sd]),ps.P.get('lowerleg01.'+sd,r.head['lowerleg01.'+sd]); d=U(b-a); n=U(np.array([0,1.,0])-d*d[1]); return a+(b-a)*t+n*up+np.cross(n,d)*out*(1 if sd=='L' else -1)
def build(cfg):
    ps=Pose(r); o=ps.over; X,Y,Z=np.eye(3)
    for k,v in cfg['rel'].items(): o[k]=rels(*v)
    for sd in 'RL':
        a=cfg['arm'+sd]; ps.arm=getattr(ps,'arm',{}); La,Lb=np.linalg.norm(r.head['lowerarm01.'+sd]-r.head['upperarm01.'+sd]),np.linalg.norm(r.head['wrist.'+sd]-r.head['lowerarm01.'+sd]); u=U(r.head['lowerarm01.'+sd]-r.head['upperarm01.'+sd]); f=U(r.head['wrist.'+sd]-r.head['lowerarm01.'+sd]); hn=np.cross(u,f)
        def aim(h,a=a,sd=sd,La=La,Lb=Lb):
            if 'at' not in a: return U(a['up']),U(a['fo'])
            v=spot(ps,a['at'])-h; d=min(np.linalg.norm(v),(La+Lb)*.998); v=U(v); c=np.clip((La*La+d*d-Lb*Lb)/(2*La*d),-1,1); q=np.array(a.get('el',(.9 if sd=='L' else -.9,-.1,-.45)),float); q=U(q-v*(q@v)); e=v*c*La+q*La*math.sqrt(1-c*c); return U(e),U(v*d-e)
        def ua(Gp,h,u=u,hn=hn,k=.45,sd=sd,aim=aim):
            D1,D2=ps.arm[sd]=aim(h); A=align(Gp@u,D1)@Gp; t=twist_between(A@hn,np.cross(D1,D2),D1); return rot(D1,t*k)@A
        def ub(Gp,h,hn=hn,sd=sd): D1,D2=ps.arm[sd]; t=twist_between(Gp@hn,np.cross(D1,D2),D1); return rot(D1,t)@Gp
        o['upperarm01.'+sd]=ua; o['upperarm02.'+sd]=ub
        o['lowerarm01.'+sd]=lambda Gp,h,f=f,sd=sd: align(Gp@f,ps.arm[sd][1])@Gp
        mc=lambda i:r.head[f'finger{i}-1.{sd}']; hd=U(mc(3)-r.head['wrist.'+sd]); tip=r.tail[f'finger3-3.{sd}']; d31=U(r.tail[f'finger3-1.{sd}']-mc(3)); pn=(tip-mc(3)); pn=pn-hd*(pn@hd)
        ac=U(mc(5)-mc(2)); pn=pn-ac*(pn@ac); pn=U(pn); Dh,Np=U(a['hd']),U(a['pn'])
        def tw(Gp,h,hd=hd,pn=pn,Dh=Dh,Np=Np,sd=sd,k=.55):
            D2=ps.arm[sd][1]; A=align(Gp@hd,Dh)@Gp; t=twist_between(A@pn,Np,Dh); return rot(D2,t*k)@Gp
        o['lowerarm02.'+sd]=tw
        def wr(Gp,h,hd=hd,pn=pn,Dh=Dh,Np=Np): A=align(Gp@hd,Dh)@Gp; return rot(Dh,twist_between(A@pn,Np,Dh))@A
        o['wrist.'+sd]=wr
        for i in(2,3,4,5):
            for j in(1,2,3):
                nm=f'finger{i}-{j}.{sd}'; dr=U(r.tail[nm]-r.head[nm]); ax=ac-dr*(ac@dr); ax=U(ax); 
                if np.cross(ax,dr)@pn<0: ax=-ax
                fl=a['fl'][i-2][j-1]; l=[(ax,fl)]
                if j==1: l=[(pn,a['sp'][i-2])]+l
                o[nm]=rels(*l)
        # thumb: three free rotations given in a hand frame (hd, ac, pn)
        for j in(1,2,3): o[f'finger1-{j}.{sd}']=rels(*[({'h':hd,'a':ac,'p':pn}[c],d) for c,d in a['th'][j-1]])
        for i in range(1,5):
            if 'mc' in a: o[f'metacarpal{i}.{sd}']=rels((hd,a['mc'][i-1][0]),(ac,a['mc'][i-1][1]))
        ps.fr=getattr(ps,'fr',{}); ps.fr[sd]=(hd,ac,pn)
    ps.shift=list(cfg.get('shift',(0,0,0))); ps.leg={}; AH=r.head['foot.L'][1]+8.196
    for sd in 'RL':
        a=cfg['leg'+sd]; hr,kr,fr_=r.head['upperleg01.'+sd],r.head['lowerleg01.'+sd],r.head['foot.'+sd]; u,f=U(kr-hr),U(fr_-kr); L1,L2=np.linalg.norm(kr-hr),np.linalg.norm(fr_-kr); ank=np.array(a['ank'],float); ank[1]=-8.196+AH if ank[1]<-7.2 else ank[1]+AH-.816; yaw=math.radians(a['yaw']); pole=U(np.array([math.sin(yaw),a.get('py',.0),math.cos(yaw)]))
        fwd=lambda d,z:U(z-d*(z@d)); fr3=lambda d,z:np.stack([d,fwd(d,z),np.cross(d,fwd(d,z))],1); zr=np.array([0,0,1.])
        def ik(h,ank=ank,L1=L1,L2=L2,pole=pole):
            v=ank-h; d=min(np.linalg.norm(v),(L1+L2)*.9995); v=U(v); c=(L1*L1+d*d-L2*L2)/(2*L1*d); s_=math.sqrt(max(0,1-c*c)); pp=U(pole-v*(pole@v)); k=h+L1*(v*c+pp*s_); return U(k-h),U(h+v*d-k),pp
        def th(Gp,h,ik=ik,u=u,sd=sd): d1,d2,pp=ik(h); ps.leg[sd]=(d1,d2,pp); return fr3(d1,pp)@fr3(u,zr).T
        def lw(Gp,h,f=f,sd=sd): d1,d2,pp=ps.leg[sd]; return fr3(d2,pp if abs(d2@pp)<.98 else d1)@fr3(f,zr).T        # a true hinge: the shin stays in the plane of the thigh and kneecap
        tr_=r.tail['foot.'+sd]-fr_; ry=math.atan2(tr_[0],tr_[2])
        def ft(Gp,h,a=a,yaw=yaw,ry=ry): return rot(Y,math.degrees(yaw-ry))@rot(X,a.get('pitch',0))@rot(Z,a.get('roll',0))
        o['upperleg01.'+sd]=th; o['lowerleg01.'+sd]=lw; o['foot.'+sd]=ft
    st=cfg.get('seat'); ps.run(); w=cfg.get('weight')
    if st is not None:       # sitting: the seat carries the pelvis. Its height is the back of the knee (popliteal), and the hip joints stay .046 of height above it
        ps.seat_y=-8.196+19.69*st.get('height',.238 if fem else .245)
        for _ in range(2): ps.shift[1]+=ps.seat_y+st.get('sit',19.69*.046)-(ps.P['upperleg01.L'][1]+ps.P['upperleg01.R'][1])/2; ps.run()
    elif w:
        for _ in range(4):
            dy=[]
            for sd in ('RL' if w=='both' else w):
                h=ps.P['upperleg01.'+sd]; ank=np.array(cfg['leg'+sd]['ank'],float); ank[1]=-8.196+AH if ank[1]<-7.2 else ank[1]+AH-.816; T=(np.linalg.norm(r.head['lowerleg01.'+sd]-r.head['upperleg01.'+sd])+np.linalg.norm(r.head['foot.'+sd]-r.head['lowerleg01.'+sd]))*cfg.get('reach',.9985); dy.append(ank[1]+math.sqrt(max(T*T-(h[0]-ank[0])**2-(h[2]-ank[2])**2,1.))-h[1])
            ps.shift[1]+=min(dy); ps.run()
    if any('at' in cfg['arm'+q] for q in 'RL'): ps.run()
    return ps
X,Y,Z_=np.eye(3)
def stance(p):
    """share the pelvis-to-chest and chest-to-head turns out along the spine, as vertebrae do"""
    z,y,x=p['spine']; ny,nz,nx=p['neck']; rel={'root':[(Y,p['root'][0]),(Z_,p['root'][1]),(X,p['root'][2])]}
    for b,(a_,b_,c_) in zip(('spine05','spine04','spine03','spine02','spine01'),((.22,.18,.25),(.26,.22,.25),(.24,.22,.20),(.16,.20,.15),(.12,.18,.15))): rel[b]=[(Z_,z*a_),(Y,y*b_),(X,x*c_)]
    for b,(a_,b_,c_) in zip(('neck01','neck02','neck03','head'),((.25,.2,.15),(.25,.2,.25),(.2,.2,.25),(.3,.4,.35))): rel[b]=[(Y,ny*a_),(Z_,nz*b_),(X,nx*c_)]
    rel.update({'clavicle.R':[(Z_,-9),(Y,-6)],'shoulder01.R':[(Z_,-5)],'clavicle.L':[(Z_,-3)],'shoulder01.L':[(Z_,-2)]})
    return dict(rel=rel,armR=arm('R'),armL=arm('L'),legR=dict(p['legR']),legL=dict(p['legL']),shift=p['shift'],weight=p.get('weight'),reach=p.get('reach',.9985),seat=p.get('seat'))
CFG=stance(C['pose'])
def staff_axis(cfg,rs=.168):
    ps=build(cfg); hd,ac,pn=ps.fr['L']; w='wrist.L'; g=lambda v:ps.G[w]@v; m2,m5=ps.pt(w,r.head['finger2-1.L']),ps.pt(w,r.head['finger5-1.L']); mid=m2*.5+m5*.5; acp=U(ac-hd*(ac@hd)); return mid+g(pn)*(rs+.165)+g(hd)*.13,U(-g(acp)+g(hd)*.20)
def solve_grip(cfg,rs=.168):
    """fingers and thumb close until every joint rests on the staff"""
    ps=build(cfg); keep=(cfg.get("shift"),cfg.get("weight")); cfg={**cfg,"shift":tuple(ps.shift),"weight":None}; hd,ac,pn=ps.fr['L']; w='wrist.L'; g=lambda v:ps.G[w]@v
    m2,m5=ps.pt(w,r.head['finger2-1.L']),ps.pt(w,r.head['finger5-1.L']); mid=m2*.5+m5*.5
    acp=U(ac-hd*(ac@hd)); ax=U(-g(acp)+g(hd)*.20); c=mid+g(pn)*(rs+.165)+g(hd)*.13
    ft=[.125,.110,.095]
    def dist(p): q=p-c; return np.linalg.norm(q-ax*(q@ax))
    tip=[1.,1.,.94]
    for i in(2,3,4,5):
        k=.86 if i==5 else 1.; a=[0.,0.,0.]
        for jn in(1,2,3):              # close one joint at a time until that segment meets the staff
            for d in np.arange(0,112,2.0):
                b=list(a); b[jn-1]=d; cc={**cfg,'armL':{**cfg['armL'],'fl':[tuple(b) if q==i else cfg['armL']['fl'][q-2] for q in(2,3,4,5)]}}; p=build(cc)
                A=p.P[f'finger{i}-{jn}.L']; B=p.pt(f'finger{i}-{jn}.L',r.tail[f'finger{i}-{jn}.L']); m=min(dist(A+(B-A)*t) for t in((.75,1.) if jn<3 else(.6,1.)))
                if m<rs+ft[jn-1]*k+(.015,.005,.0)[jn-1] or d>=(80,100,70)[jn-1]: break
            a[jn-1]=max(0,d-1)
        fl=list(cfg['armL']['fl']); fl[i-2]=tuple(a); cfg={**cfg,'armL':{**cfg['armL'],'fl':fl}}
    fr=U(np.cross(ax,[1,0,0])); fr=fr if fr[2]>0 else -fr; lf=U(np.cross(ax,fr)); lf=lf if lf[0]<0 else -lf     # front and viewer-left of the staff
    p=build(cfg); hi=p.pt('finger2-2.L',(r.head['finger2-2.L']+r.tail['finger2-2.L'])/2); h=(hi-c)@ax
    tipT=c+ax*(h+.12)+fr*.27+lf*.27; ipT=c+ax*(h+.20)-fr*.08+lf*.36
    def f(a):
        cc={**cfg,'armL':{**cfg['armL'],'th':[[('h',a[0]),('a',a[1]),('p',a[2])],[('h',a[3]),('a',a[4]),('p',a[5])],[('a',a[6]),('p',a[7])]]}}
        p=build(cc); q0=p.P['finger1-1.L']; mp=p.P['finger1-2.L']; IP=p.P['finger1-3.L']; tp=p.pt('finger1-3.L',r.tail['finger1-3.L'])
        pen=[min(0,dist(A+(B-A)*t)-rs-.115)*8 for A,B in((q0,mp),(mp,IP),(IP,tp)) for t in(.4,.7,1.)]; side=[min(0,((x_-c)@lf)-m)*5 for x_,m in((mp,.10),(IP,.24),((IP+tp)/2,.24))]
        return list((tp-tipT)*4)+list((IP-ipT)*3)+pen+side+list(np.array(a)*[.0016,.0016,.0016,.005,.0022,.0022,.003,.003])
    best=None; rng=np.random.default_rng(0)
    for k in range(22):
        q=least_squares(f,np.clip(rng.normal(0,24,8),[-80]*3+[-23,-65,-65,-70,-70],[80]*3+[23,65,65,70,70]),bounds=([-85]*3+[-25,-70,-70,-75,-75],[85]*3+[25,70,70,75,75]),diff_step=.02)
        if best is None or q.cost<best.cost: best=q
    a=best.x; cfg={**cfg,'armL':{**cfg['armL'],'th':[[('h',a[0]),('a',a[1]),('p',a[2])],[('h',a[3]),('a',a[4]),('p',a[5])],[('a',a[6]),('p',a[7])]]}}
    p=build(cfg); print('  thumb-tip error',np.round(np.linalg.norm(p.pt('finger1-3.L',r.tail['finger1-3.L'])-tipT),3),'finger tips',np.round([np.linalg.norm(p.pt(f'finger{i}-3.L',r.tail[f'finger{i}-3.L'])-p.pt(f'finger{i+1}-3.L',r.tail[f'finger{i+1}-3.L'])) for i in(2,3,4)],3))
    cfg['shift'],cfg['weight']=keep; return cfg,c,ax
ids=np.isin(G,['body','helper-l-eye','helper-r-eye']); FF=F[ids]; W=r.matrix(len(V))
def smooth_w(W,names,it):
    m=np.zeros(len(V),bool)
    for n in names: m|=W[:,r.ix[n]]>.02
    E=np.unique(np.sort(np.stack([FF,np.roll(FF,-1,1)],-1).reshape(-1,2),1),axis=0); d=np.zeros(len(V)); np.add.at(d,E.ravel(),1)
    for _ in range(it):
        S=np.zeros_like(W); np.add.at(S,E[:,0],W[E[:,1]]); np.add.at(S,E[:,1],W[E[:,0]]); A=.5*W+.5*S/np.maximum(d,1)[:,None]; W=np.where((m&(d>0))[:,None],A,W)
    return W
W=smooth_w(W,[n for n in r.order if n.startswith('finger') or n.startswith('metac')],9)
W=smooth_w(W,[n for n in r.order if n[:8] in('upperarm','lowerarm','shoulder','clavicle','upperleg','lowerleg')],5); W=hip_weights(W,VC)
from sculpt import displace
V1,F1,(W1,)=subdiv(V,FF,[W]); V2r,F2r,(W2_,)=subdiv(V1,F1,[W1]); V1c,_,_=subdiv(VC,FF,[W]); V2c,_,_=subdiv(V1c,F1,[W1])      # V2c: the same points on the reference body
def untip(P):
    """the points of the chest are taken off the shape: a smooth surface is fitted through the skin around each and laid over it. On a bare male chest they are only painted"""
    P=P.copy(); N_=normals(P,F2r); ri,ro=(.62,1.15) if not fem else (.34,.80)
    for sg in(1,-1):
        c=int(np.argmin(np.hypot(V2c[:,0]-1.13*sg,V2c[:,1]-6.46)+9*(V2c[:,2]<.9))); near=np.where((np.linalg.norm(P-P[c],axis=1)<ro)&(V2c[:,2]>.3)&(V2c[:,1]>5))[0]; n=N_[near].mean(0); n/=np.linalg.norm(n); a=np.cross([0,1,0],n); a/=np.linalg.norm(a); b=np.cross(n,a); q=P[near]-P[c]; u,v,h=q@a,q@b,q@n; d=np.hypot(u,v); dg=3 if not fem else 4
        A=np.stack([u**i*v**j for i in range(dg+1) for j in range(dg+1-i)],1); rg=d>ri*.72; w=np.ones(len(d)); co=np.linalg.lstsq(A[rg],h[rg],rcond=None)[0]; t=np.clip((ri*1.25-d)/(ri*.6),0,1); t=t*t*(3-2*t); P[near]+=n*((A@co-h)*t)[:,None]
    return P
V2r=untip(V2r); V2d=displace(V2c,F2r,rc,V2r,r)
_legz=np.clip(sum(W2_[:,r.ix[n]] for n in r.ix if n[:8]=='upperleg' or n in('root','spine05') or n[:6]=='pelvis'),0,1)*(V2c[:,1]<3.2)
_E2=np.unique(np.sort(np.stack([F2r,np.roll(F2r,-1,1)],-1).reshape(-1,2),1),axis=0); _d2=np.zeros(len(V2r)); np.add.at(_d2,_E2.ravel(),1); _d2=np.maximum(_d2,1)[:,None]
_hipw={sd:np.clip(sum(W2_[:,r.ix[n]] for n in r.ix if n.endswith('.'+sd) and n[:8]=='upperleg'),0,1) for sd in 'RL'}
def relax(P,m,it):
    """soft tissue in a fold evens itself out: smooth only where m>0"""
    for _ in range(it): S_=np.zeros_like(P); np.add.at(S_,_E2[:,0],P[_E2[:,1]]); np.add.at(S_,_E2[:,1],P[_E2[:,0]]); P=P+(S_/_d2-P)*(.55*m)[:,None]
    return P
def swing(ps,sd): return ps.G['root'].T@ps.leg[sd][0]      # thigh direction seen from the pelvis; z forward
def fleshed(ps,cfg,P):
    """a posed skin: the groin fold settles, and flesh rests on its seat if there is one"""
    for sd in 'RL':
        d=swing(ps,sd); f=float(np.clip((math.degrees(math.atan2(d[2],-d[1]))-22)/45,0,1))
        if f>0: w=_hipw[sd]; m=np.clip(4*w*(1-w)*1.6,0,1)*(V2c[:,2]>-.35)*(V2c[:,1]>.6)*f; P=relax(P,m,int(26*f))
    st=cfg.get('seat')
    if st is None: return P
    hz=(ps.P['upperleg01.L'][2]+ps.P['upperleg01.R'][2])/2; ps.seat_z=(hz-1.55,min(ps.P['lowerleg01.'+s][2] for s in 'RL')-1.05); z=P[:,2]; zone=_legz*np.clip((ps.seat_z[1]-z)/.35,0,1); return press(P,ps.seat_y,zone,F2r)
def surface(cfg):
    ps=build(cfg); return ps,fleshed(ps,cfg,ps.skin(V2d,W2_)),F2r
def lay_hands(cfg):
    """a hand told to rest on a thigh is raised or lowered until it touches: no hovering, no sinking in"""
    from scipy.spatial import cKDTree
    who=[q for q in 'RL' if isinstance(cfg['arm'+q].get('at',(0,))[0],str)]
    if not who: return cfg
    hw={q:sum(W2_[:,r.ix[n]] for n in r.ix if n.endswith('.'+q) and n[:5] in('finge','metac','wrist'))>.6 for q in who}; lg=sum(W2_[:,r.ix[n]] for n in r.ix if n[:8] in('upperleg','lowerleg'))>.7
    for it in range(6):
        ps,P,_=surface(cfg); N=normals(P,F2r); T=cKDTree(P[lg]); mv=0
        for q in who: d,i=T.query(P[hw[q]],k=4); h=((P[hw[q]][:,None]-P[lg][i])*N[lg][i]).sum(2).mean(1); near=d.min(1)<.8; g=np.percentile(h[near],3) if near.any() else .5; at=list(cfg['arm'+q]['at']); dz=float(np.clip(.055-g,-.5,.5)); at[4]+=dz; mv=max(mv,abs(dz)); cfg={**cfg,'arm'+q:{**cfg['arm'+q],'at':tuple(at)}}
        if mv<.02: break
    print('  hands on thighs: settled to within %.1f cm'%(mv*CM)); return cfg
def settle(cfg):
    """lower the pelvis until the seat carries it: the underside would sink about 2.5 cm in, and that much flesh is pressed flat"""
    if cfg.get('seat') is None: return cfg
    z=(V2c[:,1]<2.4)&(V2c[:,1]>.2)&(_legz>.9)
    for _ in range(4):
        ps=build(cfg); P=ps.skin(V2d,W2_); hz=ps.P['upperleg01.L'][2]; k=z&(P[:,2]<hz+1.6); st=dict(cfg['seat']); st['sit']=st.get('sit',19.69*.046)-(np.percentile(P[k][:,1],2)-(ps.seat_y-.20)); cfg={**cfg,'seat':st}
    print('  hip joints rest %.1f cm above the seat'%(st['sit']*CM)); return cfg
def solve():
    global CFG
    CFG=settle(CFG)
    if C['costume']['staff']: return solve_grip(lay_hands(CFG))
    return lay_hands(CFG),np.array([99.,0,0]),np.array([0,1.,0])
if __name__=='__main__': pickle.dump(solve(),open('grip.pkl','wb'))
