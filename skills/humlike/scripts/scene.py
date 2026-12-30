"""Dress and stage the posed body as real geometry: skin, garments with thickness and folds, hair, beard, staff, footwear, ground."""
from pose import *
import cfg, cloth
from cfg import C,CO,EX,SKIN,TOP,TROU,BELT,SCAR,HAIR,STAF,WRAP,BAND,METL,BOOT,ROCK,CAPE,ROBE,HAT
from cfg import EYE_ as EYEM
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator as PC
GY=-8.30; HC=C['hair']; BC=C['beard']
pcfg,sc,sax=pickle.load(open('grip.pkl','rb')); ps,Pskin,FB=surface(pcfg); RS=.168
nb=len(V2r); XA=V2r; X0=V2c; ix=r.ix; Nrest=normals(X0,FB); x,y,z=X0.T          # X0: where each point sits on the reference body
wsum=lambda names:sum(W2_[:,ix[n]] for n in names if n in ix); allb=list(ix)
armW={s:wsum([n for n in allb if n.endswith('.'+s) and (n[:8] in('upperarm','lowerarm') or n[:5]in('wrist','finge','metac'))]) for s in 'RL'}; armw=armW['R']+armW['L']
torso=armw<.25; headw=wsum([n for n in allb if n in('head','neck03','neck02') or n[:4] in('jaw','ocul','levi','leva','temp','orbi','oris','risi','riso','tong','spec','eye.')])
E_=np.unique(np.sort(np.stack([FB,np.roll(FB,-1,1)],-1).reshape(-1,2),1),axis=0); dg=np.zeros(nb); np.add.at(dg,E_.ravel(),1)
from scipy.sparse import coo_matrix
_ad=coo_matrix((np.ones(2*len(E_)),(np.r_[E_[:,0],E_[:,1]],np.r_[E_[:,1],E_[:,0]])),shape=(nb,nb)).tocsr(); _dg=np.maximum(dg,1)
def lap(A,it,k=.6):
    A=np.asarray(A,float).copy(); d=_dg if A.ndim==1 else _dg[:,None]
    for _ in range(it): A=(1-k)*A+k*(_ad@A)/d
    return A
Pbase=fleshed(ps,pcfg,ps.skin(V2r,W2_)); BL=3.40; SIT=pcfg.get('seat') is not None      # BL: the belt line, just under the navel (.59 of height). Worn lower, the pelvis reads as squashed
rng=np.random.default_rng(4)
def vnoise(Q,f,seed):
    g=np.random.default_rng(seed).random((32,32,32)); q=Q*f+100; i=np.floor(q).astype(int); t=q-i; t=t*t*(3-2*t); o=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1): o=o+g[(i[:,0]+a)%32,(i[:,1]+b)%32,(i[:,2]+c)%32]*(t[:,0] if a else 1-t[:,0])*(t[:,1] if b else 1-t[:,1])*(t[:,2] if c else 1-t[:,2])
    return o*2-1
ridge=lambda ph:(1-np.abs((ph%1)*2-1))**1.6
parts=[]
def add(P,F,mat,R0=None,tag=0,keep=None,s=None):
    """put a mesh in the scene: P points, F quads, mat a material number, R0 per-point coordinates for texture"""
    P=np.asarray(P,float); R0=P+[300.,0,0] if R0 is None else R0; parts.append((P,np.asarray(F),np.zeros(len(P)) if s is None else np.asarray(s,float),np.full(len(P),mat) if np.isscalar(mat) else mat,R0,np.full(len(P),tag),np.ones(len(P)) if keep is None else keep))
def grid(nu,nv,wrap=False):
    i,j=np.meshgrid(np.arange(nu-1),np.arange(nv if wrap else nv-1),indexing='ij'); id_=lambda a,b:(a*nv+b%nv).ravel(); return np.stack([id_(i,j),id_(i+1,j),id_(i+1,j+1),id_(i,j+1)],1)
# distance along each arm, for sleeves
Sa=np.zeros(nb); LU,LF=[np.linalg.norm(rc.head[b+'.R']-rc.head[a+'.R']) for a,b in(('upperarm01','lowerarm01'),('lowerarm01','wrist'))]
for s in 'RL':
    a,b,c=[rc.head[n+'.'+s] for n in('upperarm01','lowerarm01','wrist')]
    for n in allb:
        if not n.endswith('.'+s): continue
        w=W2_[:,ix[n]]
        if n.startswith('upperarm'): Sa+=w*((X0-a)@U(b-a))
        elif n.startswith('lowerarm'): Sa+=w*((X0-b)@U(c-b)+LU)
        elif n[:5] in('wrist','metac','finge'): Sa+=w*(LU+LF+.5)
# ---------------- skin
mat=np.full(nb,SKIN); q=np.array(['eye' in g for g in G[ids]]); ef=np.concatenate([q]*4); ef=np.concatenate([ef]*4); eyeV=np.zeros(nb,bool); eyeV[np.unique(FB[ef])]=1; mat[eyeV]=EYEM
ec=np.mean([np.abs(X0[eyeV&(x*k>0)].mean(0)) for k in(-1,1)],0)
def ear_points():      # which points of the head are ear, read from the body model's own ear control, so hair never grows or tints there
    D=np.zeros_like(VC); [target(D,f'ears/{q_}-ear-wing-incr',1.) for q_ in 'lr']; m_=np.linalg.norm(D,axis=1); q_=np.zeros(len(VC)); q_[np.unique(F[G=='body'])]=1; m_*=q_; return VC[m_>.10*m_.max()]
hairline=11.16-1.45*np.clip((.95-z)/1.15,0,1)**1.3; hairline=np.minimum(hairline,11.05-.98*np.clip((.90-z)/.34,0,1)**1.05)+.030*vnoise(X0,3.2,91)+.025*vnoise(X0,9.,92)      # down past the temple to the sideburn, never a ruled line
hairline=hairline+cfg.peak(x)*(z>.3); er_=ear_points(); scalp=(headw>.5)&(y>hairline)&~eyeV&(y>9.75)&~(cKDTree(er_).query(X0)[0]<.055)
def fore(s,Q): b,c=rc.head['lowerarm01.'+s],rc.head['wrist.'+s]; u=U(c-b); L=np.linalg.norm(c-b); q=Q-b; t=q@u/L; e=q-np.outer(q@u,u); f=U(np.array([0,1.,0])-u*u[1]); o=np.cross(u,f); return t,np.arctan2(e@o,e@f),L
def shell(keep,off,smooth,fold,matv,tag,base=None):
    """a garment: the body surface pushed out along smoothed normals, trimmed exactly where keep crosses zero"""
    f=FB[(keep>0)[FB].any(1)]; B=lap(Pbase,smooth) if base is None else base; n=lap(normals(B,FB),4); P=B+n*(off+fold)[:,None]; used=np.unique(f); mp=np.full(nb,-1); mp[used]=np.arange(len(used)); add(P[used],mp[f],matv,X0[used],tag,keep[used]); return P
# ---------------- legs
bend={sd:float(np.degrees(np.arccos(np.clip(ps.leg[sd][0]@ps.leg[sd][1],-1,1)))) for sd in 'RL'}
wob=[vnoise(X0,.9,61),vnoise(X0,.9,62)]; kn=[rc.head['lowerleg01.'+q] for q in 'RL']; KN=[(abs(k[0]),k[1]) for k in kn]; cloth.BENT=(bend['R']>35,bend['L']>35); cloth.SIT=SIT
fold=cloth.folds(x,y,z,KN[0],KN[1],wob); back_=np.clip(.15-z,0,.5)*2; fold+=.055*ridge((y-kn[0][1])/.30+.5*vnoise(X0,1.,9))*back_*np.exp(-((y-kn[0][1])/.55)**2); fold=np.maximum(fold*1.35,-.10)
LG=CO['legs']; tuck=CO['footwear']=='boots'; HEM=-1.95 if LG=='shorts' else(-5.30 if tuck else -7.12); loose=LG in('loose','shorts')
seat=np.clip(1-np.hypot(x/.62,(y-1.60)/.66),0,1); seat=lap(np.clip(seat*2.2,0,1),4)[:,None]; up_=np.clip((y-2.5)/.6,0,1)[:,None]
TB=(lap(Pbase,10) if loose else lap(Pskin,1))*(1-seat)+lap(Pbase,16)*seat; TB=TB*(1-up_)+lap(Pbase,6)*up_          # fitted cloth: the leg shows through, only the seat bridges
wn=lap(fold,1)*np.clip((y-HEM+.25)/.5,0,1)*np.clip((BL-.20-y)/.60,0,1)
off_=.036+.034*seat[:,0]+.030*np.exp(-((y+2.9)/.5)**2)
if loose: off_=off_+.13*np.clip((2.0-y)/2.5,0,1); wn=wn*1.3+.05*ridge((y*.55+np.abs(x)*.8)/.62+.8*vnoise(X0,.8,19))*np.clip((1.0-y)/1.5,0,1)*(y>HEM+.2)
if tuck and LG!='shorts': off_=off_+.115*np.exp(-((y+4.70)/.24)**2)-.26*np.clip((-4.86-y)/.3,0,1)
elif not tuck and LG!='shorts': off_=off_+.05*np.exp(-((y-HEM)/.8)**2); wn=wn+.05*ridge((y-HEM)/.30+.5*vnoise(X0,1.1,23))*np.exp(-((y-HEM-.45)/.5)**2)
shell(np.minimum(np.minimum(BL+.10-y,.06-armw),y-HEM),off_,2,wn,TROU,2,base=TB)
# ---------------- top
aw=lap(armw,6); tp=CO['top']; TK=CO['tucked'] or tp in('open_vest','closed_vest'); BH=BL-.12 if TK else (2.75 if SIT else 2.30)      # tucked in under the belt, or hanging over it
gat=np.clip((y-BL-.05)/.45,0,1) if TK else np.ones(nb); blo=.038*np.exp(-((y-BL-.42)/.30)**2)*TK      # drawn in at the belt, with a little slack blousing above it
body=np.minimum.reduce([y-BH,8.6-y,np.where(y>7.55,np.hypot(x,z-.05)-(1.16 if tp!='long_sleeve' else 1.02),1.)]); edge=.62+.52*np.clip((y-3.0)/3.6,0,1)+.20*np.clip((y-6.6)/1.2,0,1)
f2=cloth.top_folds(x,y,z,BL,TK,BH,wob,C['sex']=='female')*(1 if tp!='closed_vest' else .55)+.030*ridge(y/.50+.7*vnoise(X0,.9,41))*np.exp(-((y-BL-.7)/.6)**2)*np.clip(-z/.5,0,1)
if tp!='none' and tp!='open_vest':      # cloth hangs from the high points and bridges the hollows. Worked out on the resting body, then posed with it
    LS=tp!='closed_vest'; fm_=C['sex']=='female'; hang=((.30 if fm_ else .14) if not TK else (.78 if fm_ else .55)) if LS else 1.0
    onto=cloth.drape(V2d,armw,(BH if not TK else BL)-.35,.88 if LS else .78,hang,.95,BL+.05 if TK else None); A_=onto(V2d); fw_=lap(1.*(armw<.25)*(y>4.2)*(y<7.4)*(z>-.1),5)[:,None]; tr_=lap(1.*(armw<.25)*(y>BH-.6)*(y<7.9),4)[:,None]
    if fm_: A_=onto(cloth.unfold(A_,FB,(armw<.25)&(y>4.0)&(y<7.3)&(z>.15)))      # the skin folds back on itself under the chest; cloth does not. Re-lay those points evenly, then set them on the cloth
    for _ in range(2 if fm_ else 4): A_=onto(A_*(1-fw_)+lap(A_,22)*fw_)
    A_=A_*(1-tr_)+lap(A_,6)*tr_; q_=ps.skin(V2d,W2_); TOPB=ps.skin(A_,W2_)+(Pskin-q_)
    fl=lap(np.clip((6.6-y)/.8,0,1)*np.clip((y-BL-.1)/.5,0,1)*(armw<.3),6)[:,None]; TOPB=TOPB*(1-fl)+lap(TOPB,22 if TK else 90)*fl      # stomach muscles do not print through a shirt
if tp in('open_vest','closed_vest'):
    fr=np.ones(nb)
    if tp=='open_vest': fr=np.where(z>-.15,np.abs(x)-edge,1.); fr=np.where((z<=.25)&(z>-.15),np.maximum(fr,(.25-z)*2.5-.2),fr)
    KT=np.minimum.reduce([(.42-aw)*1.2,body,fr,2.6-np.abs(x)]); shell(KT,(.105 if tp=='open_vest' else .125)*(.40+.60*gat)+blo*(tp!='open_vest'),3,lap(f2*gat,2),TOP,3,base=None if tp=='open_vest' else TOPB)
elif tp in('tshirt','long_sleeve'):
    lim=LU*.62 if tp=='tshirt' else LU+LF*.95; slv=lim-Sa; el=np.exp(-((Sa-LU)/.55)**2); f3=lap(f2*gat+(aw>.4)*(.055*ridge((Sa-LU)/.33+.5*vnoise(X0,1.,45))*el+.030*ridge(Sa/.55+vnoise(X0,.9,46))*(tp=='long_sleeve')+.03*ridge(Sa/.30+.7*vnoise(X0,1.,47))*np.clip(1-np.abs(Sa-lim)/.6,0,1)),2)
    KT=np.where(aw>.38,slv,body); shell(KT,.115*(.40+.60*gat)+blo+.05*np.exp(-((Sa-lim)/.35)**2)*(aw>.38)+(0 if TK else .10*np.clip((BL+1.2-y)/2.,0,1)),7,f3,TOP,3,base=TOPB)
SHOWB=CO['belt'] and TK
if SHOWB: shell(np.minimum.reduce([y-(BL-.17),BL+.17-y,.02-armw]),.098,5,np.zeros(nb),BELT,4)
for k_,s_ in enumerate(CO['wraps'] or ''): t,an,L=fore(s_,X0); shell(np.where((armW[s_]>.6)&(x*(1 if s_=='L' else -1)>3.6),np.minimum(t-.60,.90-t),-1.),.050,2,np.zeros(nb),WRAP,12+k_)
BY=10.98; bandy=lambda Q:BY+.13*(Q[:,2]-.6)
if CO['headband']: shell(np.where((headw>.6)&(y>10.4),np.minimum(y-(BY-.115+.13*(z-.6)),(BY+.115+.13*(z-.6))-y),-1.),.055,1,np.zeros(nb),BAND,14)
cov=(y<BL-.04)&(armw<.05)&((y>HEM+.10)|(CO['footwear']!='barefoot')&(y<-6.6)|(tuck&(y<-4.9)))
if tp in('tshirt','long_sleeve','closed_vest'): cov_=((KT>.45)|((KT>.12)&(y<BL+.5)&(y>BL)))&((y<6.9)|(aw>.6))      # skin under cloth is left out, so it can never poke through
else: cov_=np.zeros(nb,bool)
if LG=='shorts' and CO['footwear']!='barefoot': cov=(y<BL-.04)&(armw<.05)&((y>HEM+.10)|(y<(-4.9 if tuck else -7.35)))
cov=cov|cov_; add(Pskin,FB[~cov[FB].all(1)],mat,X0,1)
if SHOWB:
    i=np.argmin(x**2+(y-BL)**2+100*(z<.3)); g=ps.G['spine05']; nrm=lap(normals(lap(Pbase,10),FB),8)[i]; nrm=U(nrm); up=g@np.array([0,1.,0]); up=U(up-nrm*(up@nrm)); rt=np.cross(up,nrm); cc=lap(Pbase,5)[i]+nrm*.135
    def box(c,ax,h,m,tag): v=np.array([[i,j,k] for i in(-1,1) for j in(-1,1) for k in(-1,1)],float)*h; f=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]); P=v[f].reshape(-1,3)@np.array(ax)+c; add(P,np.arange(24).reshape(6,4),m,P*0+99,tag)
    box(cc,[rt,up,nrm],[.25,.20,.04],METL,5); box(cc+nrm*.025,[rt,up,nrm],[.15,.10,.04],BELT,5)
# ---------------- tubes and the staff
def tubeM(pts,rad,m,tag=0,ns=28,flat=1.,up=None,tex=50):
    """a tube along a line of points; rad may change along it. Good for staffs, horns, straps, swords (flat<1)"""
    pts=np.asarray(pts,float); n=len(pts); rad=np.full(n,rad) if np.isscalar(rad) else rad; T=np.gradient(pts,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); u=U(np.cross(T[0],[.3,.2,1.] if up is None else up)); P=[]; Q=[]; l=0
    for i in range(n): u=U(u-T[i]*(u@T[i])); v=np.cross(T[i],u); a=np.linspace(0,2*np.pi,ns+1)[:-1]; P.append(pts[i]+rad[i]*(np.outer(np.cos(a),u)+flat*np.outer(np.sin(a),v))); l+=np.linalg.norm(pts[i]-pts[i-1]) if i else 0; Q.append(np.stack([np.full(ns,tex+tag),np.full(ns,l),np.arange(ns)/ns],1))
    add(np.concatenate(P),grid(n,ns,True),m,np.concatenate(Q),tag)
tb=(GY-.05-sc[1])/sax[1]
if CO['staff']:
    tubeM([sc+sax*t+.02*np.array([math.sin(t*1.3),0,math.cos(t)]) for t in np.linspace(tb,6.3,60)],[RS*(1+.03*math.sin(t*2.1)) for t in np.linspace(tb,6.3,60)],STAF,6)
    for a,b,k in((6.1,6.55,1.35),(5.2,5.35,1.3),(-1.55,-1.42,1.25),(tb,tb+.55,1.22)): tubeM([sc+sax*t for t in(a-.001,a,(a+b)/2,b,b+.001)],[RS*.9,RS*k,RS*k*1.08,RS*k,RS*.9],METL,7)
    if CO['staff']!='plain':
        for d in range(4): a=d*math.pi/2+.5; e=U(np.cross(sax,[0,0,1])); w=np.cross(sax,e); o=e*math.cos(a)+w*math.sin(a); tubeM([sc+sax*(6.5+.95*t)+o*(.10+.42*math.sin(t*2.2)) for t in np.linspace(0,1,10)],[.075*(1-t**2)+.012 for t in np.linspace(0,1,10)],METL,7,12)
        tubeM([sc+sax*(6.5+1.5*t) for t in np.linspace(0,1,10)],[.11*(1-t)+.01 for t in np.linspace(0,1,10)],METL,7,12)
# ---------------- footwear: lofted from the instep crease round the heel to the toe; the shaft follows the shin, the foot follows the foot
fv=(y<-7.3)&(np.abs(x)<4); FS=np.ptp(XA[fv&(x>0),2])/np.ptp(X0[fv&(x>0),2])
def boot(sd):
    sg=1 if sd=='L' else -1; A=r.head['foot.'+sd]; t_=r.tail['foot.'+sd]-A; ry=math.atan2(t_[0],t_[2]); F_=np.array([math.sin(ry),0,math.cos(ry)]); Lx=np.array([math.cos(ry),0,-math.sin(ry)])*sg; O=np.array([A[0],-8.196,A[2]]); K=r.head['lowerleg01.'+sd]
    R_=np.array([[.52,3.42,-.66,3.36,.545,0],[.53,3.30,-.67,3.24,.555,0],[.50,2.6,-.60,2.6,.515,0],[.46,1.95,-.52,1.95,.445,0],[.49,1.5,-.51,1.42,.425,0],[.575,1.24,-.56,.92,.405,.0],[.70,1.08,-.70,.48,.405,.02],[.85,.965,-.76,.10,.41,.03],[1.00,.875,-.40,.0,.41,.04],[1.16,.80,.30,.0,.41,.05],[1.38,.71,.95,.0,.45,.06],[1.68,.64,1.55,.0,.505,.05],[1.98,.60,2.00,.0,.475,.0],[2.25,.50,2.34,.02,.37,-.05],[2.42,.35,2.49,.06,.23,-.08],[2.49,.22,2.52,.13,.09,-.10],[2.505,.182,2.512,.172,.008,-.10]])
    R_=R_*[FS,1,FS,1,FS,FS]; cuff=(.004,.095)
    if tuck: legs=lap(Pskin,1)
    if not tuck: R_=np.vstack([[.50*FS,1.16,-.53*FS,1.02,.44*FS,0],R_[5:]]); cuff=(.004,.06)
    k=np.linspace(0,1,len(R_)); q=np.linspace(0,1,84); R2=PC(k,R_)(q); n=48; th=np.linspace(0,2*np.pi,n+1)[:-1]; se=lambda v,e:np.sign(v)*np.abs(v)**e
    def ring(p,g=0.,cr=0.): tf,tu,bf,bu,w,of=p; a=np.array([tf,tu]);b_=np.array([bf,bu]); c_=(a+b_)/2; h_=(a-b_)/2; l=np.linalg.norm(h_)+1e-9; d=h_/l; ca,sa=se(np.cos(th),.86),se(np.sin(th),.86); fu=c_+np.outer(ca*(l+g+cr*np.cos(th*3+tu*7)),d); return O+np.outer(fu[:,0],F_)+np.outer(fu[:,1],[0,1.,0])+np.outer(of+sa*(w+g+cr*np.sin(th*2+tu*9)),Lx),fu
    def place(Q,up): a=np.clip((up-.95)/.75,0,1)[:,None]; ax_=K-A; off=np.outer(np.clip(up-(A[1]+8.196),0,9)/ax_[1],[ax_[0],0,ax_[2]]); Qs=Q+off; g1,g2='lowerleg01.'+sd,'foot.'+sd; return a*((Qs-K)@ps.G[g1].T+ps.P[g1])+(1-a)*((Q-A)@ps.G[g2].T+ps.P[g2])
    def loft(rs,g,m,tag,crs=None):
        P=[];Q_=[]
        for i,p in enumerate(rs): Q,fu=ring(p,g if np.isscalar(g) else g[i],0 if crs is None else crs[i]); P.append(place(Q,fu[:,1])); Q_.append(np.stack([np.full(n,70+tag),np.full(n,i/len(rs)),th],1))
        add(np.concatenate(P),grid(len(rs),n,True),m,np.concatenate(Q_),tag)
    if tuck: cr=.022*np.exp(-((q-.30)/.09)**2)+.010*np.exp(-((q-.62)/.05)**2); wr=.030*np.sin(q*150)*np.exp(-((q-.305)/.075)**2)+.012*np.sin(q*190+1)*np.exp(-((q-.66)/.05)**2)
    else: cr=.008*np.exp(-((q-.45)/.08)**2); wr=.010*np.sin(q*170)*np.exp(-((q-.45)/.07)**2)
    loft(R2,wr,BOOT,20 if tuck else 24,cr); e=np.linspace(0,1,9); lip=lambda h:h*np.clip(np.sin(np.pi*np.clip(e,.02,.98))*3,0,1)
    loft(PC(k,R_)(np.linspace(*cuff,9)),lip(.075 if tuck else .04),BOOT,22)
    if tuck: loft(PC(k,R_)(np.linspace(.385,.44,9)),lip(.045),BELT,23); loft(PC(k,R_)(np.linspace(.20,.238,9)),lip(.042),BELT,23)
    ff=np.linspace(-.90,2.60,60); hw=np.interp(ff,[-.90,-.80,-.5,.2,.8,1.55,2.05,2.35,2.52,2.60],[.06,.25,.37,.355,.395,.50,.455,.32,.16,.02]); ol=np.interp(ff,[-.9,.5,1.5,2.2,2.6],[0,.03,.05,-.05,-.12]); out=np.concatenate([np.stack([ff,ol+hw],1),np.stack([ff[::-1],(ol-hw)[::-1]],1)])*FS; c0=out.mean(0); P=[]
    for s_,u_ in((.0,-.10),(.97,-.10),(1.,-.08),(1.01,.07),(.98,.10),(.80,.10)): o_=c0+(out-c0)*s_; Q=O+np.outer(o_[:,0],F_)+np.outer(o_[:,1],Lx)+np.array([0,u_,0]); P.append(place(Q,np.zeros(len(Q))))
    add(np.concatenate(P),grid(6,len(out),True),BOOT,np.full((6*len(out),3),88.),21)
if CO['footwear']!='barefoot': [boot(sd) for sd in 'RL']
else: GY=-8.196
FT={sd:(ps.P['foot.'+sd],ps.G['foot.'+sd]) for sd in 'RL'}
# ---------------- ground: level exactly where a foot stands; a boulder rises under any raised foot (legX 'air':True means the foot is in the air)
def H_(x_,z_):
    fbm=lambda f,a,s0:sum(a*.5**o*vnoise(np.stack([x_*f*2**o,z_*0+s0,z_*f*2**o],1),1.,60+o) for o in range(4)); rocky=C['ground']=='rock'
    def chunk(cx,cz,rad,top,seed,nk_=9,steep=(1.0,2.3)):
        g_=np.random.default_rng(seed); h=np.full(len(x_),top)+.0
        for i in range(nk_): a=2*np.pi*(i+g_.uniform(-.3,.3))/nk_; d=rad*g_.uniform(.82,1.18); h=np.minimum(h,top-g_.uniform(*steep)*((x_-cx)*math.cos(a)+(z_-cz)*math.sin(a)-d))
        for i in range(5): a=g_.uniform(0,6.28); d=rad*g_.uniform(.5,.9); h=np.minimum(h,top+.02-g_.uniform(.25,.6)*((x_-cx)*math.cos(a)+(z_-cz)*math.sin(a)-d))
        return h
    h=GY+(fbm(.35,.34,3.)+fbm(1.6,.07,9.)-.03 if rocky else fbm(.25,.05,3.)+fbm(2.2,.018,9.)); pads=[]
    if rocky: h=h-np.clip((-z_-3.6)/2.,0,1)**1.5*9-np.clip((np.abs(x_-.3)-8.2)/2.5,0,1)**1.4*6
    for sd in 'RL':
        A,Gf=FT[sd]; L_=C['pose']['leg'+sd]; cR=A+Gf@np.array([0,0,.75]); top=(A+Gf@np.array([0,GY-r.head['foot.'+sd][1],0]))[1]; sg=-1 if sd=='R' else 1
        if L_.get('air') or L_.get('pitch'): continue
        if top>GY+.35: h=np.maximum(h,chunk(cR[0]+.25*sg,cR[2]-.05,1.85,top,5)+fbm(.9,.10,2.)*np.clip(np.hypot(x_-cR[0],z_-cR[2])-1.35,0,1)); pads.append((cR,1.0,top,.4)); (h:=np.maximum(np.maximum(h,chunk(cR[0]+2.6*sg,cR[2]-1.0,1.7,top-1.1,11)+fbm(.9,.12,5.)),chunk(cR[0]-.9*sg,cR[2]+1.9,1.05,top-1.55,21)+fbm(1.,.08,6.))) if rocky else None
        else: pads.append((cR,1.15,GY,.7))
    if rocky:
        for cx,cz,rd,tp_,sd_ in (q_ for q_ in((6.6,-1.2,1.5,GY+1.0,31),(3.3,3.4,.9,GY+.42,37),(7.6,2.2,1.3,GY+.55,41),(-6.6,3.6,1.6,GY+1.1,47),(.2,5.4,1.1,GY+.30,53),(4.6,6.4,1.5,GY+.5,59),(-3.4,7.0,1.7,GY+.7,61),(2.6,-2.6,1.2,GY+.55,67)) if not(SIT and q_[1]>1.5 and q_[0]>-4)): h=np.maximum(h,chunk(cx,cz,rd,tp_,sd_,8,(.9,2.6))+fbm(1.,.09,cx))
    if SIT and pcfg['seat'].get('kind')=='rock' and rocky:       # a boulder of the right height, flat where he sits
        z0,z1=ps.seat_z; hx=(ps.P['upperleg01.L'][0]+ps.P['upperleg01.R'][0])/2; cz=(z0+z1)/2; tp_=ps.seat_y-.05; fr_=tp_-6.5*(z_-z1-.05-.22*vnoise(np.stack([x_*.8,z_*0,x_*0+7],1),1.,77)); b1=chunk(hx-.5,cz-1.7,3.3,tp_,71,9,(1.1,2.3))+fbm(.8,.16,4.)*np.clip(np.hypot((x_-hx)/2.2,(z_-cz)/1.7)-1,0,1); b2=chunk(hx-4.3,cz-1.6,1.9,tp_-1.6,73,9,(1.3,2.6))+fbm(.9,.12,6.); b3=chunk(hx+3.9,cz-1.9,1.5,tp_-2.6,79,9,(1.3,2.6))+fbm(.9,.12,8.); h=np.maximum(h,np.minimum(np.maximum(b1,np.maximum(b2,b3)),fr_)); w=np.clip((np.maximum(np.abs(x_-hx)/2.5,np.abs(z_-cz)/((z1-z0)/2+.1))-1)/.12,0,1); h=h*w+tp_*(1-w); pads=[(c_,rad*.98,lv,.35) for c_,rad,lv,_ in pads]
    if CO['staff']: pads.append((sc+sax*tb,.45,GY+.03,.7))
    for c_,rad,lv,sf in pads: w=np.clip((np.hypot(x_-c_[0],z_-c_[2])-rad)/sf,0,1); w=w*w*(3-2*w); h=h*w+lv*(1-w)
    return h
if C['ground']!='none':
    gx,gz=np.meshgrid(np.arange(-12.5,13,.045),np.arange(-6.6,11.5,.045),indexing='ij') if C['ground']=='rock' else np.meshgrid(np.sign(q_:=np.linspace(-1,1,420))*(9*np.abs(q_)+41*np.abs(q_)**3),np.concatenate([np.linspace(-62,-14,60)[:-1],np.arange(-14,12.5,.08)]),indexing='ij'); Pg=np.stack([gx.ravel(),H_(gx.ravel(),gz.ravel()),gz.ravel()],1); ni,nj=gx.shape; add(Pg,grid(ni,nj)[:,[0,3,2,1]],ROCK,Pg+np.array([200.,0,0]),30)
# ---------------- something to sit on, in the way of the pelvis and thighs
SEATK=(pcfg['seat'].get('kind','block') if SIT else 'none')
def slab(c,h,bev,m,tag,yaw=0.,rough=0.,seed=1,n=26):
    """a block with worn edges: centre c, half sizes h, edge radius bev"""
    c,h=np.array(c,float),np.array(h,float); g_=np.linspace(-1,1,n); a,b=[q.ravel() for q in np.meshgrid(g_,g_,indexing='ij')]; o1=np.ones(n*n); fs=[(o1,a,b),(-o1,b,a),(b,o1,a),(a,-o1,b),(a,b,o1),(b,a,-o1)]
    for i,f in enumerate(fs):
        P=np.stack(f,1)*h; I_=np.clip(P,-(h-bev),h-bev); d=P-I_; P=I_+bev*d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        if rough: P=P+(P/np.maximum(np.linalg.norm(P/h,axis=1,keepdims=True),1e-6)/h)*(rough*(vnoise(P+c,.9,seed)+.5*vnoise(P+c,2.3,seed+1))-rough*.6*(vnoise(P+c,1.3,seed+2)>.45))[:,None]*np.where(np.abs(P[:,1]-h[1])<.02,0,1)[:,None]
        ca,sa=math.cos(yaw),math.sin(yaw); add(np.stack([ca*P[:,0]+sa*P[:,2],P[:,1],-sa*P[:,0]+ca*P[:,2]],1)+c,grid(n,n),m,P+c+[230.+7*i,0,0],tag)
if SIT and SEATK!='none':
    sy=ps.seat_y-.05; z0,z1=ps.seat_z; hx=(ps.P['upperleg01.L'][0]+ps.P['upperleg01.R'][0])/2; hw=np.ptp(Pskin[torso&(y<2.6)&(y>.4)][:,0])/2; yw=math.radians(C['pose']['root'][0])*.8; wd=max(hw+(.95 if SEATK=='throne' else .55),2.3); cz=(z0+z1)/2; dp=(z1-z0)/2+.10; gy=GY-.3
    if SEATK in('block','throne'): slab((hx,(sy+gy)/2,cz),(wd,(sy-gy)/2,dp),.13,ROCK,31,yw,.035)
    if SEATK=='throne':
        bk=lambda q:np.array([hx-math.sin(yw)*(dp+q),0,cz-math.cos(yw)*(dp+q)]); top_=ps.P['head'][1]+3.0; b_=bk(.38)
        slab((b_[0],(top_+gy)/2,b_[2]),(wd+.25,(top_-gy)/2,.42),.12,ROCK,32,yw,.04,3,40); slab((b_[0],top_+.25,b_[2]),(wd+.55,.30,.55),.10,ROCK,32,yw,.03,5)
        for k in(-1,1): q=np.array([hx+k*math.cos(yw)*(wd+.38),0,cz-k*math.sin(yw)*(wd+.38)]); slab((q[0],(sy+1.75+gy)/2,q[2]),(.46,(sy+1.75-gy)/2,dp),.11,ROCK,33,yw,.03,7+k)
    if SEATK=='stool':
        slab((hx,sy-.17,cz),(min(wd,2.1),.17,min(dp,1.9)),.12,STAF,34,yw)
        for a in(-1,1):
            for b in(-1,1): t0=np.array([hx+a*1.35,sy-.25,cz+b*1.15]); t1=np.array([hx+a*1.85,GY,cz+b*1.6]); tubeM([t0+(t1-t0)*t for t in np.linspace(0,1,12)],np.interp(np.linspace(0,1,12),[0,.5,1],[.17,.20,.14]),STAF,34)
        for b in(-1,1): tubeM([np.array([hx+a*1.62,sy-.25-(sy-.25-GY)*.55,cz+b*1.38]) for a in np.linspace(-1,1,8)],.10,STAF,34)
# ---------------- scarf: one length of cloth wound twice, with a tail on the wind
sn=np.linalg.norm((XA-r.head['neck01'])[(headw>.2)&(np.abs(y-9.0)<.12)&(armw<.01)][:,[0,2]],axis=1).mean()/np.linalg.norm((X0-rc.head['neck01'])[(headw>.2)&(np.abs(y-9.0)<.12)&(armw<.01)][:,[0,2]],axis=1).mean()
def scarf(R0,yo,amp,sec,seed,tag,tilt=.0):
    nu,nv=150,64; a=np.linspace(0,2*np.pi,nu+1)[:-1]; b=np.linspace(0,2*np.pi,nv+1)[:-1]; A,Bv=np.meshgrid(a,b,indexing='ij'); fr=np.cos(A); cx=np.sin(A)*R0[0]; cz=np.cos(A)*R0[1]+.10+.10*np.clip(fr,0,1); cy=8.62+yo-amp*np.clip(fr,0,1)**1.3+.20*np.clip(-fr,0,1)+tilt*np.sin(A)
    out=np.stack([np.sin(A),A*0,np.cos(A)],-1); up=np.array([0,1.,0]); w=vnoise(np.stack([A.ravel()*2,Bv.ravel()*.8,A.ravel()*0],1),.9,seed).reshape(A.shape); rf=1+.17*np.cos(5*Bv+1.6*np.sin(A+seed)+2.0*w)+.10*np.cos(9*Bv-2.2*A+3*w); P=(np.stack([cx,cy,cz],-1)+out*(np.cos(Bv)*sec[0]*rf)[...,None]+up*(np.sin(Bv)*sec[1]*rf)[...,None]).reshape(-1,3)
    k=np.clip((P[:,1]-8.2)/.8,0,1)[:,None]; P=(1-k)*(((P-rc.head['spine01'])*sn)@ps.G['spine01'].T+ps.P['spine01'])+k*(((P-rc.head['neck01'])*sn)@ps.G['neck01'].T+ps.P['neck01'])
    i,j=np.meshgrid(np.arange(nu),np.arange(nv),indexing='ij'); id_=lambda i,j:((i%nu)*nv+j%nv).ravel(); add(P,np.stack([id_(i,j),id_(i+1,j),id_(i+1,j+1),id_(i,j+1)],1),SCAR,np.stack([A.ravel()*0+60,A.ravel(),Bv.ravel()],1),tag)
if CO['scarf']:
    scarf((1.10,.98),-.42,.62,(.30,.36),3,8,.10); scarf((.93,.86),-.02,.42,(.25,.31),7,9,-.12)
    nu,nv=110,26; t=np.linspace(0,1,nu); w=np.linspace(-1,1,nv); root=ps.P['spine01']+ps.G['spine01']@((np.array([.55,8.45,-.95])-rc.head['spine01'])*sn); wx=np.sign(HC['wind'][0]) or 1
    cen=np.stack([root[0]+wx*(6.75*t+.25*np.sin(t*7)),root[1]+.32*np.sin(t*6.4)+1.35*t**1.2,root[2]-.3-1.2*t+.35*np.sin(t*6)],1); wd=(.42+.62*t**.8)*(1-.35*t**4); B_=np.stack([.18*np.sin(t*4+.5),np.cos(.9*np.sin(t*4.6)),np.sin(.9*np.sin(t*4.6))],1); B_/=np.linalg.norm(B_,axis=1,keepdims=True); Tn=np.gradient(cen,axis=0); Tn/=np.linalg.norm(Tn,axis=1,keepdims=True); Nn=np.cross(Tn,B_)
    P=(cen[:,None]+B_[:,None]*(w[None,:,None]*wd[:,None,None])+Nn[:,None]*((.085*np.sin(w[None]*8+6*t[:,None])+.05*np.sin(w[None]*15-9*t[:,None]))[...,None])); TT_,WW=np.meshgrid(t,w,indexing='ij'); F_=grid(nu,nv); F_=F_[(TT_<.97-.07*np.abs(np.sin(WW*4.2+1))).ravel()[F_].all(1)]; add(P.reshape(-1,3),F_,SCAR,np.stack([TT_.ravel()*0+61,TT_.ravel()*5,WW.ravel()],1),10)
# ---------------- hanging cloth (robe, skirt, coat tails, cape): falls from the widest thing above it
def drape(ytop,ybot,m,tag,verts,center,margin=.10,flare=.10,gap=0.,back=0.,nf=17,amp=.13,wind=(0,0,0),seed=5):
    """gap: half-angle left open at the front, degrees. ytop/ybot in posed height. verts: points it must clear"""
    nt,ny=220,90; th=np.linspace(-np.pi,np.pi,nt+1)[:-1]; ys=np.linspace(ytop,ybot,ny); D_=np.stack([np.sin(th),np.cos(th)],1); R_=np.zeros((ny,nt)); prev=None
    for i,yy in enumerate(ys):
        q=verts[np.abs(verts[:,1]-yy)<.28][:,[0,2]]-center
        if len(q)>8: h=(q@D_.T).max(0)+margin; dd=th[:,None]-th[None]; c=np.cos(dd); rr=np.where(c>.15,h[None]/np.maximum(c,.15),1e9).min(1)
        else: rr=prev
        prev=rr if prev is None else np.maximum(rr,prev+flare*(ytop-ybot)/ny); R_[i]=prev
    R_=gf_(R_,(2.5,2.0)); f=((ytop-ys)/(ytop-ybot))[:,None]; nz=vnoise(np.stack([np.sin(th)*2.2,np.cos(th)*2.2,th*0+seed],1),1.,seed); ph=th*nf+3.2*nz; R_=R_+amp*np.clip(f*2.2,0,1)*(np.abs(np.sin(ph/2+.35*np.sin(f*5)))**.8*2-1.1)*np.clip(.35+R_/3,0,1.3)
    P=np.stack([center[0]+R_*np.sin(th),np.repeat(ys[:,None],nt,1)+.06*np.sin(ph)*f**4,center[1]+R_*np.cos(th)],-1)+np.array(wind)*(f**1.7)[...,None]; F_=grid(ny,nt,True); keep=np.abs(np.degrees(th))>gap; F_=F_[np.tile(keep,ny)[F_].all(1)] if gap>0 else F_; add(P.reshape(-1,3),F_,m,np.stack([np.full(ny*nt,90.),np.tile(th*3,ny),np.repeat(ys,nt)],1),tag)
from scipy.ndimage import gaussian_filter as gf0
gf_=lambda a,s:gf0(a,s,mode=('nearest','wrap'))
waist=ps.P['spine05']+ps.G['spine05']@(np.array([0,BL+.06,0])-rc.head['spine05'])
if CO['robe']:
    rb=dict(length=.86,open=0.,flare=.10); rb.update(CO['robe'] if isinstance(CO['robe'],dict) else {}); lv=Pskin[torso&(y<BL+.35)]; yb=waist[1]-(waist[1]-GY)*rb['length']; drape(waist[1]+.02,yb,ROBE,40,lv,Pskin[torso&(np.abs(y-BL)<.2)][:,[0,2]].mean(0),.14,rb['flare'],rb['open'],amp=.14,wind=np.array(HC['wind'])*[.5,0,.3])
if CO['cape']:
    cp_=dict(length=.80); cp_.update(CO['cape'] if isinstance(CO['cape'],dict) else {}); tv=Pskin[torso&(y<8.35)&(y>-1)]; yt=ps.P['neck01'][1]-.50; c_=Pskin[torso&(np.abs(y-7.6)<.3)][:,[0,2]].mean(0)+np.array([0,-.10]); w_=np.array(HC['wind'],float); drape(yt,max(yt-(yt-GY)*cp_['length'],ps.seat_y+.12) if SIT and SEATK!='none' else yt-(yt-GY)*cp_['length'],CAPE,41,tv,c_,cp_.get('margin',.16),.13,86.,amp=.20,nf=13,wind=(w_[0]*2.6,.5*max(w_[1],0),-1.4),seed=9)
if CO['hat']:
    hp=CO['hat'] if isinstance(CO['hat'],dict) else dict(kind=CO['hat']); kd=hp.get('kind','wide'); br_,ch_=hp.get('brim',1.95 if kd=='wide' else 1.75),hp.get('height',1.15 if kd=='wide' else 3.0); hs_=np.ptp(XA[scalp],axis=0)/np.ptp(X0[scalp],axis=0); prof=[(br_,.02),(br_*1.01,.05),(br_*.86,.02),(1.22,.03),(1.10,.10),(1.08,.30)]+([(1.04,.6),(.96,.90),(.70,ch_),(.35,ch_-.08),(.01,ch_-.10)] if kd=='wide' else [(1.08*(1-q)**.9+.02,.30+(ch_-.3)*q) for q in np.linspace(.12,1,9)]); n=72; th=np.linspace(0,2*np.pi,n+1)[:-1]; P=[]
    for R0_,h in prof: b=max(0,(h-.8))/max(ch_,1)*(kd!='wide'); P.append(np.stack([np.sin(th)*R0_*.96+b*.5,np.full(n,10.98+h)+.13*np.cos(th*2)*(R0_>1.3)*(R0_-1.2)-.08*np.cos(th)*R0_,np.cos(th)*R0_*1.12+.10-b*.9],1))
    add(((np.concatenate(P)-rc.head['head'])*hs_)@ps.G['head'].T+ps.P['head'],grid(len(prof),n,True),HAT,np.concatenate(P)+[400,0,0],42)
if os.path.exists('extras.py'): exec(compile(open('extras.py').read(),'extras.py','exec'))       # anything else this character carries: armour, horns, sword, wings
# ---------------- hair: a solid combed mass, clumps inside it, tens of thousands of strands inside those
Gh=ps.G['head']; hs=np.ptp(XA[scalp],axis=0)/np.ptp(X0[scalp],axis=0); hv=np.where((headw>.5)&(y>9.3))[0]; dtree=cKDTree(X0[hv]); LONG=HC['style'] in('long','tied','swept'); bv=np.where(((headw>.5)|((armw<.3)&(y>5.0)))&(y>5.0))[0] if LONG or BC['style']=='long' else hv; tree=cKDTree(X0[bv]); hn=Nrest[bv]; sk=lambda Q:tree.query(Q)[1]; wind=Gh.T@U(HC['wind']); down=Gh.T@np.array([0,-1.,0])
def toA(Q,root):       # from the reference head to this head, pinned at each hair's own root
    d,i=dtree.query(root,k=6); w=1/(d+1e-3)**2; w/=w.sum(1,keepdims=True); ra=root*0
    for k in range(6): ra+=w[:,k:k+1]*(XA[hv][i[:,k]]+(root-X0[hv][i[:,k]])*hs)
    return ((ra[:,None]+(Q-root[:,None])*hs)-r.head['head'])@Gh.T+ps.P['head']
HCL=globals().get('HAIR_CLEAR')      # extras.py may say how far hair must stand off, where it lies over a collar or armour
def push(Q,gap_):
    if HCL is not None: gap_=np.maximum(gap_,HCL(Q))
    i=sk(Q); h=((Q-X0[bv][i])*hn[i]).sum(1); return Q+hn[i]*np.clip(gap_-h,0,.4)[:,None]
def grow(root,nrm,nt=16):
    """grow locks from the scalp by style: combed, lifted, bent by wind and gravity, never through the skull"""
    n_=len(root); st_=HC['style']; top=np.clip((root[:,1]-10.95)/.55,0,1); frt=np.clip((root[:,2]-.55)/.75,0,1); up_=np.array([0,1.,0]); comb=np.stack([.10*root[:,0]+.12,.10*top-.55*(1-top),-np.ones(n_)],1); comb/=np.linalg.norm(comb,axis=1,keepdims=True); above=np.clip((root[:,1]-bandy(root)-.02)/.12,0,1); wk,gk=np.zeros(n_),np.zeros(n_)
    if st_=='windswept': L=np.where(above>0,.55+.62*top+.22*frt,.20+.10*np.clip(root[:,1]-bandy(root)+.6,0,.6))*(.35+.65*above)*np.where(above>0,HC['length'],1.); d=nrm*(.50+.95*frt*above+.30*top)[:,None]+comb*(.75-.35*frt*above)[:,None]+up_*(.62*frt*above)[:,None]; d=np.where(above[:,None]>.05,d,nrm*.22+comb*.9+np.array([0,-.45,0])); wk=above*(.6+.8*top); gk=np.full(n_,.075); above_=above
    elif st_ in('short','crew'): b=.36 if st_=='short' else .12; L=(b+.6*b*top+.4*b*frt)*HC['length']; d=nrm*(.55+.5*frt)[:,None]+comb*.75+np.stack([.45+0*top,0*top,0*top],1)*frt[:,None]; wk=.18*np.ones(n_); gk=np.full(n_,.05); above_=np.zeros(n_)
    elif st_=='afro': L=(.62+.30*top)*HC['length']; d=nrm.copy(); above_=np.zeros(n_)
    elif st_=='swept':      # fine and sleek: off the brow, back over the ears, falling to the collar
        sd_=np.sign(root[:,0]); L=(1.70+.75*top+.30*frt)*HC['length']; d=nrm*(.16+.34*frt)[:,None]+np.stack([.14*root[:,0]+.04*sd_,.62*frt-.10*(1-top)*(1-frt),-(.95+.25*frt)],1); wk=.08*np.ones(n_); gk=.36+.08*(1-top)*(1-frt)-.10*frt; above_=np.zeros(n_)
    elif st_=='curly': L=(.72+.55*top)*HC['length']; d=nrm*.8+comb*.25+np.stack([np.tanh(root[:,0]*2.5)*.30*(1-top)-.22*top,0*top,.25*top*frt],1); wk=.25*np.ones(n_); gk=np.full(n_,.16); above_=np.zeros(n_)
    else:
        sd_=np.where(np.abs(root[:,0]+.12)<.04,1,np.sign(root[:,0]+.12)); L=(2.5+.7*top)*HC['length']; d=nrm*.45+np.stack([sd_*(.75*frt+.35),-.10-.5*(1-top),-.55-.25*(1-frt)],1); wk=.35*np.ones(n_); gk=np.full(n_,.42); above_=np.zeros(n_)
        if st_=='tied':       # combed over the skull to the tie, close to the head
            a0=np.array([0,10.62,-1.10]); T_=np.linspace(0,1,24)[None,:,None]; q=root[:,None]*(1-T_)+a0*T_+nrm[:,None]*(1.05*T_*(1-T_)); q=np.stack([push(q[:,k],np.full(n_,.045+.15*math.sin(math.pi*(k/23)**.7)*np.clip(root[:,2]*.8+.45,.3,1))) for k in range(24)],1); return q,np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1),above_
        if False: L=.95*np.ones(n_); d=nrm*.10+np.array([0,.05,-1.])-np.stack([root[:,0]*.5,0*top,0*top],1); wk=0*wk; gk=0*gk
    nt=max(nt,int(16+8*(np.max(L)>1.5)),NPT); d/=np.linalg.norm(d,axis=1,keepdims=True); q=root.copy(); o=[q.copy()]; dt=(L/(nt-1))[:,None]; g2=np.random.default_rng(17); p1,p2=g2.uniform(0,6.28,n_),g2.uniform(.7,1.3,n_)
    for k in range(1,nt):
        a=k/(nt-1); d=d+wind*((.13+.30*a)*wk)[:,None]+(comb*.10 if st_ in('windswept','short','crew') else 0)+down*(gk*((a+.3) if st_!='swept' else 1.25*a**1.3))[:,None]+(comb*(.16*(1-a)) if st_=='swept' else 0)
        d/=np.linalg.norm(d,axis=1,keepdims=True); q=q+d*dt; q=push(q,np.minimum(.035+.10*a*top,.12)); o.append(q.copy())
    return np.stack(o,1),L,above_
NPT=26 if HC['style'] in('curly','afro') else 16
g=np.random.default_rng(8); S_all,cid_all,fly_all,esc_all,n_all,short_all,kind_all=[],[],[],[],[],[],[]; base=0
def rootset(fm,n,sd): tr_=np.concatenate([fm[:,[0,1,2]],fm[:,[0,2,3]]]); A_,B1_,C1_=[X0[tr_[:,k]] for k in range(3)]; ar=np.linalg.norm(np.cross(B1_-A_,C1_-A_),axis=1); cen_=(A_+B1_+C1_)/3; return tr_,A_,B1_,C1_,ar,cen_
def sample(rt,n,sd): tr_,A_,B1_,C1_,ar,_=rt; g_=np.random.default_rng(sd); k=g_.choice(len(tr_),n,p=ar/ar.sum()); u,v=g_.random(n),g_.random(n); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; return A_[k]+(B1_-A_)[k]*u[:,None]+(C1_-A_)[k]*v[:,None],Nrest[tr_[k,0]]
def strands(st,cid,fly,esc,rn,short,root,kind):
    global base
    t16=np.linspace(0,1,NPT); tn=np.linspace(0,1,st.shape[1]); i=np.clip(np.searchsorted(tn,t16)-1,0,st.shape[1]-2); f=((t16-tn[i])/(tn[i+1]-tn[i]))[None,:,None]; st=st[:,i]*(1-f)+st[:,i+1]*f; S_all.append(toA(st,root).astype(np.float32)); cid_all.append(cid+base); base+=int(cid.max())+1; fly_all.append(fly); esc_all.append(esc); n_all.append((rn@Gh.T).astype(np.float32)); short_all.append(short); kind_all.append(np.full(len(st),kind))
if HC['style']!='bald':
    sv=np.where(scalp)[0]; C_,_,_=grow(X0[sv],Nrest[sv]); m_=C_.shape[1]; hpt=X0.copy(); hpt[sv]=C_[:,m_//2]*.62+C_[:,m_//4]*.38; fade=np.zeros(nb); fade[scalp]=1; fade=lap(fade,5); disp=lap((hpt-X0)*fade[:,None]**1.2,7); fm=(scalp&((X0[:,1]>bandy(X0)-.02)|(HC['style']!='windswept')))[FB].all(1); used=np.unique(FB[fm]); mp=np.full(nb,-1); mp[used]=np.arange(len(used))
    if HC['style'] not in('crew','long','swept'): add(((XA+disp*.86*hs)[used]-r.head['head'])@Gh.T+ps.P['head'],mp[FB[fm]],HAIR,X0[used],11)
    rt=rootset(FB[scalp[FB].all(1)],0,0)
    if CO['headband']: rt[4][np.abs(rt[5][:,1]-bandy(rt[5]))<.10]=0
    if CO['hat']: rt[4][rt[5][:,1]>bandy(rt[5])+.05]*=.02
    NS=HC['strands']; NC=360; rp,rn=sample(rt,NS,1); cp,cn=sample(rt,NC,2)
    if HC['style'] in('swept','tied','short'):       # no hairline is ruled: a scatter of single hairs starts in front of it
        hl_=np.minimum(11.16-1.45*np.clip((.95-rp[:,2])/1.15,0,1)**1.3,11.05-.98*np.clip((.90-rp[:,2])/.34,0,1)**1.05)+cfg.peak(rp[:,0]); k=(rp[:,2]>.35)&(rp[:,1]-hl_<.16)&(g.random(NS)<.62); u_=g.random(NS)**1.7*.15; q=rp+np.stack([rp[:,0]*0,-u_,u_*.25],1); i_=dtree.query(q)[1]; rp=np.where(k[:,None],X0[hv][i_]+(q-X0[hv][i_])*np.array([1.,1.,0]),rp); rn=np.where(k[:,None],Nrest[hv][i_],rn)
    cv,cl,_=grow(cp,cn+g.normal(0,.16,(NC,3))); sv_,sl,sab=grow(rp,rn); nt=cv.shape[1]; t=np.linspace(0,1,nt); sway=g.normal(0,1,(NC,3))*(.085*(1+.8*LONG) if HC['style']!='tied' else .012); cv+=(t[None,:,None]**1.6)*sway[:,None]*(cl[:,None,None]/.9)
    if HC['style']!='tied':       # a guide lock that flies off on its own drags hundreds of hairs with it: bring strays back to their neighbours
        nn=cKDTree(cp).query(cp,k=9)[1][:,1:]; dv=cv-cv[:,:1]; md=np.median(dv[nn],axis=1); far=np.linalg.norm(dv-md,axis=2).max(1); bad=far>.38*np.maximum(cl,.5); cv[bad]=cv[bad][:,:1]+md[bad]
    cid=cKDTree(cp).query(rp+g.normal(0,.03,(NS,3)))[1]; gather=dict(crew=.1,short=.55,afro=.25).get(HC['style'],1.); pull=((.10+.80*t**1.15)*gather)[None,:,None]; ed=np.clip((rp[:,1]-(11.16-1.45*np.clip((.95-rp[:,2])/1.15,0,1)**1.3))/.14,0,1); pull=pull*(.12+.88*(ed if HC['style']!='windswept' else ed*0+1))[:,None,None]; off0=rp-cp[cid]; tgt=cv[cid]+off0[:,None]*(1-.80*t)[None,:,None]; st=sv_*(1-pull)+tgt*pull; ln=g.uniform(.80,1.10,NS)[:,None,None]; ln=ln*(1 if HC['style'] in('windswept','tied') else (np.where(g.random(NS)<.55*(1-ed),g.uniform(.25,.7,NS),1.))[:,None,None]); st=st[:,:1]+(st-st[:,:1])*ln; fly=g.random(NS)<.035; wv=g.normal(0,1,(NS,3)); st+=(t[None,:,None]**1.7)*wv[:,None]*(np.where(fly,.16,.022)*np.minimum(sl,1.2))[:,None,None]; 
    if HC['style'] in('curly','afro'):       # curls: each lock winds round its own path, neighbours in step
        cu=HC['style']=='curly'; rad,trn=(.095,1.9) if cu else (.050,2.6); ph0=g.uniform(0,6.28,NC)[cid]+g.normal(0,.35 if cu else 1.6,NS); sg_=np.where(g.random(NC)<.5,-1,1)[cid]; Td=np.gradient(st,axis=1); Td/=np.maximum(np.linalg.norm(Td,axis=2,keepdims=True),1e-9); e1=np.cross(Td,np.array([.3,.2,.93])); e1/=np.maximum(np.linalg.norm(e1,axis=2,keepdims=True),1e-9); e2=np.cross(Td,e1); an=(ph0[:,None]+sg_[:,None]*2*np.pi*trn*g.uniform(.85,1.15,NC)[cid][:,None]*t[None])[...,None]; st=st+(e1*np.cos(an)+e2*np.sin(an))*(rad*np.clip(t*3.5,0,1))[None,:,None]
    st=push(st.reshape(-1,3),.02).reshape(st.shape); esc_=np.zeros(NS,bool)
    if HC['forelocks'] and HC['style']=='windswept':       # a few locks escape onto the brow
        fr_=np.where((np.abs(cp[:,0]+.18)<.50)&(cp[:,1]>bandy(cp))&(cp[:,1]<bandy(cp)+.42)&(cp[:,2]>.7))[0]; e5=fr_[np.argsort(cp[fr_,0])]; e5=e5[np.unique(np.linspace(0,len(e5)*.72,5).astype(int))]; dl=np.linalg.norm(cp[:,None]-cp[e5][None],axis=2); own=np.where((dl.min(1)<.20)&(cp[:,1]<bandy(cp)+.50),dl.argmin(1),-1); own[e5]=np.arange(len(e5)); esc_=own[cid]>=0
        for ei,c in enumerate(e5):
            k=np.where(own[cid]==ei)[0]; b=cp[c]; e_=b+np.array([[-.20,.12,-.05,.30,.36][ei],[-.56,-.74,-.50,-.66,-.46][ei],.10]); mm=(b+e_)/2+np.array([.10,.30,.30]); T_=t[:,None]; G_=(1-T_)**2*b+2*T_*(1-T_)*mm+T_**2*e_; q=G_[None]+(rp[k]-b)[:,None]*(1-.93*t**1.5)[None,:,None]+wv[k][:,None]*.022*t[None,:,None]; wall=np.interp(t,[0,.13,.6,.75,1],[.02,.09,.115,.08,.045]); q=push(q.reshape(-1,3),np.tile(wall,len(k))).reshape(q.shape); cut=g.uniform(.72,1.0,len(k))[:,None]*t[None]; st[k]=np.stack([[np.interp(cut[a_],t,q[a_,:,b_]) for b_ in range(3)] for a_ in range(len(k))]).transpose(0,2,1)
    strands(st,cid,fly,esc_,rn,(sab<.05) if HC['style']=='windswept' else np.full(NS,HC['style']=='crew'),rp,0)
    if HC['style']=='tied':       # the tail
        NT=6000; g3=np.random.default_rng(31); a0=np.array([0,10.55,-1.12]); tw_=g3.integers(0,14,NT); tph=g3.uniform(0,6.28,14)[tw_]; tln=np.minimum(1,g3.uniform(.68,1.06,NT)); rr=a0+g3.normal(0,.10,(NT,3)); q=rr.copy(); o=[q]; d=np.tile(U([0,.25,-1.]),(NT,1))+g3.normal(0,.10,(NT,3))
        for k in range(23): d=d+down*.17+wind*.12+.16*np.stack([np.sin(k*.42+tph),np.cos(k*.38+tph*2)*.4,np.sin(k*.33+tph*3)],1); d/=np.linalg.norm(d,axis=1,keepdims=True); q=push(q+d*(2.6*HC['length']/23)*tln[:,None],.10); o.append(q)
        strands(np.stack(o,1),np.random.default_rng(3).integers(0,40,NT),g3.random(NT)<.03,np.zeros(NT,bool),np.tile([0,0,-1.],(NT,1)),np.zeros(NT,bool),rr,0)
my=ec[1]-.808
if BC['style'] in('short','full','long'):
    lipm=(np.abs(x)<.30)&(y<my+.074)&(y>my-.100); bz=(headw>.25)&~eyeV&(cKDTree(er_).query(X0)[0]>.05)&(y<ec[1]-.60+.78*np.clip((np.abs(x)-.42)/.42,0,1))&(y>9.02)&(z>.10+.25*np.clip((9.6-y)/.5,0,1))&(np.abs(x)<1.0)&~lipm; rt=rootset(FB[bz[FB].all(1)],0,0); rt[4][:]*=np.where(np.abs(rt[5][:,0])<.40,1.,np.clip((ec[1]-.60+.78*np.clip((np.abs(rt[5][:,0])-.42)/.42,0,1)-rt[5][:,1])/.30,.04,1)**1.3)*np.where((np.abs(rt[5][:,0])<.40)&(rt[5][:,1]>my),1.6,1.); HCL=None; NB=dict(short=21000,full=17000,long=22000)[BC['style']]; Lb=dict(short=.13,full=.62,long=2.1)[BC['style']]; rp,rn=sample(rt,NB,5); cp,cn=sample(rt,150,6)
    def grow_b(p,n): 
        chin=np.exp(-(p[:,0]/.55)**2)*np.clip((my-p[:,1])/.35+.35,.12,1); L=Lb*(.30+.70*chin); mo_=(np.abs(p[:,0])<.36)&(p[:,1]>my); L=np.where(mo_,np.minimum(L,np.clip((p[:,1]-my-.055)*1.15+.035,.04,1)),L)      # a moustache ends at the lip
        d=n*.55+down*.75; d/=np.linalg.norm(d,axis=1,keepdims=True); q=p.copy(); o=[q]
        for k in range(1,16): d=d+down*.16+wind*.02*(Lb>.3)-np.stack([p[:,0]*.10*(Lb>.3),0*L,0*L],1); d/=np.linalg.norm(d,axis=1,keepdims=True); q=push(q+d*(L/15)[:,None],.02+.05*k/15); o.append(q)
        return np.stack(o,1),L
    cv,_=grow_b(cp,cn+g.normal(0,.2,(150,3))); st,sl=grow_b(rp,rn); t=np.linspace(0,1,16); cid=cKDTree(cp).query(rp)[1]; pull=((.05+.70*t)*(Lb>.3)*.9)[None,:,None]*(~((np.abs(rp[:,0])<.42)&(rp[:,1]>my)))[:,None,None]; st=st*(1-pull)+(cv[cid]+(rp-cp[cid])[:,None]*(1-.7*t)[None,:,None])*pull; st+=(t[None,:,None]**1.5)*g.normal(0,1,(NB,1,3))*(.05*np.minimum(sl,.8))[:,None,None]; strands(st,cid,g.random(NB)<.02,np.zeros(NB,bool),rn,np.full(NB,BC['style']=='short'),rp,1)
E3=np.zeros((0,16,3),np.float32); cat=lambda l,e:np.concatenate(l) if l else e
np.savez('strands.npz',st=cat(S_all,E3),cid=cat(cid_all,np.zeros(0,int)),fly=cat(fly_all,np.zeros(0,bool)),esc=cat(esc_all,np.zeros(0,bool)),n=cat(n_all,E3[:,0]),short=cat(short_all,np.zeros(0,bool)),kind=cat(kind_all,np.zeros(0,int)))
hc=((np.array([0,10.75,.35])-rc.head['head'])*hs)@Gh.T+ps.P['head']
P=np.concatenate([p[0] for p in parts]); off=np.cumsum([0]+[len(p[0]) for p in parts]); Fq=np.concatenate([p[1]+o for p,o in zip(parts,off)]); Sv=np.concatenate([p[2] for p in parts]); Ma=np.concatenate([p[3] for p in parts]); Ra=np.concatenate([p[4] for p in parts]); Tg=np.concatenate([p[5] for p in parts]); Kv=np.concatenate([p[6] for p in parts]); Na=np.concatenate([normals(p[0],p[1]) for p in parts])
T3=np.concatenate([Fq[:,[0,1,2]],Fq[:,[0,2,3]]]); m3=Ma[T3]; Tm=m3.max(1); Tt=Tg[T3[:,0]]; dd=m3.min(1)!=m3.max(1); Tm[dd]=m3[dd].min(1); np.savez('scene.npz',P=P,N=Na,S=Sv,R=Ra,T=T3,Tm=Tm,Tt=Tt,K=Kv)
pickle.dump(dict(P=ps.P,G=ps.G,head=rc.head,tail=rc.tail,sc=sc,sax=sax,RS=RS,eyes=[X0[eyeV&(x*k>0)].mean(0) for k in(-1,1)],ear=er_,hc=hc,bent=cloth.BENT,sit=SIT,hz=float(np.mean(hs))),open('meta.pkl','wb')); print(f'  scene: {len(T3)} triangles, {sum(map(len,S_all))} hairs')
if __name__=='__main__':
    from PIL import Image
    k_=1000/cfg.W; HH=int(cfg.H*k_); c=Cam(cfg.EYE,cfg.AT,cfg.FOC*k_,1000,HH); Q=c(P); Z,FI,B0,B1=raster(Q,T3,1000,HH,Kv); n=interp(Na,T3,FI,B0,B1); n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-6); Pw=interp(P,T3,FI,B0,B1); fl=(n*(Pw-c.eye)).sum(2)>0; n[fl]*=-1; s=np.clip(n@U([-.55,.58,.62]),0,1)*.8+.16
    pal=C['palette']; col=np.full((60,3),.5); keys={SKIN:'skin',TOP:'top',TROU:'trousers',BELT:'belt',SCAR:'scarf',STAF:'staff',WRAP:'wraps',BAND:'band',METL:'metal',BOOT:'footwear',ROCK:'rock',CAPE:'cape',ROBE:'robe',HAT:'hat'}
    for m,kk in keys.items(): col[m]=pal[kk]
    col[HAIR]=HC['color']; col[EYEM]=(.6,.6,.6)
    for nn,i in EX.items(): col[i]=C['extras'][nn]['color']
    im=np.clip(col[np.where(FI>=0,Tm[FI],0)]*s[...,None]*2.2,0,1)**(1/2.2)*255; im[FI<0]=236; im=im.astype(np.uint8); st=np.concatenate(S_all) if S_all else E3
    if len(st):       # quick look at the hair itself
        q=c(st[::4].reshape(-1,3).astype(float)).reshape(-1,NPT,3); hcol=np.clip(np.array(HC['color'])*2.2,0,1)**(1/2.2)*255
        for a in np.linspace(0,14.99,60): i=int(a); p=q[:,i]*(1-a+i)+q[:,i+1]*(a-i); u,v=p[:,0].astype(int),p[:,1].astype(int); ok=(u>0)&(v>0)&(u<1000)&(v<HH); ok[ok]=p[ok,2]<Z[v[ok],u[ok]]+.06; im[v[ok],u[ok]]=np.clip(hcol*(.6+.6*a/15),0,255)
    Image.fromarray(im).save('scene.png')
