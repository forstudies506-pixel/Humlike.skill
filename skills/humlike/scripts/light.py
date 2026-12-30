"""Light the figure like a studio painting: soft key, cool counter-light, true occlusion, light bleeding through skin."""
from mh import *; import pickle,sys,time
from PIL import Image
from scipy.ndimage import gaussian_filter as gf,zoom,distance_transform_edt as edt,binary_dilation,binary_erosion
Z_=np.load('scene.npz'); P,N,S,R,T3,Tm,Tt,Kv=[Z_[k] for k in('P','N','S','R','T','Tm','Tt','K')]; me=pickle.load(open('meta.pkl','rb')); HD,TL=me['head'],me['tail']
import cfg; from cfg import C,CO,EX,SKIN,TOP,TROU,BELT,SCAR,HAIR,STAF,WRAP,BAND,TRIM,METL,NAIL,BOOT,ROCK,CLOTHS,LEATHERS,METALS
from cfg import EYE_ as EYE
W,H=cfg.W,cfg.H; U=lambda v:np.asarray(v,float)/np.linalg.norm(v)
cam=Cam(cfg.EYE,cfg.AT,cfg.FOC,W,H); Q=cam(P); Zb,FI,B0,B1=raster(Q,T3,W,H,Kv); hit=FI>=0
I=lambda A:interp(A,T3,FI,B0,B1)
n=I(N); n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-6); Pw=I(P); vd=Pw-cam.eye; vd/=np.linalg.norm(vd,axis=2,keepdims=True); fl=(n*vd).sum(2)>0; n[fl]*=-1
Sx=I(S)[...,0]; Rx=I(R); M=np.where(hit,Tm[FI],0); G_=np.where(hit,Tt[FI],0); Zd=np.where(hit,Zb,60).astype(np.float32); del B0,B1
def noise(s,seed):
    r=np.random.default_rng(seed); a=r.standard_normal((int(H/s)+3,int(W/s)+3)).astype(np.float32); a=gf(a,1.0); a=zoom(a,s,order=1)[:H,:W]; return a/a.std()
n1,n2,n3,ew=noise(46,1),noise(9,2),noise(3,3),noise(30,12); n15r=noise(22,17); rng=np.random.default_rng(11)
isH=M==HAIR; isS=M==SKIN; face=isS&(Rx[...,1]>9.35)&(np.abs(Rx[...,0])<1.15)
hand=np.zeros((H,W),bool); exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'handmarks.py')).read(),'handmarks.py','exec'))
if CO['gloves']: crease*=0; nailm&=False; vein*=0; M[hand&isS]=cfg.GLOVE; isS=M==SKIN
vein=vein*min(1,C['muscle']*1.2)
# bump: skin folds, veins and cloth weave are real relief, so they catch the light instead of being drawn on
bump=-.022*gf(crease,2.0*cfg.S)*isS+.016*gf(vein,3.0*cfg.S)-.02*gf(wl,1.5)+.0006*gf(n3,.8)*isS*(~face)+.0007*n3*face+.0007*gf(n3,.7)*np.isin(M,CLOTHS)
import cloth; cloth.BENT=me['bent']; cloth.SIT=me.get('sit',False)
tm=M==TROU; fo,seamL,stch=cloth.fine(np.where(tm,Rx[...,0],9),np.where(tm,Rx[...,1],99),Rx[...,2],[n1*1.0,n1]); weave=gf(rng.standard_normal((H,W)).astype(np.float32),(.6,1.6)); weave/=weave.std()
bump=bump+fo.astype(np.float32)*tm+tm*.0006*weave+tm*.0011*gf(n2,2)
buck=(M==METL)&(Rx[...,0]>98); bump=bump+.034*np.clip(edt(buck)/9,0,1)*buck+.012*np.clip(edt(M==BELT)/7,0,1)*(M==BELT)+.0009*gf(n2,1.5)*np.isin(M,LEATHERS)
rk=M==ROCK; bt=M==BOOT; bump=bump+rk*(.008*gf(n2,1.5)+.003*gf(n3,1.0)+.016*gf(n15r,2))+bt*(.0014*gf(n2,1.0)+.0006*n3)
# toe cap and side seams on the boots, from the loft coordinate
bq=np.where(bt&(G_==20),Rx[...,1],0); toecap=np.exp(-((bq-.765)/.004)**2); bump=bump-.022*gf((toecap*bt).astype(np.float32),.8); lace=bt&(G_==20)&(bq>.44)&(bq<.69)&(np.abs(np.sin(Rx[...,2]))<.42)&(np.cos(Rx[...,2])>0); bump=bump+.020*gf((lace*(np.sin(bq*170+np.sin(Rx[...,2])*3.0)>.1)).astype(np.float32),1.6)
# plates carry the distance to their own edge in S (1+d with trim, 20+d without): a rolled rim, and trim cut sharp
ed=np.where(Sx>10,Sx-20,Sx-1)*1.; pl=(Sx>.5)&np.isin(M,METALS); bump=bump+pl*(.020*np.exp(-((ed-.034)/.026)**2)-.006*np.exp(-((ed-.078)/.010)**2))
if os.path.exists('relief.py'): exec(compile(open('relief.py').read(),'relief.py','exec'))       # this character's own engraving: add to bump
for n_,d_ in C['extras'].items():
    if d_.get('trim'): M[(M==cfg.EX[n_])&(Sx>=1)&(Sx<1+d_['trim'][1])]=cfg.EX[d_['trim'][0]]
gyb,gxb=np.gradient(bump*cfg.FOC/cfg.DIST); rt,up,fw=cam.M; n2v=n-(gxb[...,None]*rt-gyb[...,None]*up)*.9; n=np.where(hit[...,None],n2v/np.maximum(np.linalg.norm(n2v,axis=2,keepdims=True),1e-6),n).astype(np.float32)
idx=np.where(hit); nn=n[idx]; pp=Pw[idx].astype(np.float32)+nn*.035
def vis(d,res=1100,sc=52,bias=.05):
    d=U(d); C0=np.array([.3,1.4,1.5]); lc=Cam(C0+d*60,C0,1,res,res); q=(P-lc.eye)@lc.M.T; s=np.stack([res/2+q[:,0]*sc,res/2-q[:,1]*sc,q[:,2]],1); LZ,_,_,_=raster(s,T3,res,res,Kv)
    q=(pp-lc.eye)@lc.M.T; xi=np.clip((res/2+q[:,0]*sc).astype(int),0,res-1); yi=np.clip((res/2-q[:,1]*sc).astype(int),0,res-1); return (q[:,2]<LZ[yi,xi]+bias).astype(np.float32)
def cone(ax,deg,k,seed):
    r_=np.random.default_rng(seed); ax=U(ax); a=U(np.cross(ax,[.1,1,.2])); b=np.cross(ax,a); o=[]
    for i in range(k): rr=math.tan(math.radians(deg))*math.sqrt((i+.5)/k); th=i*2.39996+r_.uniform(0,.3); o.append(U(ax+a*rr*math.cos(th)+b*rr*math.sin(th)))
    return o
t0=time.time(); KEY=U([-.62,.60,.50]); RIM=U([.80,.42,-.42]); FILL=U([.55,.10,.80])
key=np.zeros(len(nn),np.float32); rim=key.copy(); amb=np.zeros((len(nn),3),np.float32); ao=key.copy(); wtot=0
for d in cone(KEY,6.5,46,1): key+=np.clip(nn@d.astype(np.float32),0,1)*vis(d,2200,76)/46
for d in cone(RIM,8,12,2): rim+=np.clip(nn@d.astype(np.float32),0,1)*vis(d,1700,58)/12
k=84
for i in range(k):
    y=1-2*(i+.5)/k; r0=math.sqrt(1-y*y); a=i*2.39996; d=np.array([r0*math.cos(a),y,r0*math.sin(a)],np.float32)
    if y<-.75: continue
    # storm sky: cool above, warm glow low at the left horizon, dull earth beneath
    sky=np.array([.40,.50,.62])*(.45+.55*max(y,0)); glow=np.array([1.15,.66,.30])*math.exp(-((y-.08)/.33)**2)*max(0,.35-.75*d[0]+.15*d[2]); earth=np.array([.30,.22,.17])*max(-y,0)*1.2; e=(sky+glow if y>-.15 else earth)
    c=np.clip(nn@d,0,1)*vis(d,1150,39,.08); amb+=c[:,None]*e.astype(np.float32); ao+=c; wtot+=1
amb*=4/k*1.0; ao*=4/k
print('  light',round(time.time()-t0),'s')
def img1(v): o=np.zeros((H,W)+v.shape[1:],np.float32); o[idx]=v; return o
np.savez('gb.npz',n=n.astype(np.float16),key=img1(key).astype(np.float16),rim=img1(rim).astype(np.float16),amb=img1(amb).astype(np.float16),ao=img1(ao).astype(np.float16),M=M.astype(np.int8),G=G_.astype(np.int16),Rx=Rx.astype(np.float32),Sx=Sx.astype(np.float32),Zd=Zd,hand=hand,crease=crease,tint=tint,nailm=nailm,vein=vein,wl=wl,wsh=wsh,vd=vd.astype(np.float16),face=face,seamL=(seamL*tm).astype(np.float16),stch=(stch*tm).astype(np.float16))
k=img1(key); a=img1(ao); r=img1(rim); v=np.clip(k*.8+a*.16+r*.35,0,1)**.55; Image.fromarray((v*255).astype(np.uint8)).resize((1000,int(1000*H/W)),Image.LANCZOS).save('light.png')
