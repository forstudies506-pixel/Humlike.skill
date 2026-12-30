"""Paint it: loaded bristle strokes that follow the form, broad to fine, back to front, then raking light over the paint surface."""
import numpy as np, numba as nb, sys, time
from PIL import Image
from scipy.ndimage import gaussian_filter as gf, zoom, distance_transform_edt as edt, binary_dilation as bd
ref=np.load('ref.npy').astype(np.float32)/255; H,W=ref.shape[:2]
G=np.load('gb.npz'); M=G['M'].astype(np.int16); hand=G['hand']; face=G['face']; HR=np.load('hair2d.npz'); HA=HR['A'].astype(np.float32); core=np.load('bolt.npz')['core']
import cfg; from cfg import SKIN,TROU,HAIR,STAF,WRAP,BAND,BOOT,ROCK,SCAR,CLOTHS,LEATHERS,METALS
from cfg import EYE_ as EYE
fig=(M>0)|(HA>.35); lab=np.where(HA>.45,HAIR,M).astype(np.int16)

# ---- which way the brush travels: along the form, never across it
lum=ref@np.array([.3,.59,.11],np.float32)
def field(s0,s1,src=lum):
    a=gf(src,s0); gy,gx=np.gradient(a); xx,yy,xy=gf(gx*gx,s1),gf(gy*gy,s1),gf(gx*gy,s1); th=.5*np.arctan2(2*xy,xx-yy)+np.pi/2; co=np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+1e-9); return th.astype(np.float32),co.astype(np.float32)
tf,cf=field(2.0,5); tm_,cm=field(5,14); tb,cb=field(12,34)
n=G['n'].astype(np.float32); nx,ny=gf(n[...,0]*(M>0),6),gf(n[...,1]*(M>0),6); tform=np.arctan2(nx,ny)+0.0        # across the light, round the limb
def mix(*l):   # blend undirected angles
    c=sum(w*np.cos(2*t) for t,w in l); s=sum(w*np.sin(2*t) for t,w in l); return .5*np.arctan2(s,c)
hq=HR['q']; hd=np.zeros((H,W),np.float32); hc=np.zeros((H,W),np.float32); hs=np.zeros((H,W),np.float32); q=hq.reshape(-1,2).astype(int); d=np.gradient(hq,axis=1).reshape(-1,2); a=2*np.arctan2(d[:,1],d[:,0]); ok=(q[:,0]>0)&(q[:,1]>0)&(q[:,0]<W)&(q[:,1]<H); np.add.at(hc,(q[ok,1],q[ok,0]),np.cos(a[ok])); np.add.at(hs,(q[ok,1],q[ok,0]),np.sin(a[ok])); th=.5*np.arctan2(gf(hs,5),gf(hc,5))
yy_,xx_=np.mgrid[0:H,0:W].astype(np.float32); flow=(-.16+.34*np.sin(xx_/W*3.4+yy_/H*2.2)+.22*np.sin(yy_/H*7+xx_/W*1.3)).astype(np.float32)
TH=np.where(fig,mix((tf,.5*cf),(tm_,.7*cm),(-tform,.30)),mix((tb,.55*cb),(tm_,.10*cm),(flow,.42))); TH=np.where(M==ROCK,mix((tb,.9*cb),(tm_,.35*cm),(-tform,.35)),TH); TH=np.where(lab==HAIR,th,TH); TH=np.where((gf(core,7)>.012)&~fig,tf,TH); TH=np.where(M==STAF,mix((np.full((H,W),np.pi/2+.03,np.float32),1.),(tf,.2)),TH).astype(np.float32)

# ---- how much attention each place deserves
det=np.zeros((H,W),np.float32); det[M>0]=.58; det[(M==SKIN)]=.72; det[np.isin(M,METALS+LEATHERS+[WRAP,SCAR])]=.68; det[np.isin(M,[cfg.EX[k_] for k_,v_ in cfg.C['extras'].items() if v_.get('polish')])]=.88; det[M==BOOT]=.66; det[M==ROCK]=.38; det[hand]=1.; det[face]=1.; det[np.isin(M,[EYE,BAND])]=1.; det[HA>.3]=.95; det=np.maximum(det,.85*(gf(core,3)>.05)); det=gf(det,5); det=np.where(M==TROU,np.minimum(np.maximum(det,.64),.66),det)

@nb.njit(cache=True)
def stroke_layer(cv,hg,tg,TH,lab,ids,xs,ys,ln,wd,cols,op,load,br,seed,rgn):
    H,W=lab.shape; n=len(xs); nbr=br.shape[1]
    for s in range(n):
        x,y=xs[s],ys[s]; l0=lab[int(y),int(x)]; w=wd[s]; hw=w/2; px,py=0.,0.; step=.62; sid=seed+s; b=br[s%br.shape[0]]; L=ln[s]
        # start half a stroke back so the mark is centred on its seed
        for dr in range(2):
            cx,cy=x,y; a=TH[int(y),int(x)]; px,py=np.cos(a),np.sin(a)
            if dr==1: px,py=-px,-py
            u=0.
            while u<L/2:
                ix,iy=int(cx),int(cy)
                if ix<1 or iy<1 or ix>=W-1 or iy>=H-1: break
                if u>0 and rgn and lab[iy,ix]!=l0: break
                a=TH[iy,ix]; dx,dy=np.cos(a),np.sin(a)
                if dx*px+dy*py<0: dx,dy=-dx,-dy
                px,py=.72*px+.28*dx,.72*py+.28*dy; nn=np.hypot(px,py)+1e-9; px/=nn; py/=nn
                e=u/(L/2); taper=1-.55*e**2.5 if dr==0 else 1-.30*e**3
                h2=hw*taper; k=int(h2/.55)+1; dry=load[s]*(1-.55*e)
                for j in range(-k,k+1):
                    v=j/k; X=cx-py*v*h2; Y=cy+px*v*h2; jx,jy=int(X),int(Y)
                    if jx<0 or jy<0 or jx>=W or jy>=H or ids[jy,jx]==sid: continue
                    if l0>0 and w>7. and lab[jy,jx]==0: continue
                    bi=b[int((v*.5+.5)*(nbr-1))]; edge=min(1.,(1-abs(v))*h2/1.1+.15); al=op[s]*edge*min(1.,max(0.,dry*1.7+bi*.55-(.35 if e>.6 else .1)))
                    ids[jy,jx]=sid
                    if al<=.01: continue
                    f=1+.055*bi
                    for c in range(3): cv[jy,jx,c]=cv[jy,jx,c]*(1-al)+min(1.,cols[s,c]*f)*al
                    r=(.45+.55*bi)+.55*max(0.,abs(v)-.72)/.28; hg[jy,jx]=hg[jy,jx]*(1-al*.85)+al*tg[s]*r
                cx+=px*step; cy+=py*step; u+=step

rng=np.random.default_rng(21)
def bristles(k,m,rough):
    b=rng.standard_normal((k,m)).astype(np.float32); b=gf(b,(0,rough)); return b/b.std()
def lay(cv,hg,mask,w,dens,thr,op,len_,jit,seed,rgn=True,thick=1.,hue=.0):
    """one pass with one brush: only where the canvas is still wrong by more than thr"""
    r=np.stack([gf(ref[...,c],w*.20) for c in range(3)],-1); err=np.abs(gf(cv.mean(-1)-r.mean(-1),w*.15))+.5*np.abs(cv-r).mean(-1); step=w*dens; gy,gx=np.mgrid[step/2:H-1:step,step/2:W-1:step]; ys=np.clip(gy.ravel()+rng.uniform(-.5,.5,gy.size)*step,1,H-2); xs=np.clip(gx.ravel()+rng.uniform(-.5,.5,gx.size)*step,1,W-2); iy,ix=ys.astype(int),xs.astype(int); k=mask[iy,ix]&(err[iy,ix]>thr); xs,ys,iy,ix=xs[k],ys[k],iy[k],ix[k]; o=rng.permutation(len(xs)); xs,ys,iy,ix=xs[o],ys[o],iy[o],ix[o]; m=len(xs)
    if not m: return
    c=r[iy,ix]; L_=c.mean(1,keepdims=True); c=c*(1+rng.normal(0,jit,(m,1)))+rng.normal(0,jit*.35,(m,3))*(.3+L_);
    if hue: c=c+rng.normal(0,hue,(m,1))*np.array([1,.15,-1.])*(L_+.05)
    ids=np.full((H,W),-1,np.int64); tg=(thick*w**.5*(.22+1.05*np.clip(L_[:,0],0,1)**1.3)).astype(np.float32)
    stroke_layer(cv,hg,tg,TH,lab,ids,xs.astype(np.float64),ys.astype(np.float64),(w*len_*rng.uniform(.65,1.35,m)).astype(np.float64),(w*rng.uniform(.75,1.2,m)).astype(np.float64),np.clip(c,0,1).astype(np.float32),np.full(m,op,np.float32)*rng.uniform(.85,1.,m).astype(np.float32),rng.uniform(.55,1.,m).astype(np.float32),bristles(256,max(9,int(w*1.1)),.9 if w<14 else 1.4),seed*10**7,rgn)
    print(f'  brush {w:>5} px  {m:>7} strokes',flush=True); return m
t0=time.time(); tot=0
cv=np.empty_like(ref); cv[:]=np.array([.235,.170,.115],np.float32)*(1+.10*gf(rng.standard_normal((H,W)).astype(np.float32),7)[...,None]*14); hg=np.zeros((H,W),np.float32); A=np.ones((H,W),bool); near=bd(fig,iterations=26); bg=~fig
print('ground and sky')
for w,de,th_,op,l_,ji,mk in((120,.42,0,.92,3.6,.05,A),(74,.42,.010,.90,4.0,.055,A),(42,.44,.014,.88,4.4,.055,~fig|near),(24,.46,.030,.80,5.4,.035,bg),(13,.50,.050,.80,5.6,.03,bg),(7,.55,.075,.85,6.,.02,bg),(3.6,.6,.055,.92,7,.02,bg&(gf(core,3)>.02))): tot+=lay(cv,hg,mk,w,de,th_,op,l_,ji,int(w*10),rgn=w<60,thick=1.0,hue=.018) or 0
print('figure')
for w,de,th_,op,l_,ji,dm in((44,.40,0,.92,3.0,.04,0),(26,.42,.008,.90,3.4,.04,0),(15,.44,.011,.88,3.8,.035,0),(9,.46,.013,.86,4.4,.030,.30),(5.4,.50,.015,.86,5.,.024,.45),(3.4,.55,.017,.88,5.5,.018,.62),(2.1,.62,.016,.90,6.,.010,.80)): tot+=lay(cv,hg,fig&(det>=dm),w,de,th_,op,l_,ji,int(w*10)+5000,rgn=True,thick=.8,hue=.020) or 0
print('strokes',tot,round(time.time()-t0),'s')
# ---- where the eye rests, the smallest brush: ease back toward the drawing in face, hands, hair
k=np.clip((det-.66)/.34,0,1)*.52+.10*(M>0); k=np.where(HA>.3,.50,k); k=np.maximum(k,np.clip(gf(core,1.2)*1.6,0,.9)); k=gf(k,2)[...,None]; cv=cv*(1-k)+ref*k
# ---- the surface: ridges of paint catch a raking light; linen shows where paint is thin
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); cl=np.sin(xx*2*np.pi/5.2+.5*np.sin(yy*.21))*.5+np.sin(yy*2*np.pi/5.2+.5*np.sin(xx*.19))*.5; cl*=(1+.25*gf(rng.standard_normal((H,W)).astype(np.float32),2)*3); hs_=gf(hg,.7); calm=1-.62*gf(np.clip((det-.7)/.3,0,1),4)
ht=hs_*.50*calm+cl*.075*(1-np.clip(hs_/3.,0,.8)); gy_,gx_=np.gradient(ht); rel=np.clip(-(gx_*.72+gy_*.70)*-1.0,-1,1); sh=np.tanh(rel*.60)*.115; lu=cv.mean(-1); out=cv*(1+sh[...,None])+np.clip(sh,0,1)[...,None]*.18*(.25+lu[...,None])
out=np.clip(out,0,1); out=out**1.02; out=out*np.array([1.012,1.0,.972],np.float32)+np.array([.006,.005,.004],np.float32)
im=Image.fromarray((np.clip(out,0,1)*255+rng.uniform(0,1,out.shape)).clip(0,255).astype(np.uint8)); im.save('painting.png'); im.resize((1000,int(1000*H/W)),Image.LANCZOS).save('painting_s.png')
import pickle; from mh import Cam
me=pickle.load(open('meta.pkl','rb')); cam=Cam(cfg.EYE,cfg.AT,cfg.FOC,W,H); o=Image.new('RGB',(1800,2700)); P=lambda v:cam(np.asarray(v)[None])[0][:2]
def cr(p,r,at): r=int(min(r*cfg.S,W//2-1,H//2-1)); x,y=p; b=[int(np.clip(x-r,0,W-2*r)),int(np.clip(y-r,0,H-2*r))]; o.paste(im.crop((b[0],b[1],b[0]+2*r,b[1]+2*r)).resize((900,900),Image.LANCZOS),at)
p_=me['P']; cr(P(p_['head'])+[20,-90*cfg.S],330,(0,0)); cr(P(p_['finger3-1.R']),300,(900,0)); cr(P(p_['finger3-1.L']),300,(0,900)); cr(P(p_['lowerarm01.R']),450,(900,900)); cr((P(p_['lowerleg01.R'])+P(p_['lowerleg01.L']))/2,640,(0,1800)); cr((P(p_['foot.R'])+P(p_['foot.L']))/2,560,(900,1800)); o.save('painting_c.png')
