"""Redraw a finished scene the way a particular kind of artist would. Works from the same light and shape data as the oil painting, so any character can be drawn in any style.
  python3 style.py oil|ink|comic|strip|flat|nouveau|cover|film|marble|every  [--title "NAME"] [--tag "LINE"] [--out file.png] [--height 4200] [--portrait FOLDER] [--set name=value]"""
import numpy as np, cv2, numba as nb, os, sys, pickle, json
from PIL import Image, ImageDraw, ImageFont
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.getcwd())
import cfg; from cfg import SKIN,TOP,TROU,BELT,SCAR,ROBE,HAT,HAIR,STAF,BOOT,ROCK,CAPE,GLOVE,CLOTHS,LEATHERS,METALS,EYE_,NAIL
from mh import Cam
U=lambda v:np.asarray(v,float)/np.linalg.norm(v); F32=np.float32
gb=lambda a,s:cv2.GaussianBlur(a.astype(F32) if a.dtype!=F32 else a,(0,0),max(s,.3))
ramp=lambda v,a,b:np.clip((v-a)/(b-a),0,1); ss=lambda v,a,b:(lambda q:q*q*(3-2*q))(ramp(v,a,b))
def LAB(im): return cv2.cvtColor(im.astype(F32),cv2.COLOR_RGB2LAB)
def RGB(lab): return np.clip(cv2.cvtColor(lab.astype(F32),cv2.COLOR_LAB2RGB),0,1)
FONTS=os.environ.get('HUMLIKE_FONTS',os.path.join(HERE,'..','fonts'))
def font(name,size):
    for d in(FONTS,'/usr/share/fonts/truetype/dejavu'):
        for f in(name+'.ttf',name): 
            if os.path.exists(os.path.join(d,f)): return ImageFont.truetype(os.path.join(d,f),int(size))
    return ImageFont.truetype('DejaVuSans-Bold.ttf',int(size))
@nb.njit(parallel=True,fastmath=True,cache=True)
def _lic(N,vx,vy,n):
    H,W=N.shape; o=np.zeros((H,W),np.float32)
    for y in nb.prange(H):
        for x in range(W):
            s=N[y,x]; c=1.
            for sg in(1.,-1.):
                px=x+.5; py=y+.5; dx=vx[y,x]*sg; dy=vy[y,x]*sg
                for i in range(n):
                    px+=dx; py+=dy; ix=int(px); iy=int(py)
                    if ix<0 or iy<0 or ix>=W or iy>=H: break
                    qx=vx[iy,ix]; qy=vy[iy,ix]
                    if qx*dx+qy*dy<0: qx=-qx; qy=-qy
                    if qx*dx+qy*dy<.5: break          # a pen lifts at a sharp turn
                    dx=qx; dy=qy; w=1.-i/n; s+=N[iy,ix]*w; c+=w
            o[y,x]=s/np.sqrt(c)
    return o
class Pic:
    def __init__(s,height=None,page=None,place=(1.,.5,.5)):
        """page: width/height of the sheet (default: as rendered). place: how large the scene sits on it, and where its middle goes"""
        G=np.load('gb.npz'); H0,W0=G['M'].shape; H=int(height or H0); W=int(round(H*(page or W0/H0))); s.H,s.W=H,W; k=place[0]*H/H0; s.k=k; ox,oy=place[1]*W-k*W0/2,place[2]*H-k*H0/2; json.dump(dict(k=float(k),ox=float(ox),oy=float(oy),H=H,W=W),open('page.json','w')); A=np.array([[k,0,ox+.5*k-.5],[0,k,oy+.5*k-.5]],F32); same=page is None and place==(1.,.5,.5)
        def r(a,m=cv2.INTER_AREA,out=0):
            if same: return a if H==H0 else cv2.resize(a,(W,H),interpolation=m)
            if s.more is not None: b=wr(a,m,cv2.BORDER_REFLECT_101,out); c=wr(a,m,None,out); return np.where(s.more[...,None] if c.ndim==3 else s.more,b,c)
            return wr(a,m,None,out)
        def wr(a,m,bd,out):
            if m==cv2.INTER_NEAREST: return cv2.warpAffine(a,A,(W,H),flags=m,borderMode=bd if bd is not None else cv2.BORDER_CONSTANT,borderValue=(float(out or 0),)*4)
            z=cv2.resize(a,(max(1,int(round(W0*k))),max(1,int(round(H0*k)))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC); return cv2.warpAffine(z,np.array([[1,0,ox],[0,1,oy]],F32),(W,H),flags=cv2.INTER_LINEAR,borderMode=bd if bd is not None else cv2.BORDER_CONSTANT if out is not None else cv2.BORDER_REPLICATE)
        s.more=None
        if not same: M_=G['M'].astype(np.int16); s.more=(wr(np.ones((H0,W0),np.int16),cv2.INTER_NEAREST,None,0)==0)&(wr(M_,cv2.INTER_NEAREST,cv2.BORDER_REFLECT_101,0)==ROCK)      # rock carries on past the edge of the render
        s.M=r(G['M'].astype(np.int16),cv2.INTER_NEAREST); s.G=r(G['G'].astype(np.int16),cv2.INTER_NEAREST); s.n=r(G['n'].astype(F32)); s.n/=np.maximum(np.linalg.norm(s.n,axis=2,keepdims=True),1e-6); s.key=r(G['key'].astype(F32)); s.ao=r(G['ao'].astype(F32)); s.rim=r(G['rim'].astype(F32)); s.Z=r(G['Zd'],cv2.INTER_NEAREST,60); s.Rx=r(G['Rx'],cv2.INTER_NEAREST); s.face=r(G['face'].astype(np.uint8),cv2.INTER_NEAREST)>0
        s.HA=r(np.load('hair2d.npz')['A'].astype(F32)); s.ref=np.clip(r(np.load('ref.npy').astype(F32)/255,out=None),0,1); s.lab=LAB(s.ref); s.L=s.lab[...,0]/100; s.hair=s.HA>.42
        s.fig=((s.M>0)&(s.M!=ROCK))|s.hair; s.rock=(s.M==ROCK)&~s.hair; s.id=np.where(s.hair,9999,s.G.astype(np.int32)*64+s.M); s.u=H/1000.      # u: one thousandth of the picture height
        s.metal=np.isin(s.M,METALS)&~s.hair; s.me=pickle.load(open('meta.pkl','rb')); s.cam=Cam(cfg.EYE,cfg.AT,cfg.FOC*W0/cfg.W*k,W,H); s.cam.cx,s.cam.cy=ox+k*W0/2,oy+k*H0/2; s.g=np.random.default_rng(5); s._flow=None
        # where the drawing of a face lives: eyes and brows, nostrils, mouth. Lines belong there; the cheeks and brow stay clean. Lines on a head are as thin as the head is small
        ec=np.mean([np.abs(e_) for e_ in s.me['eyes']],0); X_,Y_=np.abs(s.Rx[...,0]),s.Rx[...,1]; my=ec[1]-.808; f_=s.face|(s.M==EYE_); z_=(X_<.78)&(X_>.03)&(Y_>ec[1]-.115)&(Y_<ec[1]+.36)|(X_<.29)&(Y_>ec[1]-.68)&(Y_<ec[1]-.42)|(X_<.37)&(Y_>my-.13)&(Y_<my+.12); s.feat=np.maximum(gb((z_&f_).astype(F32),.8*s.u),np.clip((cfg.C['age']-.45)*1.5,0,.8)*s.face)
        hc=np.asarray(s.me['P']['head'],float)+s.me['G']['head']@np.array([0,.75,.3]); q_=s.cam(hc[None])[0]; s.ppu=s.cam.f/max(q_[2],1.); s.fw=1.75*s.ppu; yy,xx=np.mgrid[0:H,0:W].astype(F32); s.hz=np.clip(1.6-np.hypot(xx-q_[0],yy-q_[1])/(1.25*s.ppu),0,1)
        lu=np.clip(1-X_/.30,0,1); s.lips=gb((s.face&(X_<.30)&(Y_<my+.074*lu**.6)&(Y_>my-.092*lu**.55)).astype(F32),.4*s.u)
        # a mirror finish catches small dark blobs in the middle of a plate; in line and flat colour they read as holes, so they are polished away
        ed=np.zeros((H,W),np.uint8); ed[1:]|=s.id[1:]!=s.id[:-1]; ed[:,1:]|=s.id[:,1:]!=s.id[:,:-1]; far=cv2.distanceTransform(1-ed,cv2.DIST_L2,5)>5*s.u; kk=int(30*s.u)|1; a=gb(s.L,1.5*s.u); q=max(1,int(4*s.u)); sm=cv2.resize(a,(W//q+1,H//q+1),interpolation=cv2.INTER_AREA); cl=cv2.resize(cv2.morphologyEx(sm,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,kk//q),)*2)),(W,H),interpolation=cv2.INTER_LINEAR); t=gb((s.metal&far&(cl-a>.05)).astype(F32),2.5*s.u); s.L=s.L*(1-t)+np.maximum(s.L,cl)*t; s.lab[...,0]=s.L*100
    def noise(s,sc,seed=1):
        h,w=int(s.H/sc)+3,int(s.W/sc)+3; a=gb(np.random.default_rng(seed).standard_normal((h,w)).astype(F32),1.); a=cv2.resize(a,(int(w*sc),int(h*sc)),interpolation=cv2.INTER_CUBIC)[:s.H,:s.W]; return a/a.std()
    def flow(s):
        """which way a pen travels: round the limbs, down the cloth, along the hair"""
        if s._flow is not None: return s._flow
        P=s.me['P']; q=lambda n:np.asarray(P[n]); B=[(q('root'),q('neck01')),(q('neck01'),q('head'))]
        for sd in 'LR':
            for a,b in(('upperarm01','lowerarm01'),('lowerarm01','wrist'),('upperleg01','lowerleg01'),('lowerleg01','foot')): B.append((q(a+'.'+sd),q(b+'.'+sd)))
            if 'finger3-1.'+sd in P: B.append((q('wrist.'+sd),q('finger3-1.'+sd)))
            if 'toe1-1.'+sd in P: B.append((q('foot.'+sd),q('toe1-1.'+sd)))
        d=8; yy,xx=np.mgrid[0:s.H:d,0:s.W:d].astype(F32); best=np.full(yy.shape,1e9,F32); ax=np.zeros(yy.shape+(3,),F32)
        for a,b in B:
            pa,pb=s.cam(np.stack([a,b]))[:,:2]; v=pb-pa; t=np.clip(((xx-pa[0])*v[0]+(yy-pa[1])*v[1])/max(v@v,1e-6),0,1); D=np.hypot(xx-pa[0]-t*v[0],yy-pa[1]-t*v[1]); D*=(1. if a is not B[0][0] else .62); m=D<best; best[m]=D[m]; ax[m]=U(b-a)*(1 if (b-a)[1]>0 else -1)
        ax=cv2.resize(gb(ax,1.5),(s.W,s.H)); nn=gb(s.n,1.2*s.u); v=np.cross(ax,nn); vx,vy=v[...,0],-v[...,1]; sm=np.hypot(vx,vy)<.18; vx=np.where(sm,1.,vx); vy=np.where(sm,.25,vy)
        def tensor(a,s0,s1):
            a=gb(a,s0); gx,gy=cv2.Sobel(a,5,1,0),cv2.Sobel(a,5,0,1); A,b,c=gb(gx*gx,s1),gb(gx*gy,s1),gb(gy*gy,s1); t=.5*np.arctan2(2*b,A-c)+np.pi/2; return np.cos(t),np.sin(t)
        hx,hy=tensor(s.L,.5*s.u,2.*s.u); vx=np.where(s.hair,hx,vx); vy=np.where(s.hair,hy,vy)
        cl=np.isin(s.M,CLOTHS+[HAIR])&~s.hair; cx,cy=tensor(s.L,2.*s.u,9*s.u); cx,cy=gb(.9*cx*cy,5*s.u),.45*np.abs(cy)+.55; vx=np.where(cl,cx,vx); vy=np.where(cl,cy,vy)
        bg=~s.fig; bx,by=tensor(s.L,3.*s.u,12*s.u); by=np.where(s.rock,by,gb(bx*by,5*s.u)); bx=np.where(s.rock,bx,np.abs(bx)*.5+.5);      # never by the sign of a slope: strokes that flip sides leave a herringbone vx=np.where(bg,bx,vx); vy=np.where(bg,by,vy)
        n=np.maximum(np.hypot(vx,vy),1e-5); s._flow=((vx/n).astype(F32),(vy/n).astype(F32)); return s._flow
    def pen(s,width=1.8,length=16,seed=3,turn=0.,band=False):
        """a sheet of pen strokes lying along the form, as numbers 0-1: ink everything below the darkness you want"""
        vx,vy=s.flow()
        if turn: c,q=np.cos(turn),np.sin(turn); vx,vy=vx*c-vy*q,vx*q+vy*c
        N=np.random.default_rng(seed).standard_normal((s.H,s.W)).astype(F32); N=gb(N,.30*width*s.u)-(gb(N,.62*width*s.u) if band else 0)      # band: evenly spaced strokes, as a steady hand makes them
        o=_lic(N/N.std(),vx.astype(F32),vy.astype(F32),int(length*s.u)); o=gb(o,.12*width*s.u); r=np.sort(o[::7,::7].ravel()); return np.interp(o,r,np.linspace(0,1,len(r))).astype(F32)
    def lines(s,mid=1.8,thick=5.,detail=1.,shade=.9,inner=1.,face=1.):
        """outlines: heaviest round the whole figure and on the side away from the light, light inside"""
        detail,face=max(detail,.02),max(face,.02)      # nought means "leave these lines out"
        u=s.u; H,W=s.H,s.W; ne=lambda a:((a!=np.roll(a,1,0))|(a!=np.roll(a,1,1))); lid=np.where(s.fig,s.id,np.where(s.rock,-5,0)); e_s=ne(s.fig); e_r=ne(s.rock)&~s.fig; e_i=ne(lid)&s.fig&~e_s
        def d2(a,k): return np.maximum(np.abs(np.roll(a,k,0)-2*a+np.roll(a,-k,0)),np.abs(np.roll(a,k,1)-2*a+np.roll(a,-k,1)))
        z=np.where(s.fig,s.Z,60); e_z=(d2(z,1)>.16)&s.fig&~s.hair; nn=gb(s.n,.35*u); k=max(1,int(.8*u)); cr=1-np.minimum((nn*np.roll(nn,k,0)).sum(2),(nn*np.roll(nn,k,1)).sum(2)); e_c=(cr>.16/detail)&s.fig&~s.hair&~s.face
        dark=1-gb(np.clip(s.key,0,1),4*u); wob=1+.22*s.noise(14*u,8); w=(.62+shade*dark)*wob; w=w*(1-(1-np.clip(.030*s.fw/(thick*u),.18,1.))*s.hz)
        sf=cv2.dilate(s.hair.astype(np.uint8),np.ones((3,3),np.uint8))>0      # hair has a soft edge: a light line there
        small=s.face&(s.fw<330); e_z&=~small; e_c&=~small; hz=cv2.dilate(s.hair.astype(np.uint8),np.ones((5,5),np.uint8))>0; e_i&=~hz; e_z&=~hz; e_c&=~hz
        def draw(e,wd):
            D=cv2.distanceTransform((~e).astype(np.uint8),cv2.DIST_L2,5); return np.clip(wd*u*w/2-D+.5,0,1)
        for b in(e_s,e_i,e_z,e_c,e_r): b[:2]=b[-2:]=False; b[:,:2]=b[:,-2:]=False
        o=np.maximum.reduce([draw(e_s&~sf,thick),draw(e_s&sf,thick*.26),draw(e_z,thick*.5*inner),draw(e_i,mid*1.05*inner),draw(e_c,mid*.62*inner),draw(e_r,mid*1.3)])
        fs=.55*u if s.face.sum()<.05*s.face.size else .9*u; D=gb(s.L,fs)-gb(s.L,fs*2.4); xd=ramp(-D,.018/face,.045/face)*(s.face|(s.M==EYE_)|(s.M==SKIN)); xd=xd*np.where(s.face|(s.M==EYE_),s.feat,1.); return np.maximum.reduce([o,xd,s.chest(mid*1.5)]).astype(F32)
    def chest(s,w):
        """the lines every inker gives a bare male chest: the lower edge of the muscle, heaviest at its outside corner and climbing to the armpit, and the start of the breastbone groove"""
        k=(s.M==SKIN)&(np.abs(s.Rx[...,0])<2.4)&(s.Rx[...,1]>3.6)&(s.Rx[...,1]<7.4)&(s.Rx[...,2]>.1); o=np.zeros((s.H,s.W),F32)
        if cfg.C['sex']=='female' or k.sum()<200: return o
        X,Y=np.abs(s.Rx[...,0]),s.Rx[...,1]; m=float(np.clip(cfg.C['muscle'],0,1)); xs=[0,.25,1.1,1.75,2.2,2.6]; ys=[6.10,6.06,6.02,6.14,6.46,6.94]; gy=lambda a:cv2.Sobel(np.where(k,a,0).astype(F32),cv2.CV_32F,0,1,ksize=3)/8; gx=lambda a:cv2.Sobel(np.where(k,a,0).astype(F32),cv2.CV_32F,1,0,ksize=3)/8
        def line(f,half): g=np.hypot(gx(f),gy(f)); return np.clip(half-np.abs(f)/np.maximum(g,1e-4)+.5,0,1)*(g<.2)*k      # f: how far each point is from the line, turned into pixels by its own slope
        o=line(Y-np.interp(X,xs,ys)-.03,w*s.u*(.5+.5*m)*np.interp(X,[.45,1.0,1.75,2.1,2.35],[0,.38,1,.75,0])); o=o*(X>.45)*(X<2.33)
        return np.maximum(o,line(s.Rx[...,0],w*s.u*.55*(.5+.5*m)*np.interp(Y,[5.95,6.12,6.5,6.95],[0,1,.6,0]))*(Y>5.95)*(Y<6.95)).astype(F32)
    def tone(s): return gb(s.L,.6*s.u)
def paper(s,col,grain=.012,seed=9): return np.clip(np.array(col,F32)*(1+grain*(.35*s.noise(max(1.6,.8*s.u),seed)+.5*s.noise(3*s.u,seed+1)+.8*s.noise(60*s.u,seed+2)))[...,None],0,1)
def albedo(s):
    """the plain colour of every material, as a printer would mix it"""
    C=cfg.C; pal=C['palette']; n=dict(skin=SKIN,top=TOP,trousers=TROU,belt=BELT,staff=STAF,footwear=BOOT,cape=CAPE,gloves=GLOVE,scarf=cfg.SCAR,wraps=cfg.WRAP,band=cfg.BAND,trim=cfg.TRIM,metal=cfg.METL,robe=cfg.ROBE,hat=cfg.HAT,rock=ROCK); T=np.zeros((64,3),F32)
    for k,i in n.items():
        if k in pal: T[i]=pal[k]
    for k,d in C['extras'].items(): T[cfg.EX[k]]=np.array(d['color'])*(1.6 if d.get('finish')=='metal' else 1.)
    T[EYE_]=(.75,.74,.70); T[NAIL]=T[SKIN]; T[HAIR]=C['hair']['color']; T=np.clip(T,0,1)**(1/2.2); o=T[np.clip(s.M,0,63)]; o=np.where(s.hair[...,None],T[HAIR],o); o=lay(o,s.lips*(.92 if C['sex']=='female' else .45),np.clip(np.array(C['palette']['lips']),0,1)**(1/2.2)); return o.astype(F32)
def lay(img,a,col): return img*(1-a[...,None])+np.asarray(col,F32)*a[...,None]
def text(size,xy,t,fnt,fill,anchor='mm',track=0,shear=0,stroke=0,sfill=0):
    """lettering as a mask on a canvas of the given size"""
    im=Image.new('L',size,0); d=ImageDraw.Draw(im)
    if track:
        ws=[d.textlength(c,font=fnt)+track for c in t]; x=xy[0]-(sum(ws)-track)/2 if anchor[0]=='m' else xy[0]
        for c,w in zip(t,ws): d.text((x,xy[1]),c,font=fnt,fill=fill,anchor='l'+anchor[1],stroke_width=stroke); x+=w
    else: d.text(xy,t,font=fnt,fill=fill,anchor=anchor,stroke_width=stroke)
    return np.asarray(im,F32)/255
def fit(t,name,width,track=0,start=400):
    f=font(name,start); w=f.getlength(t)+track*start*(len(t)-1); return start*width/w
if __name__=='__main__':
    import styles_poster; styles_poster.run(sys.argv[1:])
