from style import *
def ink(s,title=None,tag=None,q=None):
    """pen drawing for a book: open paper, one black mass, lines that wrap the form"""
    q={**dict(mid=1.0,thick=3.6,gain=1.0,off=-.05,length=11,panel=True,inner=1.),**(q or {})}; u=s.u; T=s.tone(); tt=T.copy()
    # each material keeps its own range, so a dark coat stays dark and skin stays open
    d=1-ramp(tt,.10,.86)**.85; d=np.where(s.metal,1-ramp(tt,.20,.90)**1.05,d); d=np.where(s.M==SKIN,1.0-.98*ramp(tt,.26,.93),d); d=np.where(s.M==CAPE,.95-.9*ramp(tt,.17,.36),d); d=np.where(s.hair,np.maximum(1-ramp(gb(s.L,.35*u),.04,.40)*.95,.20),d); sf=np.clip((320-s.fw)/160,0,1)*np.clip(s.hz*1.6,0,1); d=np.where(s.face,d*(1-.74*sf),d)      # a small face stays open paper: its features are drawn, not hatched
    d=np.clip((d-.5)*q['gain']+.5+q['off'],0,1); d=np.where(d<.09,0,d); d=np.where(d>.94,1,d)
    bg=~s.fig&~s.rock; x0=int(s.W*.62); yy,xx=np.mgrid[0:s.H,0:s.W]; pan=(xx>x0) if q['panel'] else np.zeros_like(bg); sky=1-ramp(gb(s.L,3*u),.12,.62); d=np.where(bg,np.where(pan,np.clip(.22+.66*sky,0,1),0),d); d=np.where(s.rock,np.clip(1.0-ramp(T,.05,.55),0,1),d)
    a=s.pen(q['mid']*2,q['length'],band=True); fine=s.pen(q['mid']*1.35,q['length']*.6,band=True,seed=4); a=np.where(s.face|(s.M==SKIN),fine,a); a=np.where((sf>.3)&s.hair,s.pen(q['mid']*1.5,q['length']*1.6,band=True,seed=6),a); I=np.clip((d-a)/.09+.5,0,1)*(d>0); I=np.where(d>=1,1,I); halo=cv2.distanceTransform((~s.fig).astype(np.uint8),cv2.DIST_L2,5); I=np.where(bg&(halo<2.2*u),0,I)      # a thin gap of paper lifts the figure off the background
    I=np.maximum(I,s.lines(q['mid']*1.5,q['thick'],inner=q['inner'])); I=eyes(s,np.ones((s.H,s.W,3),F32),I)[1] if s.fw<320 else I; e=int(16*u); fr=np.zeros((s.H,s.W),np.uint8); w=3.2*u
    if q['panel']: cv2.line(fr,(x0,e),(x0,s.H-e),255,int(w*.7)); 
    I=np.where((fr>0)&~s.fig,1,I); wob=(s.noise(40*u,31)*.5*u); D=np.minimum.reduce([xx-e,s.W-e-xx,yy-e,s.H-e-yy])+wob; I=np.where(D<0,0,I); I=np.maximum(I,np.clip(w/2-np.abs(D)+.5,0,1)); return lay(paper(s,(.95,.945,.93),.010),I,(.085,.08,.08))

def boost(rgb,sat=1.7,lift=.0,cool=0.):
    l=LAB(rgb.reshape(-1,1,3)).reshape(rgb.shape); l[...,1:]*=sat; l[...,2]-=cool; l[...,0]=np.clip(l[...,0]*(1-lift)+100*lift,0,100); return RGB(l.reshape(-1,1,3)).reshape(rgb.shape)
def dots(s,amt,pitch=5.,ang=.26):
    """printer's dots: amt 0-1 is how much of the paper they cover"""
    yy,xx=np.mgrid[0:s.H,0:s.W].astype(F32); p=pitch*s.u; a=(xx*np.cos(ang)-yy*np.sin(ang))/p; b=(xx*np.sin(ang)+yy*np.cos(ang))/p; r=np.hypot(a-np.floor(a)-.5,b-np.floor(b)-.5)*p; R=np.sqrt(np.clip(amt,0,1.2)/np.pi)*p*1.06; return np.clip(R-r+.5,0,1)
def eyes(s,im,I,white=(.97,.96,.92),lid=1.5):
    """eyes are drawn, not shaded: clear white, coloured iris, black pupil, a spark, and a heavy upper lid, so they read at any size"""
    E=(s.M==EYE_).astype(np.uint8); u=s.u; n,cc,st,ce=cv2.connectedComponentsWithStats(cv2.dilate(E,np.ones((max(1,int(.8*u))|1,)*2,np.uint8))); ir=np.array(cfg.C['iris'],F32); c=ir**.45; c=np.clip(c.mean()+(c-c.mean())*1.9,0,1); a_,b_=s.lab[...,1],s.lab[...,2]; ch=np.hypot(a_-gb(a_,6*u),b_-gb(b_,6*u))/(s.lab[...,0]+6); im=im.copy(); I=I.copy()
    for i in range(1,n):
        x,y,w,h,ar=st[i]
        if ar<max(12,4*u*u) or h<3: continue
        m=(cc==i)&(E>0); ys,xs=np.where(m); v=ch[ys,xs]; k=v>np.percentile(v,72); cx,cy=(np.median(xs[k]),np.median(ys[k])) if k.sum()>5 else (x+w/2,y+h/2); cx=np.clip(cx,x+w*.34,x+w*.66); r=np.clip(.27*w,.36*h,.62*h); yy,xx=np.mgrid[y-2:y+h+2,x-2:x+w+2].astype(F32); sl=(slice(y-2,y+h+2),slice(x-2,x+w+2)); M_=gb(m[sl].astype(F32),.35*u); D=np.hypot(xx-cx,yy-cy); f=lambda q:np.clip(q-D+.5,0,1)
        q=im[sl]; q=q*(1-M_[...,None])+np.array(white,F32)*M_[...,None]; g=f(r)*M_; q=q*(1-g[...,None])+c*g[...,None]; im[sl]=q; j=I[sl]*(1-M_); j=np.maximum(j,(np.clip(f(r)-f(r*.80),0,1)*.9+f(r*.46))*M_); sp=np.clip(r*.24-np.hypot(xx-cx+r*.34,yy-cy+r*.34)+.5,0,1); j=j*(1-sp); im[sl]=im[sl]*(1-sp[...,None])+sp[...,None]
        up=np.clip(gb(np.roll(m[sl].astype(F32),-int(max(1,lid*u)),0),.4*u)-M_*1.4,0,1); I[sl]=np.maximum(j,np.clip(up*1.6,0,1))
    return im,I
def comic(s,title=None,tag=None,q=None):
    """superhero comic cover: spotted blacks with feathered edges, flat colour in three steps, lines heavy outside and light inside, lettering partly behind the hero"""
    q={**dict(mid=1.15,thick=4.6,black=.17,feather=.17,sky=((.99,.86,.20),(.98,.50,.10),(.80,.10,.12)),number='1',price='25c'),**(q or {})}; u=s.u; H,W=s.H,s.W; yy,xx=np.mgrid[0:H,0:W].astype(F32); T=gb(s.L,1.6*u); al=albedo(s)
    col=boost(al,1.55,.10); col=np.where(s.metal[...,None]&(np.ptp(al,2)<.10)[...,None],boost(al,1.0,.40,cool=11),col); col=np.where((s.M==SKIN)[...,None],boost(al,1.22,.36),col); col=np.where(((s.M==CAPE)|(np.isin(s.M,CLOTHS)&(al.mean(2)<.45)))[...,None],boost(al,1.75,.14),col); col=np.where(s.hair[...,None],boost(al,1.4,.10),col)
    lo=np.where(s.metal,.40,np.where(s.M==SKIN,.40,np.where(s.M==CAPE,.095,np.where(s.hair,.17,.22)))); hi=np.where(s.metal,.80,np.where(s.M==SKIN,.80,np.where(s.M==CAPE,.24,np.where(s.hair,.36,.55)))); e=.014
    sh=col*np.array([.60,.58,.74],F32); lt=np.where(s.metal[...,None],1.,np.clip(col*1.06+.13,0,1)); a1=ss(T,lo-e,lo+e)[...,None]; a2=ss(T,hi-e,hi+e)[...,None]; fig=sh*(1-a1)+col*a1; fig=fig*(1-a2)+lt*a2
    ey=gb((s.M==EYE_).astype(F32),.4*u)[...,None]; ew=np.where((gb(s.lab[...,1],.5*u)<-5)[...,None],np.array([.16,.72,.34],F32) if cfg.C['iris'][1]>cfg.C['iris'][0]*1.5 else boost(np.array(cfg.C['iris'],F32)[None,None]**.45,1.6,.1),np.array([.97,.96,.92],F32)); fig=fig*(1-ey)+ew*ey
    bk=np.where(s.metal,q['black']*1.25,np.where(s.M==SKIN,.105,np.where(s.M==CAPE,.040,np.where(s.hair,.10,.12)))); fe=np.where(s.M==CAPE,.05,np.where(s.hair,.10,np.where(s.M==SKIN,.10,q['feather']))); d=1-ramp(gb(s.L,.9*u),bk,bk+fe); p=s.pen(2.3,15,band=True); I=np.clip((d-p)/.10+.5,0,1)*(d>.02); I=np.where(d>=.99,1,I)*s.fig      # blacks end in tapering strokes
    nr=np.clip(gb((s.M==EYE_).astype(F32),4*u)*9,0,1); I=I*(1-.75*nr)
    I=np.maximum(I,s.lines(q['mid']*1.35,q['thick'],face=1.1)*(s.fig|s.rock|True))
    hp=s.pen(1.7,30,band=True,seed=6); pale=np.clip((np.mean(cfg.C['hair']['color'])-.05)/.12,0,1); I=np.maximum(I,np.clip((.06+.13*pale-hp)/.08+.5,0,1)*gb(s.hair.astype(F32),.5*u)*(pale>0)); fig,I=eyes(s,fig,I)      # pale hair needs drawn locks or it reads as a bare head
    # sky: rays from behind the hero, one colour screened over the next
    P=s.cam(np.array([s.me['P']['neck01'],s.me['P']['root']],float)); cx,cy=P[0,0],P[:,1].mean()*.6+P[0,1]*.4; r=np.hypot(xx-cx,yy-cy)/H; th=np.arctan2(yy-cy,xx-cx); c0,c1,c2=[np.array(v,F32) for v in q['sky']]; ray=.5+.5*np.sign(np.sin(th*15+1.3*np.sin(th*3)+.8*np.sin(th*7))); sky=np.broadcast_to(c0,(H,W,3)).copy()
    sky=lay(sky,dots(s,ramp(r,.10,.52)*1.25,6.5),c1); sky=lay(sky,dots(s,ramp(r,.42,.88)*1.25,6.5,.9),c2); sky=np.where((ray>.5)[...,None]&(r>.13+.03*np.sin(th*41))[...,None],sky*np.array([1.,.90,.80],F32),sky)
    rk=np.where((T>.30)[...,None],np.array([.46,.36,.52],F32),np.array([.25,.19,.36],F32)); rk=np.where((T>.50)[...,None],np.array([.72,.56,.60],F32),rk); rd=1-ramp(gb(s.L,.8*u),.08,.34); I=np.where(s.rock,np.maximum(I,np.clip((rd-p)/.1+.5,0,1)*(rd>.03)),I)
    im=sky; im=np.where(s.rock[...,None],rk,im)
    if title: im=comic_title(s,im,title,q)
    f=np.maximum(s.fig,0).astype(F32); f=np.where(s.hair,np.maximum(np.clip((s.HA-.25)/.3,0,1),f*(s.M>0)),f); wh=cv2.distanceTransform((~s.fig).astype(np.uint8),cv2.DIST_L2,5)
    im=lay(im,np.clip(2.6*u+q['thick']*u*.55-wh+.5,0,1)*(~s.rock),(1,1,1)); im=im*(1-f[...,None])+fig*f[...,None]; bgI=np.where(s.fig|(wh<q['thick']*u*.9)|s.rock,I,0); im=lay(im,bgI,(.045,.035,.06))
    if tag: im=comic_tag(s,im,tag)
    return np.clip(im*paper(s,(1.,.985,.945),.012),0,1)
def comic_title(s,im,t,q):
    H,W=s.H,s.W; u=s.u; L=[t.upper().replace('|',' ')]; y=.020*H
    for k,l in enumerate(L):
        sz=min(fit(l,'bangers-latin-400-normal',W*.93),H*.17); f=font('bangers-latin-400-normal',sz); m=text((W,H),(W*.5,y+sz*.40),l,f,255); M2=np.array([[1,-.10,W*.10*(y+sz*.4)/W],[-.045,1,.045*W*.5]],F32); m=cv2.warpAffine(m,M2,(W,H)); y+=sz*.86
        k_=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r)+1,)*2); o=cv2.dilate(m,k_(6*u)); ex=o.copy()
        for i in range(1,int(13*u),2): ex=np.maximum(ex,np.roll(np.roll(o,i,0),int(i*.55),1))
        im=lay(im,ex,(.05,.04,.08)); im=lay(im,cv2.dilate(m,k_(2.4*u)),(1,1,1)); yy=np.linspace(0,1,H)[:,None]; b,b2=m.max(1).nonzero()[0][[0,-1]]/H; g=np.clip((yy-b)/(b2-b),0,1); c=np.array([.12,.30,.80],F32)*(1-g[...,None])+np.array([.10,.72,.96],F32)*g[...,None]; im=im*(1-m[...,None])+c*m[...,None]
    bx,by=int(.045*W),int(.045*H*1.0); f1=font('anton-latin-400-normal',.020*H)
    return im
def own(s,col,al,sat,lift):
    """colours the person asked for win over the style's own set; the style only tints them. Lips always keep theirs"""
    n=dict(skin=SKIN,top=TOP,trousers=TROU,belt=cfg.BELT,staff=cfg.STAF,footwear=cfg.BOOT,cape=CAPE,gloves=cfg.GLOVE,scarf=SCAR,robe=ROBE,hat=HAT,band=cfg.BAND,wraps=cfg.WRAP); k=[n[q] for q in cfg.USER.get('palette',{}) if q in n]
    m=(np.isin(s.M,k)&~s.hair)|(s.hair if 'color' in cfg.USER.get('hair',{}) else False); t=boost(al,sat,lift); col=np.where(m[...,None],t,col); return lay(col,s.lips*.9,boost(np.array(cfg.C['palette']['lips'],F32)[None,None]**(1/2.2),1.3,lift*.6)[0,0])
def wear(s,col,by):
    """a flat colour for each garment, so shirt, trousers and scarf don't melt into the cape"""
    for m,c in by.items(): col=np.where(((s.M==m)&~s.hair)[...,None],np.array(c,F32),col)
    return col
def comic_tag(s,im,t):
    # try it on one, two or three lines, in either bottom corner, and keep the place that hides least of the figure (feet above all)
    H,W=s.H,s.W; u=s.u; best=None; wd=t.replace('|',' ').split(); opts=[t.split('|')] if '|' in t else [[' '.join(wd)]]+[[' '.join(wd[:i]),' '.join(wd[i:])] for i in range(1,len(wd))]+[[' '.join(wd[:i]),' '.join(wd[i:j]),' '.join(wd[j:])] for i in range(1,len(wd)-1) for j in range(i+1,len(wd))]; f=font('bangers-latin-400-normal',.036*H)
    for o in opts:
        o=[l.upper() for l in o]; w=max(f.getlength(l) for l in o)+34*u; h=(len(o)*.040*H)+18*u
        for x0 in(W-w-20*u,20*u):
            if x0<4*u or x0+w>W-4*u: continue
            y0=H-h-20*u; c=s.fig[int(y0-8*u):,int(x0-8*u):int(x0+w+8*u)].sum()/(H*W)*100+.05*len(o)+(.02 if x0<W/3 else 0)+.0006*(w/u)*(len(o)==1)*.2
            if best is None or c<best[0]: best=(c,o,x0)
    t='|'.join(best[1]) if best else t; X=best[2] if best else None
    H,W=s.H,s.W; u=s.u; L=t.upper().split('|'); f=font('bangers-latin-400-normal',.036*H); w=max(f.getlength(l) for l in L)+34*u; h=(len(L)*.040*H)+18*u; x0,y0=(W-w-20*u if X is None else X),H-h-20*u
    for d_,c in((5*u,(.05,.04,.08)),(2.2*u,(.05,.04,.08)),(0,(1.,.93,.30))): 
        a,b=(x0-2.2*u+ (d_ if d_>3*u else 0),y0-2.2*u+(d_ if d_>3*u else 0)) if d_ else (x0,y0); im[int(b):int(b+h+(4.4*u if d_ else 0)),int(a):int(a+w+(4.4*u if d_ else 0))]=c
    for i,l in enumerate(L): im=lay(im,text((W,H),(x0+w/2,y0+9*u+(i+.52)*.040*H),l,f,255,track=1.2*u),(.70,.05,.08) if i==0 else (.05,.04,.08))
    return im

def strip(s,title=None,tag=None,q=None):
    """1900s newspaper page: clear even outlines, no blacks, flat pastel tints broken by printer's dots, a big moon, a balloon"""
    q={**dict(sky=(.36,.56,.70),moon=(.98,.92,.62),mid=1.0,thick=2.3,number='7'),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); T=gb(s.L,1.4*u); al=albedo(s); g_=np.random.default_rng(3); I=np.zeros((H,W),np.uint8); im=np.broadcast_to(np.array(q['sky'],F32),(H,W,3)).astype(F32).copy(); g=ss(yy,.02*H,.80*H); im=im*(1-g[...,None])+np.array([.93,.80,.66],F32)*g[...,None]; cl=ss(s.noise(120*u,11)*.7+s.noise(46*u,12)*.35-np.abs(yy/H-.42)*3.2,-.30,-.18); im=lay(im,cl*.80,(.95,.90,.78))      # evening sky, let down from blue to rose, with a bank of cloud
    P=s.cam(np.array([s.me['P']['head'],s.me['P']['root']],float)); mx,my=P[0,0]+.17*W,P[0,1]+.05*H; m=np.clip(.165*H-np.hypot(xx-mx,yy-my)+.5,0,1); im=lay(im,m,q['moon']); cv2.circle(I,(int(mx),int(my)),int(.165*H),255,int(1.4*u),cv2.LINE_AA)
    cols=[(.86,.78,.38),(.80,.52,.42),(.72,.78,.44),(.66,.60,.72),(.90,.84,.52),(.62,.74,.76)]; x=-.02*W; i=0
    while x<W:      # a street of roofs and towers, every window ruled in
        w=g_.uniform(.10,.17)*W; h=g_.uniform(.16,.36)*H; y0=int(H*.90-h); X0,X1=int(x),int(x+w); im[y0:int(H*.90),max(0,X0):max(0,X1)]=cols[i%6]; cv2.rectangle(I,(X0,y0),(X1,int(H*.90)),255,int(1.4*u),cv2.LINE_AA); cv2.rectangle(I,(X0-int(3*u),y0),(X1+int(3*u),y0+int(6*u)),255,int(1.1*u),cv2.LINE_AA)
        rh=int(w*g_.uniform(.55,.95)); rf=np.array([[X0-int(5*u),y0],[(X0+X1)//2,y0-rh],[X1+int(5*u),y0]],np.int32); cv2.fillPoly(im,[rf],[float(v) for v in((.74,.40,.34),(.50,.52,.62),(.62,.46,.36))[i%3]]); cv2.polylines(I,[rf],True,255,int(1.4*u),cv2.LINE_AA)
        for r_ in range(1,6): cv2.line(I,(int((X0+X1)/2-(X1-X0)/2*r_/6),int(y0-rh+rh*r_/6)),(int((X0+X1)/2+(X1-X0)/2*r_/6),int(y0-rh+rh*r_/6)),255,max(1,int(.8*u)),cv2.LINE_AA)
        n=max(2,int(w/(.026*W))); sx=(X1-X0)/(n+.4)
        for a in range(n):
            for b in range(int(h/(.036*H))): 
                p0=(int(X0+sx*(a+.35)),int(y0+(14+b*36*.9)*u)); p1=(int(p0[0]+sx*.52),int(p0[1]+20*u)); 
                if p1[1]<H*.88 and p0[0]>=0 and p1[0]<W: im[p0[1]:p1[1],p0[0]:p1[0]]=(q['moon'] if g_.random()<.34 else np.array(cols[i%6])*.70); cv2.rectangle(I,p0,p1,255,max(1,int(.9*u)),cv2.LINE_AA)
        x+=w+g_.uniform(-.004,.010)*W; i+=1
    gr=np.clip((yy-.90*H)/u,0,1); im=lay(im,gr,(.45,.66,.42)); I=np.maximum(I,np.zeros_like(I)); cv2.line(I,(0,int(.90*H)),(W,int(.90*H)),255,int(1.4*u)); I=(I.astype(F32)/255)
    col=boost(al,1.25,.40); gold=(np.ptp(al,2)>.30)&s.metal; col=np.where(s.metal[...,None],np.array([.80,.86,.90],F32),col); col=np.where(gold[...,None],np.array([.93,.62,.20],F32),col); col=np.where((s.M==SKIN)[...,None],np.array([.97,.82,.68],F32),col); bl=(s.M==CAPE)|(np.isin(s.M,CLOTHS)&(al.mean(2)<.45)); col=np.where(bl[...,None],np.array([.86,.36,.24],F32),col); col=wear(s,col,{TOP:(.93,.76,.42),TROU:(.40,.52,.66),SCAR:(.38,.60,.44),ROBE:(.70,.50,.66),HAT:(.52,.40,.30)}); col=np.where(s.rock[...,None],np.array([.80,.70,.50],F32),col); col=np.where(s.hair[...,None],np.array([.42,.28,.18],F32),col); col=own(s,col,al,1.12,.34)
    base=np.where(s.metal,.42,np.where(s.M==SKIN,.46,np.where(bl,.11,.25))); sh=ss(base-T,-.015,.015)*.42; f=(s.fig|s.rock).astype(F32); im=im*(1-f[...,None])+col*f[...,None]; im=lay(im,np.maximum(dots(s,sh,3.0,.4)*.75,0)*f,np.array([.30,.40,.55],F32))
    I=np.where(f>0,s.lines(q['mid'],q['thick'],shade=.5,inner=1.1,face=1.1),np.maximum(I,s.lines(q['mid'],q['thick'],shade=.5)*(cv2.dilate(f,np.ones((int(3*u)|1,)*2))>0))); p=s.pen(1.7,14,band=True); hd=.30-1.2*ramp(T,.05,.30)*np.where(bl,1.6,1); I=np.maximum(I,np.clip((hd-p)/.1+.5,0,1)*(hd>.02)*s.fig); hp=s.pen(1.5,30,band=True,seed=6); I=np.maximum(I,np.clip((.19-hp)/.10+.5,0,1)*gb(s.hair.astype(F32),.5*u)*.85); im,I=eyes(s,im,I,lid=1.); im=lay(im,np.clip(dots(s,np.full((H,W),.20,F32),3.0,1.1)*.34,0,1)*(1-m*(1-f)),(.80,.42,.38)); im=lay(im,np.clip(dots(s,(.42*(1-g)+.05).astype(F32),3.4,.2)*.38,0,1)*(1-f)*(1-m),(.16,.34,.56)); im=lay(im,I*.93,(.13,.11,.12))
    e=int(9*u); D=np.minimum.reduce([xx-e,W-e-xx,yy-e,H-e-yy]); im=np.where((D<0)[...,None],np.array([.96,.94,.88],F32),im); im=lay(im,np.clip(1.5*u-np.abs(D)+.5,0,1),(.13,.11,.12))
    if tag:
        L=tag.upper().split('|'); fz=font('comic-neue-latin-700-normal',.026*H); w=max(fz.getlength(l) for l in L)+26*u; h=(len(L)*.029*H)+20*u; x0,y0=(26*u,30*u); b=np.zeros((H,W),np.uint8); cv2.rectangle(b,(int(x0+12*u),int(y0)),(int(x0+w-12*u),int(y0+h)),255,-1); cv2.rectangle(b,(int(x0),int(y0+12*u)),(int(x0+w),int(y0+h-12*u)),255,-1)
        for a_ in((x0+12*u,y0+12*u),(x0+w-12*u,y0+12*u),(x0+12*u,y0+h-12*u),(x0+w-12*u,y0+h-12*u)): cv2.circle(b,(int(a_[0]),int(a_[1])),int(12*u),255,-1)
        mo=s.cam(np.asarray(s.me['P']['head'])[None]+s.me['G']['head']@np.array([0,.15,1.]))[0,:2]; bs=np.array([x0+w*.63,y0+h]); v_=bs-mo; tip=mo+v_/max(np.linalg.norm(v_),1)*min(1.75*s.ppu,np.linalg.norm(v_)*.6)      # the tail points at the mouth and stops short of the head
        cv2.fillPoly(b,[np.array([[x0+w*.55,y0+h-3*u],[x0+w*.72,y0+h-3*u],tip],np.int32)],255); im=np.where((b>0)[...,None],np.array([.975,.965,.93],F32),im); k_=cv2.morphologyEx(b,cv2.MORPH_GRADIENT,np.ones((int(1.9*u)|1,)*2,np.uint8)); im=lay(im,k_.astype(F32)/255,(.13,.11,.12))
        for i,l in enumerate(L): im=lay(im,text((W,H),(x0+w/2,y0+10*u+(i+.5)*.029*H),l,fz,255),(.13,.11,.12))
    if title:
        t_=title.replace('|',' ').upper(); fz=font('comic-neue-latin-700-normal',.030*H); w=fz.getlength(t_)+34*u; h=.050*H; x0,y0=W/2-w/2,H-24*u-h; b=np.zeros((H,W),np.uint8); cv2.rectangle(b,(int(x0),int(y0)),(int(x0+w),int(y0+h)),255,-1); im=np.where((b>0)[...,None],np.array(q['moon'],F32),im); im=lay(im,cv2.morphologyEx(b,cv2.MORPH_GRADIENT,np.ones((int(1.9*u)|1,)*2,np.uint8)).astype(F32)/255,(.13,.11,.12)); im=lay(im,text((W,H),(W/2,y0+h/2),t_,fz,255),(.13,.11,.12))
    cv2_=np.zeros((H,W),np.uint8); c_=(int(W-34*u),int(34*u)); cv2.circle(cv2_,c_,int(15*u),255,-1,cv2.LINE_AA); im=lay(im,cv2_.astype(F32)/255,(.13,.11,.12)); im=lay(im,text((W,H),c_,q['number'],font('comic-neue-latin-700-normal',.022*H),255),(.97,.95,.90)); return np.clip(im*paper(s,(1.,.985,.93),.030),0,1)
