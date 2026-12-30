from styles_ink import *
import time
g=np.random.default_rng(4)
def sm(s,m,r): return ss(gb(m.astype(F32),r*s.u),.5-.10/max(r,1),.5+.10/max(r,1))      # cut a shape with scissors: small bumps go, the big outline stays
def wobble(s,m,a=.9,sc=16,seed=21):
    dx,dy=s.noise(sc*s.u,seed)*a*s.u,s.noise(sc*s.u,seed+1)*a*s.u; yy,xx=np.mgrid[0:s.H,0:s.W].astype(F32); return cv2.remap(m.astype(F32),xx+dx.astype(F32),yy+dy.astype(F32),cv2.INTER_LINEAR)
def ring(s,c,r,w): 
    yy,xx=np.mgrid[0:s.H,0:s.W].astype(F32); return np.clip(w/2-np.abs(np.hypot(xx-c[0],yy-c[1])-r)+.5,0,1)
def disc(s,c,r): 
    yy,xx=np.mgrid[0:s.H,0:s.W].astype(F32); return np.clip(r-np.hypot(xx-c[0],yy-c[1])+.5,0,1)
def head(s): p=s.cam(np.array([s.me['P']['head'],s.me['P']['neck01']],float)); return p[0,:2],np.linalg.norm(p[0,:2]-p[1,:2])
def skyline(s,y0,h,seed=3,sc=1.):
    """a far castle on a hill, one flat shape"""
    r=np.random.default_rng(seed); H,W=s.H,s.W; m=np.zeros((H,W),np.uint8); x=np.linspace(0,W,60); hill=y0-h*.35*np.exp(-((x-W*.86)/(W*.20))**2)-h*.08*np.sin(x/W*9+1); cv2.fillPoly(m,[np.concatenate([np.stack([x,hill],1),[[W,H],[0,H]]]).astype(np.int32)],255); b=y0-h*.30
    for fx,fw,fh in((.74,.030,.40),(.785,.045,.62),(.83,.030,.50),(.865,.055,.86),(.915,.030,.55),(.95,.040,.38)):
        X0,X1,Y=int(fx*W),int((fx+fw)*W),int(b-fh*h); cv2.rectangle(m,(X0,Y),(X1,H),255,-1); n=4; q=(X1-X0)/(2*n-1)
        for i in range(n): cv2.rectangle(m,(int(X0+2*i*q),int(Y-q*1.3)),(int(X0+(2*i+1)*q),Y),255,-1)
        if fh>.6: cv2.fillPoly(m,[np.array([[X0-q,Y-q],[(X0+X1)/2,Y-.38*h],[X1+q,Y-q]],np.int32)],255)
    return m.astype(F32)/255
def flat(s,title=None,tag=None,q=None):
    """1890s street poster: five inks, no modelling, one huge dark mass, one loud colour, a crayon outline"""
    q={**dict(ground=(.96,.60,.13),night=(.185,.085,.27),dark=(.055,.045,.075),paper=(.80,.72,.55),line=(.36,.31,.14),accent=(.95,.15,.07)),**(q or {})}; H,W,u=s.H,s.W,s.u; T=gb(s.L,4.5*u); yy,xx=np.mgrid[0:H,0:W].astype(F32)
    sp=(s.noise(max(1.5,.75*u),40)+.5*s.noise(1.9*u,41)); im=np.broadcast_to(np.array(q['ground'],F32),(H,W,3)).copy()*(1+.035*s.noise(50*u,6)+.03*np.clip(sp,-1,1))[...,None]
    c,hh=head(s); nx=W*.70+W*.03*np.sin(yy/H*7+1)+.10*W*ss(yy,.25*H,.7*H)*-1; im=lay(im,np.clip((xx-nx)/u+.5,0,1),q['night']); im=lay(im,wobble(s,skyline(s,H*.60,H*.34),1.5),q['dark'])
    skin=sm(s,(s.M==SKIN)&~s.hair,2.2); hair=sm(s,s.HA>.16,3.0); br=sm(s,(np.ptp(albedo(s),2)>.30)&s.metal,1.5); fig=sm(s,s.fig,3.2); T3=np.where(s.metal,T,0)
    im=lay(im,fig,q['dark']); hi=ss(gb(T3,7*u),.685,.70)*s.metal; mi=ss(gb(T3,7*u),.47,.485)*s.metal*.9; im=lay(im,mi*fig,np.array(q['night'],F32)*1.15); im=lay(im,sm(s,hi>.5,3.2)*fig,q['paper']); im=lay(im,br*fig,q['accent'])
    for m_ in((TROU,BOOT) if not cfg.C['costume']['robe'] else (BOOT,)): im=lay(im,sm(s,(s.M==m_)&~s.hair,2.4)*fig,np.array(q['night'],F32)*(1.25 if m_==TROU else .75))      # a second dark, so legs and cape don't melt together
    im=lay(im,sm(s,s.M==STAF,1.6)*fig,np.array(q['line'],F32)*1.25)
    if br.sum()<.002*H*W:      # the one loud colour goes on the scarf, or else on the shirt
        for m_ in(SCAR,TOP,CAPE,ROBE):
            if (s.M==m_).sum()>.003*H*W: im=lay(im,sm(s,(s.M==m_)&~s.hair,2.4)*fig,q['accent']); break
    im=lay(im,s.lines(1.3,1.3,detail=.1,shade=.2,inner=1.,face=0)*np.isin(s.M,[TROU,BOOT,CAPE,TOP,SCAR,ROBE])*fig*.8,q['dark'])
    sk_=np.clip(np.array(cfg.C['palette']['skin'],F32)*np.array([1.25,.95,.70],F32),0,1)**(1/2.2); kd=float(np.clip((.66-sk_.mean())/.34,0,.8)); im=lay(im,skin,np.array(q['paper'],F32)*(1-kd)+sk_*kd); hs=np.clip(.62+.30*sp-1.1*(gb(s.L,2*u)-.16)*3,0,1); im=lay(im,hair,np.array(q['line'],F32)*.80); im=lay(im,hair*(hs>.42),q['dark'])
    ls=s.L[(s.M==SKIN)&~s.hair]; p_=float(np.percentile(ls,65)) if len(ls)>50 else .7; sh=ss(gb(s.L,3*u),.66*p_,.58*p_)*skin; im=lay(im,sh*(sp>-.35)*(.55 if s.fw>300 else .40),q['line'])
    ln=s.lines(1.7,1.,detail=.5,inner=1.,face=1.5)*skin*(s.M!=EYE_); im=lay(im,np.clip(ln,0,1)*(~s.hair),np.array(q['line'],F32)*.45)
    green=(gb(s.lab[...,1],.6*u)<-6)&(s.M==EYE_)
    if (s.M==EYE_).any() and not green.any(): im,j_=eyes(s,im,np.zeros((H,W),F32),white=np.array(q['paper'])*1.15,lid=1.2); im=lay(im,j_,q['dark'])
    elif (s.M==EYE_).any(): ey=gb((s.M==EYE_).astype(F32),.5*u); im=lay(im,ey,np.array(q['paper'],F32)*1.12); im=lay(im,ey*ss(gb(s.lab[...,1],.6*u),-5,-9),np.array([.10,.42,.20],F32)); im=lay(im,ey*(gb(s.L,.6*u)<.14),q['dark'])
    D=np.abs(np.where(fig>.5,cv2.distanceTransform((fig>.5).astype(np.uint8),2,5),-cv2.distanceTransform((fig<=.5).astype(np.uint8),2,5))); w=(2.1+1.1*s.noise(26*u,12))*u; im=lay(im,np.clip(w-D+.5,0,1)*(.80+.2*np.clip(sp,-1,1)),np.array(q['line'],F32)*1.05)
    m_=int(6*u); im=cv2.copyMakeBorder(im[m_:H-m_,m_:W-m_].astype(F32),m_,m_,m_,m_,cv2.BORDER_REPLICATE)      # cut edges run clean off the sheet
    if title:
        L=title.upper().split('|'); f=font('londrina-solid-latin-900-normal',min(fit(L[0],'londrina-solid-latin-900-normal',W*.93,.03),.15*H)); k=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r)+1,)*2)
        m=wobble(s,text((W,H),(W*.5,H*.012+f.size*.42),L[0],f,255,track=f.size*.03),1.6,24); im=lay(im,cv2.dilate(m,k(3.6*u)),np.array(q['night'],F32)*.8); im=lay(im,m,q['paper']); y=H*.835
        if len(L)>1: f=font('londrina-solid-latin-900-normal',.135*H); m=wobble(s,text((W,H),(W*.955,y),L[1],f,255,'rm',0),1.8,26,23); im=lay(im,cv2.dilate(m,k(2.6*u)),np.array(q['line'],F32)*.8); im=lay(im,m,q['paper']); y+=.088*H
    if tag:
        for i,l in enumerate(tag.lower().split('|')): f=font('londrina-solid-latin-900-normal',.050*H); m=wobble(s,text((W,H),(W*.955,y+i*.048*H),l,f,255,'rm',0),1.4,20,25); im=lay(im,cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(2*u)+1,)*2)),q['dark']); im=lay(im,m,q['ground'])
    return np.clip(im*(1+.012*np.clip(sp,-1.5,1.5))[...,None],0,1)
def leaf(c,a,l,w,bend=.25):
    t=np.linspace(0,1,16); x=t*l; b=bend*l*np.sin(t*np.pi*.9); h=w*np.sin(np.pi*t**.8); P=np.concatenate([np.stack([x,b+h],1),np.stack([x,b-h],1)[::-1]]); C_,S_=np.cos(a),np.sin(a); return P@np.array([[C_,S_],[-S_,C_]])+c, np.stack([x,b],1)@np.array([[C_,S_],[-S_,C_]])+c
def nouveau(s,title=None,tag=None,q=None):
    """1890s decorative panel: a wreath behind the head, thick contour outside and hair-thin lines inside, pale colours close in tone, a frame that carries the lettering"""
    q={**dict(sky=(.80,.88,.76),low=(.97,.80,.56),sea=(.36,.62,.58),line=(.20,.21,.14),leaf=(.60,.70,.34),leaf2=(.40,.53,.44),gold=(.87,.62,.26),panel=(.97,.76,.62),letter=(.62,.13,.13)),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); T=gb(s.L,2.2*u); al=albedo(s)
    v=np.clip((yy/H-.12)/.62,0,1)[...,None]; im=np.array(q['sky'],F32)*(1-v)+np.array(q['low'],F32)*v; ys=H*.60; im=lay(im,np.clip((yy-ys-.006*H*np.sin(xx/W*5))/u,0,1)*(yy<H*.80),q['sea']); im=lay(im,np.clip((yy-H*.765-.02*H*np.sin(xx/W*4+2))/u,0,1),q['low'])
    im=lay(im,skyline(s,ys,H*.10)*(yy<ys+.004*H),(.88,.66,.48)); c,hh=head(s); c=c+np.array([0,-.10*hh]); R=.205*H; K=np.zeros((H,W),F32); im=lay(im,disc(s,c,R*.93),(.93,.93,.82)); im=lay(im,disc(s,c,R*.93)*ss(np.sin(np.arctan2(yy-c[1],xx-c[0])*24),.0,.1)*.35,(.84,.86,.66))
    def put(P,col,wd=1.4,rib=None):
        nonlocal im,K
        x0,y0=np.maximum(P.min(0)-4*u,0).astype(int); x1,y1=np.minimum(P.max(0)+4*u,[W,H]).astype(int)
        if x1<=x0 or y1<=y0: return
        a=np.zeros((y1-y0,x1-x0),np.uint8); p=((P-[x0,y0])*16).astype(np.int32); cv2.fillPoly(a,[p],255,cv2.LINE_AA,4); e=np.zeros_like(a); cv2.polylines(e,[p],True,255,max(1,int(round(wd*u))),cv2.LINE_AA,4)
        if rib is not None: cv2.polylines(e,[((rib-[x0,y0])*16).astype(np.int32)],False,255,max(1,int(round(.8*u))),cv2.LINE_AA,4)
        A=a.astype(F32)[...,None]/255; sl=(slice(y0,y1),slice(x0,x1)); im[sl]=im[sl]*(1-A)+np.array(col,F32)*A; K[sl]=np.maximum(K[sl]*(1-A[...,0]),e.astype(F32)/255)
    r=np.random.default_rng(6); n=30
    for i in range(n):      # laurel wreath, leaves lapping the same way round, berries between
        for k,(dr,da,L_,col) in enumerate(((.98,.55,.30,q['leaf2']),(1.04,-.35,.33,q['leaf']))):
            t=2*np.pi*(i+.5*k)/n; sg=1 if np.cos(t)>0 else -1; a=t+sg*(np.pi/2)*-1+da*sg*-1; P,rb=leaf(c+R*dr*np.array([np.cos(t),np.sin(t)]),a,L_*R*r.uniform(.9,1.1),.052*R,.18*sg); put(P,np.array(col)*r.uniform(.92,1.08),1.3,rb)
        t=2*np.pi*(i+.25)/n; b=c+R*1.16*np.array([np.cos(t),np.sin(t)]); th=np.linspace(0,2*np.pi,20); put(b+.026*R*np.stack([np.cos(th),np.sin(th)],1),(.80,.30,.22),1.2)
    for i in range(48):      # inner band of small three-blade marks
        t=2*np.pi*i/48; b=c+R*.84*np.array([np.cos(t),np.sin(t)])
        for da,L_ in((0,.085),(.55,.06),(-.55,.06)): P,_=leaf(b,t+da,L_*R,.014*R,0); put(P,q['gold'] if i%2 else (.80,.52,.36),.8)
    def spray(x0,lean,hh_,seed):      # tall stems with paired leaves and a crown of petals
        rr_=np.random.default_rng(seed); base=np.array([x0*W,H*.955])
        for j in range(5):
            f=(j-2)/2; L_=hh_*H*rr_.uniform(.72,1.05)*(1-.18*abs(f)); t=np.linspace(0,1,40); X_=base[0]+W*(.035*f*t**.8+lean*t**2*(1+.5*f))+.004*W*np.sin(t*9+j); Y_=base[1]-L_*t; Q=np.stack([X_,Y_],1); nrm_=np.stack([-np.gradient(Y_),np.gradient(X_)],1); nrm_/=np.linalg.norm(nrm_,axis=1,keepdims=True); wd=(2.6*(1-t)+1.3)[:,None]*u; put(np.concatenate([Q+nrm_*wd,(Q-nrm_*wd)[::-1]]),np.array(q['leaf'])*rr_.uniform(.8,1.05),1.1)
            for i in range(5,34,5): 
                for sg in(1,-1): P,rb=leaf(Q[i],np.arctan2(*(Q[i+1]-Q[i])[::-1])+sg*.75,.030*H*(1-.5*t[i])*rr_.uniform(.8,1.2),.0062*H,.22*sg); put(P,np.array(q['leaf2'] if (i//5)%2 else q['leaf'])*rr_.uniform(.9,1.12),1.1,rb)
            col_=np.array([(.86,.30,.24),(.96,.62,.42),(.92,.44,.36)][j%3]); m_=9
            for r0,l_ in((1.,1.),(.55,.7)):
                for i in range(m_): P,rb=leaf(Q[-1],2*np.pi*(i+.5*(l_<1))/m_,.024*H*l_,.0066*H*l_,0); put(P,col_*(1. if l_==1 else 1.12),1.1,rb)
            th=np.linspace(0,2*np.pi,24); put(Q[-1]+.0065*H*np.stack([np.cos(th),np.sin(th)],1),(.97,.80,.38),1.1)
    spray(.115,.02,.33,1); spray(.885,-.02,.40,2)
    col=boost(al,1.15,.42); gold=(np.ptp(al,2)>.30)&s.metal; col=np.where(s.metal[...,None],np.array([.86,.88,.82],F32),col); col=np.where(gold[...,None],np.array(q['gold'],F32),col); col=np.where((s.M==SKIN)[...,None],np.array([.98,.86,.72],F32)*(.6+.4*al/np.maximum(al.max(2,keepdims=True),.01)),col); bl=((s.M==CAPE)|(np.isin(s.M,CLOTHS)&(al.mean(2)<.45))); col=np.where(bl[...,None],np.array([.42,.62,.68],F32),col); col=wear(s,col,{TOP:(.93,.84,.66),TROU:(.60,.64,.50),SCAR:(.88,.50,.40),ROBE:(.78,.60,.62),HAT:(.56,.42,.36)}); col=np.where(s.hair[...,None],boost(al,1.6,.13),col); col=np.where(s.rock[...,None],np.array([.90,.74,.54],F32),col)
    col=own(s,col,al,.66,.34)
    base=np.where(s.metal,.5,np.where(s.M==SKIN,.6,np.where(bl,.14,.28))); t=np.clip((T-base)/(.42 if 1 else 1),-1,1); m=np.where(t>0,1+.16*t,1+.42*t)[...,None]; tint=np.array([.93,1.,1.0],F32); fig=np.clip(col*m*np.where((t<0)[...,None],tint,1),0,1); fig=np.where((s.metal&(T<.30))[...,None],fig*np.array([.82,.90,.92],F32),fig)
    f=(s.fig|s.rock).astype(F32); f=np.where(s.hair,np.clip((s.HA-.25)/.3,0,1),f); im=im*(1-f[...,None])+fig*f[...,None]; K*=1-f
    I=s.lines(.95,1.6,detail=.9,shade=.35,inner=1.,face=1.0); p=s.pen(1.5,20,band=True); hd=np.where(s.hair,.95-ramp(gb(s.L,.5*u),.05,.36),np.where(bl,.20-.24*ramp(T,.08,.26),np.where(s.rock,.30-.3*ramp(T,.15,.5),.24-.5*ramp(T,.12,.46)))); I=np.maximum(I,np.clip((hd-p)/.10+.5,0,1)*(hd>.03)*.9*(s.fig|s.rock)); I=I*np.where(s.fig|s.rock,1,0); im,I=eyes(s,im,I,lid=1.)
    D=cv2.distanceTransform((~s.fig).astype(np.uint8),2,5); sf=cv2.dilate(s.hair.astype(np.uint8),np.ones((3,3),np.uint8))>0; I=np.maximum(I,np.clip(np.where(gb(sf.astype(F32),3*u)>.3,1.7,3.6)*u-D+.5,0,1)*(~s.fig)); im=lay(im,np.maximum(K,I),q['line'])
    # frame and lettering
    def rr(x0,y0,x1,y1,r): qx=np.abs(xx-(x0+x1)/2)-(x1-x0)/2+r; qy=np.abs(yy-(y0+y1)/2)-(y1-y0)/2+r; return np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
    e=20*u; th_=.118*H; pic=rr(e,th_+14*u,W-e,H-e-.030*H,22*u); pn=rr(e,e*.8,W-e,th_,18*u); over=s.fig&(yy<th_+30*u)&False; pap=np.array([.955,.93,.85],F32); im=np.where((pic>0)[...,None]&~over[...,None],pap,im); im=np.where((pn<0)[...,None],np.array(q['panel'],F32),im)
    for D_ in(pic,pn): im=lay(im,np.clip(3.4*u-np.abs(D_)+.5,0,1),(.36,.42,.34)); im=lay(im,np.clip(1.0*u-np.abs(D_)+.5,0,1),(.66,.72,.60)); im=lay(im,np.clip(.8*u-np.abs(D_-4.8*u)+.5,0,1),q['line'])
    if title: t=title.upper().replace('|',' · '); f_=font('federo-latin-400-normal',min(fit(t,'federo-latin-400-normal',W*.84,.02),.080*H)); m=text((W,H),(W*.5,(e*.8+th_)/2-2*u),t,f_,255,track=f_.size*.02); im=lay(im,cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(1.6*u)+1,)*2)),q['line']); im=lay(im,m,q['letter'])
    if tag: f_=font('federo-latin-400-normal',.018*H); im=lay(im,text((W,H),(W*.5,H-e*.5-.013*H),tag.upper().replace('|',' '),f_,255,track=2*u),q['line'])
    return np.clip(im*paper(s,(1.,.99,.97),.030),0,1)
def strokes(im,sizes,canvas=None,hatch=None,mask=None):
    """lay brush strokes until the canvas agrees with the study: big brushes first, small ones only where something is still wrong"""
    im=(im*255).astype(np.uint8); H,W=im.shape[:2]; out=np.full((H,W,3),255,np.uint8) if canvas is None else (canvas*255).astype(np.uint8); L8=LAB(im/255.)[...,0]
    for r in sizes:
        ref=cv2.GaussianBlur(im,(0,0),max(.4,r*.32)); l=gb(L8,max(.8,r*.3)); gx,gy=cv2.Sobel(l,5,1,0),cv2.Sobel(l,5,0,1); s_=max(1.2,r*.9); a,b,c=[gb(q,s_) for q in(gx*gx,gx*gy,gy*gy)]; th=.5*np.arctan2(2*b,a-c)+np.pi/2; co=np.hypot(a-c,2*b)/(a+c+2.)
        err=np.linalg.norm(LAB(out/255.)-LAB(ref/255.),axis=2); err=err if mask is None else err*mask; st=max(1,int(r*.55)); ys,xs=np.mgrid[0:H:st,0:W:st]; j=st//2+1; ys=np.clip(ys.ravel()+g.integers(-j,j,ys.size),0,H-1); xs=np.clip(xs.ravel()+g.integers(-j,j,xs.size),0,W-1); k=err[ys,xs]>4.2; ys,xs=ys[k],xs[k]
        for i in g.permutation(len(ys)):
            y,x=ys[i],xs[i]; al=hatch is None or co[y,x]>.5; t=th[y,x] if al else hatch+g.normal(0,.05); ln=r*(1.1+2.2*co[y,x] if al else 2.6); dx,dy=np.cos(t)*ln,np.sin(t)*ln; cv2.line(out,(int((x-dx)*8),int((y-dy)*8)),(int((x+dx)*8),int((y+dy)*8)),tuple(int(v) for v in ref[y,x]),max(1,int(r)),cv2.LINE_AA,3)
    return out.astype(F32)/255
def cover(s,title=None,tag=None,q=None):
    """1920s magazine cover: white page, the figure cut out against it, broad slanting brush hatching, black rules, one red"""
    q={**dict(red=(.90,.25,.11),mast='The Sunday Lantern',date=time.strftime('%b. %-d, %Y').upper(),price='5c.'),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); PAPER=(.992,.978,.948); im=np.ones((H,W,3),F32)*np.array(PAPER,F32); ink_=(.05,.042,.040)
    # the name in two lines, small over large, kept clear above the head; then the ruled band; then the figure breaks out of the ring
    w=(title or q['mast']).replace('|',' ').upper().split(); ls=[' '.join(w[:-1]),w[-1]] if len(w)>1 else w; y=.020*H; fn='playfair-display-sc-latin-900-normal'
    for l,mx in zip(ls[-2:],(.052,.118) if len(ls)>1 else (.13,)): f=font(fn,min(fit(l,fn,W*.90,.01),mx*H)); m=text((W,H),(W*.5,y+f.size*.42),l,f,255,track=f.size*.01); m=cv2.warpAffine(m,np.array([[1,-.16,.16*(y+f.size*.5)],[0,1,0]],F32),(W,H)); im=lay(im,m,ink_); y+=f.size*.86
    y0=min(y+.010*H,.186*H)
    for d in(0,.031*H): im[int(y0+d):int(y0+d+.0085*H),int(.045*W):int(.955*W)]=ink_
    f=font(fn,.0185*H)
    for x,tx,an in((.05,q['date'],'lm'),(.95,q['price'],'rm')): im=lay(im,text((W,H),(W*x,y0+.0198*H),tx,f,255,an),q['red'])
    c,hh=head(s); R=min(.172*H,.36*W); im=lay(im,disc(s,c,R*1.03),PAPER); im=lay(im,np.maximum(ring(s,c,R,3.*u),ring(s,c,R*.955,3.*u)),q['red'])
    # the study to paint from: lights pushed to paper white, darks kept rich, warm half-tones
    l=s.lab.copy(); L=l[...,0]/100; L=np.clip(1.32*np.clip(L-.05,0,1)**.86,0,.985); L=np.where(s.M==CAPE,L*.8+.05,L); L0=s.L; L=np.where(s.M==HAIR,np.minimum(L,L0*.95+.03),L); L=np.where(s.metal,np.maximum(L,gb(L,16*u)*.80),L); L=np.where(s.M==SKIN,np.minimum(L,.74+.35*np.maximum(L-.74,0)),L); l[...,0]=L*100; l[...,1]=l[...,1]*1.05+1.2; l[...,2]=l[...,2]*1.02+(9*(1-L)+2.5)*(s.M!=CAPE); st=RGB(l); xs=np.where(s.fig.any(0))[0]; xm,xh=(xs[0]+xs[-1])/2,(xs[-1]-xs[0])/2; f=s.fig.astype(F32)+s.rock*ss(xh*1.25-np.abs(xx-xm)+s.noise(18*u,9)*10*u,0,.05*W); f=np.where(s.hair,np.clip((s.HA-.2)/.35,0,1),f); yb=.945*H; f=f*(yy<yb); target=im*(1-f[...,None])+st*f[...,None]
    msk=cv2.dilate((f>.1).astype(np.uint8),np.ones((int(6*u)|1,)*2,np.uint8)).astype(F32); p=strokes(target,[v*u for v in(20,12,7,4,2.4,1.4)],im,hatch=-.95,mask=msk); sm_=np.clip(1.5-s.fw/(260.),.25,.8)*s.hz*(s.face|(s.M==EYE_)); sm_=gb(sm_.astype(F32),1.5*u)[...,None]; p=p*(1-sm_)+target*sm_; im=im*(1-msk[...,None])+p*msk[...,None]; ln=s.lines(1.1,2.6,detail=.45,shade=.7,face=.5); im=lay(im,ln*f*.66,(.10,.06,.05))
    im[int(yb):int(yb+.0105*H),int(.045*W):int(.955*W)]=ink_
    if tag: f_=font('playfair-display-sc-latin-900-normal',.0175*H); im=lay(im,text((W,H),(W*.5,yb+.030*H),tag.replace('|',' '),f_,255,track=.6*u),ink_)
    return np.clip(im*(1+.012*s.noise(1.6*u,5))[...,None],0,1)
def film(s,title=None,tag=None,q=None,portrait=None):
    """painted film one-sheet: a huge face in the sky, the hero lit from behind, two colours of light, title in the lower fifth"""
    q={**dict(cool=(.060,.205,.255),mid=(.06,.36,.37),warm=(1.,.86,.36),block='AN ORIGINAL HERO  ·  AN ORIGINAL STORY'),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); c,hh=head(s); gx,gy=W*.47,H*(.50 if portrait is not None else .36)
    n_=s.noise(120*u,3)*.6+s.noise(50*u,4)*.35+s.noise(22*u,5)*.2; r=np.hypot((xx-gx)/W*1.0,(yy-gy)/H*1.25); v=np.exp(-(r/.34)**2)+.10*n_*np.exp(-(r/.6)**2); im=np.array(q['cool'],F32)*(1+.20*n_[...,None])+np.array(q['mid'],F32)*np.clip(v*1.15,0,1)[...,None]+np.array(q['warm'],F32)*np.clip(v-.42,0,1)[...,None]**1.4*1.5
    rays=np.clip(np.sin(np.arctan2(yy-gy,xx-gx)*13+2.2*np.sin(np.arctan2(yy-gy,xx-gx)*5)),0,1)**2; im+=(rays*np.exp(-(r/.55)**2)*.10)[...,None]*np.array(q['warm'],F32)
    def grade(a,k):      # cool shadows, warm lights
        l=a@np.array([.3,.59,.11],F32); t=ss(l,.12,.72)[...,None]; return np.clip(np.array([.02,.115,.15],F32)*(1-t)*1.0+a*np.array([.62,.86,.92],F32)*(1-t)+a*np.array([1.08,.98,.70],F32)*t*1.12,0,1)*k
    if portrait is not None:      # the face, printed faintly into the sky
        pi,pm,(hx,hy),ph=portrait; k=.150*H/ph; w_,h_=int(pi.shape[1]*k),int(pi.shape[0]*k); A=cv2.bilateralFilter(cv2.resize(pi,(w_,h_),interpolation=cv2.INTER_AREA),0,.07,2.6*u); B=cv2.resize(pm,(w_,h_),interpolation=cv2.INTER_AREA); ox,oy=int(W*.52-hx*k),int(H*.262-hy*k); X0,Y0,X1,Y1=max(0,ox),max(0,oy),min(W,ox+w_),min(H,oy+h_); fa=np.zeros((H,W),F32); fi=np.zeros((H,W,3),F32); fa[Y0:Y1,X0:X1]=B[Y0-oy:Y1-oy,X0-ox:X1-ox]; fi[Y0:Y1,X0:X1]=A[Y0-oy:Y1-oy,X0-ox:X1-ox]; fa*=(1-ss(yy,.34*H,.47*H)); im=im*(1-.90*fa[...,None])+grade(fi,.92)*.90*fa[...,None]
    # with no close-up in the sky the figure itself has to fill it
    cs=skyline(s,H*.735,H*.12,sc=1.); im=lay(im,cs*(1-ss(yy,H*.755,H*.80)),np.array([.03,.13,.16],F32)); k=.62 if portrait is not None else .88; M2=np.array([[k,0,W*(.47 if portrait is not None else .49)-c[0]*k],[0,k,H*(.430 if portrait is not None else .215)-c[1]*k]],F32); wa=lambda a:cv2.warpAffine(a.astype(F32),M2,(W,H),flags=cv2.INTER_AREA)
    f=s.fig.astype(F32); f=np.where(s.hair,np.clip((s.HA-.25)/.3,0,1),f); F_=wa(f); I_=wa(grade(s.ref,1.12)); D=gb(F_,9*u); im+=(np.clip(D-F_,0,1)*.55)[...,None]*np.array(q['warm'],F32)*ss(yy,H*.86,H*.60)[...,None]; edge=np.clip(F_-gb(F_,3.2*u),0,1)*1.5; I_=I_+(edge*ss(yy,H*.80,H*.5))[...,None]*np.array(q['warm'],F32)*.75; im=im*(1-F_[...,None])+I_*F_[...,None]
    im=lay(im,ss(yy,.735*H,.86*H)*.93,(.060,.185,.225)); im=im+np.array([.035,.095,.115],F32)*(1-np.clip(im@np.array([.3,.59,.11],F32)*2.2,0,1))[...,None]; vg=1-.16*np.clip(np.hypot((xx/W-.5)/.72,(yy/H-.46)/.74)-.5,0,1); im*=vg[...,None]
    if title:
        t=title.upper().replace('|',' '); f_=font('limelight-latin-400-normal',min(fit(t,'limelight-latin-400-normal',W*.88,.02),.105*H)); m=text((W,H),(W*.5,H*.865),t,f_,255,track=f_.size*.02); im=lay(im,gb(m,7*u)*.75,(.01,.03,.04)); b=np.clip((yy-H*.865+f_.size*.36)/(f_.size*.72),0,1)[...,None]; g_=np.where(b<.52,np.array([1.,.95,.62],F32)*(1-b*.5)+np.array([.80,.55,.16],F32)*b*.5,np.array([.60,.40,.10],F32)*(1-b)+np.array([1.,.86,.42],F32)*b); im=im*(1-m[...,None])+g_*m[...,None]
    if tag: f_=font('poiret-one-latin-400-normal',.026*H); im=lay(im,text((W,H),(W*.5,H*.795),tag.upper().replace('|',' '),f_,255,track=5*u,stroke=int(.5*u)),(.97,.90,.62))
    f_=font('anton-latin-400-normal',.0135*H); im=lay(im,text((W,H),(W*.5,H*.945),q['block'],f_,255,track=1.6*u),(.62,.68,.60)); return np.clip(im*(1+.02*s.noise(1.6*u,7)+.012*s.noise(4*u,8))[...,None],0,1)
def portrait_of(path,height=2400):
    d=os.getcwd(); os.chdir(path); 
    try:
        a=np.load('ref.npy').astype(F32)/255; G=np.load('gb.npz'); m=((G['M']>0)&(G['M']!=ROCK)).astype(F32); m=np.maximum(m,np.load('hair2d.npz')['A'].astype(F32)); k=height/a.shape[0]; sz=(int(a.shape[1]*k),height); import runpy; cam=runpy.run_path('character.py')['CHARACTER'].get('camera',{}); me=pickle.load(open('meta.pkl','rb')); c=Cam(cam['eye'],cam['at'],cam['focal']*sz[0]/cam['W'],*sz); p=c(np.array([me['P']['head'],me['P']['neck01']],float)); return cv2.resize(a,sz,interpolation=cv2.INTER_AREA),cv2.resize(m,sz,interpolation=cv2.INTER_AREA),p[0,:2],float(np.linalg.norm(p[0,:2]-p[1,:2])*1.0)
    finally: os.chdir(d)

def marble(s,title=None,tag=None,q=None):
    """an ancient statue: one pale stone for skin, cloth, hair and steel alike; no colour anywhere, only form, hollow and shadow; blank eyes; the name cut into the plinth"""
    q={**dict(stone=(.88,.855,.805),room=(.115,.108,.105),key=(-.60,-.62,.52),relief=1.0),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); fig=np.maximum((s.fig|s.rock).astype(F32),np.where(s.hair,1,np.clip((s.HA-.3)/.4,0,1)).astype(F32)*(s.HA>.3)); solid=fig>.5
    e_=float(np.clip(head(s)[1]/130.,.25*u,u)); n=s.n.copy(); n[...,1]*=-1; n=np.where((n[...,2:]<0)&np.isin(s.M,CLOTHS+[CAPE])[...,None],-n,n); lo=(s.M==0)&solid; big=gb(solid.astype(F32),9*e_); lx,ly=-cv2.Sobel(big,5,1,0,ksize=5),-cv2.Sobel(big,5,0,1,ksize=5); ll=np.maximum(np.hypot(lx,ly),1e-6); t=np.clip(2.1*(1-big),0,.95); loose=np.stack([lx/ll*t,ly/ll*t,np.sqrt(1-t*t)],2); n=np.where(lo[...,None],loose,n).astype(F32)      # hair that flies free of the head is rounded off as one mass
    nb_=np.stack([gb(n[...,c]*solid,.9*e_) for c in range(3)],2)/(gb(solid.astype(F32),.9*e_)+1e-3)[...,None]
    hw=gb((s.hair|(s.M==HAIR)).astype(F32),1.5*e_); hd=np.stack([gb(n[...,c]*solid,7*e_) for c in range(3)],2)/(gb(solid.astype(F32),7*e_)+1e-3)[...,None]; nb_=nb_*(1-hw[...,None])+hd*hw[...,None]
    # hair is cut as locks: its light and dark become ridges and grooves
    h=np.clip(gb(s.L,.9*e_)-gb(s.L,5*e_),-.10,.10)*hw*46*e_*q['relief']; h=np.where(s.M==EYE_,0,h); gx,gy=cv2.Sobel(h,5,1,0)/8,cv2.Sobel(h,5,0,1)/8; nb_[...,0]-=gx; nb_[...,1]-=gy; ey=gb((s.M==EYE_).astype(F32),.8*e_)[...,None]; nb_=nb_*(1-ey)+hd*ey; nb_/=np.maximum(np.linalg.norm(nb_,axis=2,keepdims=True),1e-6)
    have=(solid&~lo).astype(F32); fillk=lambda a,d:np.where(lo,np.maximum(gb(a*have,30*u)/(gb(have,30*u)+1e-2),d),a); K_=fillk(s.key,.35*np.percentile(s.key[solid],98)); AO_=fillk(s.ao,.75*np.percentile(s.ao[solid],80)); k=K_/max(np.percentile(K_[solid],98),1e-3); d=U(q['key']); lam=np.clip(nb_@d.astype(F32),0,1); sh=np.clip(gb(k,1.2*u)*1.25,0,1); sh=np.where((s.M==CAPE)|(s.M==SCAR),.42+.58*sh,sh); key=lam*(.30+.70*sh); ao=np.clip(AO_/np.percentile(AO_[solid],80),0,1.1); hol=np.clip((h/(46*e_))*6,-.35,.2)
    rim=np.clip(nb_@U((.86,-.25,-.02)).astype(F32),0,1); I=key[...,None]*np.array([1.02,.93,.81],F32)*1.05+rim[...,None]*np.array([.36,.45,.56],F32)*.55*ao[...,None]+((.60+.40*(-nb_[...,1]))*ao)[...,None]*np.array([.165,.178,.200],F32)*1.15; m=solid.astype(F32); rr=.35*u+.65*e_; g=np.stack([gb(I[...,c]*m,r*rr)/(gb(m,r*rr)+1e-3) for c,r in enumerate((4.5,3.,2.))],2); I=.66*I+.34*g*np.array([1.04,1.,.95],F32); I*=(1+hol)[...,None]*(.55+.45*ao)[...,None]
    v=np.zeros((H,W),F32); wx=xx+s.noise(110*u,31)*22*u
    for sc,sd,am in((190,32,.55),(90,33,.35),(42,34,.22)): v+=am*(1-np.minimum(np.abs(cv2.remap(s.noise(sc*u,sd),wx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT))*2.2,1))**4
    C=np.array(q['stone'],F32)*(1-.15*v[...,None]*np.array([1,.96,.90],F32))*(1+.016*s.noise(1.5*u,35))[...,None]; st=ss(s.noise(34*u,36)*.6+s.noise(12*u,37)*.4,.5,2.2)*(1-ao)*1.6; C=C*(1-np.clip(st,0,1)[...,None]*np.array([.10,.16,.26],F32)); o=C*I; hv=U(d+np.array([0,0,1.])).astype(F32); o+=(np.clip(nb_@hv,0,1)**38*.13*sh)[...,None]
    gl=np.exp(-((xx/W-.42)**2/.12+(yy/H-.34)**2/.18)); bg=np.array(q['room'],F32)*(.34+1.2*gl*(1+.05*s.noise(70*u,38)))[...,None]; a=gb(fig,.5*u)[...,None]; im=bg*(1-a)+o*a; bl=gb(np.clip(im-.60,0,1),14*u); im=im+.35*bl; im=(1-np.exp(-im*1.8))/(1-np.exp(-1.8*1.02)); im=np.clip(im,0,1)**(1/1.10)
    y0=int(.915*H)
    if title:      # the plinth, with the name cut in
        pl=ss(yy,y0-1.5*u,y0+1.5*u); face=np.array([.30,.28,.255],F32)*((1.12-.45*xx/W)*(1-.45*np.clip((yy-y0)/(H-y0+1),0,1))*(1+.03*s.noise(1.5*u,39)+.04*s.noise(60*u,40)))[...,None]; edge=np.exp(-((yy-y0-3*u)/(1.8*u))**2)[...,None]*np.array([.34,.32,.29],F32); shd=gb(np.roll(fig,int(6*u),0)*(yy<y0),10*u)*np.exp(-(yy-y0)/(20*u))*(yy>=y0); face=face*(1-.45*np.clip(shd,0,1))[...,None]+edge
        f=font('federo-latin-400-normal',min(fit(title.upper().replace('|',' '),'federo-latin-400-normal',W*.62,.12),.036*H)); t=text((W,H),(W*.5,(y0+H)/2+3*u),' '.join(title.upper().replace('|',' ')) if 0 else title.upper().replace('|',' '),f,255,track=f.size*.12); t=t.astype(F32)/(255. if t.max()>1.5 else 1.); face=face*(1-.72*t[...,None])+np.clip(np.roll(t,(max(1,int(1.3*u)),max(1,int(1.*u))),(0,1))-t,0,1)[...,None]*.26; im=im*(1-pl[...,None])+face*pl[...,None]
    vg=1-.30*((xx/W-.5)**2*2.2+(yy/H-.48)**2*1.6); return np.clip(im*vg[...,None]+s.g.normal(0,.005,(H,W,1)).astype(F32),0,1)
def oil(s,title=None,tag=None,q=None):
    """the finished oil painting with its final touches: open light on the planes that face the lamp, one sharp place, a quieter background, small accents last"""
    q={**dict(light=1.0,focus=1.0,quiet=1.0),**(q or {})}; H,W,u=s.H,s.W,s.u; yy,xx=np.mgrid[0:H,0:W].astype(F32); p=np.asarray(Image.open('painting.png' if os.path.exists('painting.png') else 'ref.png').convert('RGB')); p=cv2.resize(p,(W,H),interpolation=cv2.INTER_AREA).astype(F32)/255; f=np.maximum(s.fig.astype(F32),np.clip(s.HA*1.4,0,1)); fs=gb(f,1.2*u); l=LAB(p); L=l[...,0]/100; c,hh=head(s)
    # lights: the brightest planes are opened up until they reach paper white; middle tones stay where they are
    t=np.percentile(L[f>.5],92); o=np.interp(L,[0,.10,.30,.55*t+.12,t,1],[0,.075,.30,.60*t+.16,min(.95,t+.26*q['light']),1.]).astype(F32); o=np.where(s.hair|(s.M==CAPE),.55*o+.45*L,o); k=np.where(s.M==SKIN,.55,1.); o=L+(o-L)*k
    # a light behind the figure on its shaded side, a dark one on its lit side: the oldest trick for making a figure stand clear
    sd=np.sign(((gb(s.key,6*u)*f)[:,W//2:].sum()-(gb(s.key,6*u)*f)[:,:W//2].sum())); dx=(xx-c[0])/W; gl=np.exp(-((dx*(1 if sd<=0 else -1)-.10)**2/.05+((yy-c[1])/H-.10)**2/.10)); bgL=L*(1-.20*q['quiet'])+.13*gl; bgL=gb(bgL,.6*u)*.8+gb(bgL,14*u)*.2; near=gb(f,26*u)*(1-fs); bgL=bgL*(1-.10*near); o=o*fs+bgL*(1-fs)
    l2=l.copy(); l2[...,0]=o*100; ch=1+.22*fs*(1-np.abs(o-.5)*1.4); l2[...,1]*=np.where(f>.5,ch,.82); l2[...,2]=l2[...,2]*np.where(f>.5,ch,.82)+fs*(ss(o,.62,.95)*4.0-ss(-o,-.30,-.05)*3.0); im=RGB(l2)
    # sharpest at the face, softer at the feet and hem
    d=np.hypot(xx-c[0],yy-c[1]); foc=np.exp(-(d/(2.6*hh+60*u))**2)*q['focus']; b=np.stack([gb(im[...,i],1.1*u) for i in range(3)],2); im=np.clip(im+(im-b)*(.25*fs+.55*foc*fs)[...,None],0,1)
    ln=s.lines(.7,1.7,detail=.35,shade=1.,inner=.7,face=.35); im=lay(im,ln*fs*.42,(.07,.05,.05)); vg=1-.26*np.clip(np.hypot((xx/W-.5)/.70,(yy/H-.45)/.72)-.45,0,1); return np.clip(im*vg[...,None],0,1)
# page shape, and where the figure's top and feet belong on it (a figure cut by the frame runs off the bottom edge instead), and its middle
LAY=dict(ink=None,comic=(.66,.175,.985,.50,.86),strip=(.62,.21,.978,.46,.72),nouveau=(.60,.232,.965,.45,.70),flat=(.665,.209,1.02,.40,1.),cover=(.769,.247,.925,.48,.86),film=None,marble=(.72,.085,.930,.49,.90))
def lay_out(name):
    """work out how large and where to set the scene, from the figure's own outline"""
    if LAY.get(name) is None: return {}
    page,top,bot,cx,wide=LAY[name]; M=np.load('gb.npz')['M']; A=np.load('hair2d.npz')['A']; H0,W0=M.shape; f=((M>0)&(M!=ROCK))|(A>.42); r=np.where(f.sum(1)>W0*.004)[0]; c=np.where(f.sum(0)>H0*.004)[0]; y0,y1,x0,x1=r[0],r[-1],c[0],c[-1]; cut=y1>=H0-4
    # a staff or a rock may run off the bottom while both feet are in view: that is still a whole figure
    P=pickle.load(open('meta.pkl','rb'))['P']; cm=Cam(cfg.EYE,cfg.AT,cfg.FOC*W0/cfg.W,W0,H0); ft=cm(np.array([P[n] for n in P if n[:5]=='foot.' or n[:6]=='toe1-1' or n[:6]=='toe5-1'],float))[:,1].max(); hd=cm(np.array([P['head'],P['neck01']],float)); ft+=.55*np.linalg.norm(hd[0,:2]-hd[1,:2])
    if cut and ft<H0*1.004: cut=False; y1=min(ft,H0-1)
    if cut: bot=1.02; k=(bot-top)*H0/(H0-y0); xm=(x0+x1)/2 if name!='flat' else np.where(A>.42)[1].mean() if (A>.42).any() else W0/2
    else: k=min((bot-top)*H0/(y1-y0),wide*page*H0/(x1-x0)); xm=(x0+x1)/2
    end=1.02 if cut else bot; yc=end-k*((H0-1 if cut else y1)/H0-.5); return dict(page=page,place=(float(k),float(cx-k*(xm-W0/2)/(H0*page)),float(yc)))
STYLES=dict(oil=oil,ink=ink,comic=comic,strip=strip,flat=flat,nouveau=nouveau,cover=cover,film=film,marble=marble)
def draw(name,title=None,tag=None,out=None,height=None,q=None,portrait=None,page=None,place=None):
    t=time.time(); kw=lay_out(name)
    if page: kw['page']=page
    if place: kw['place']=place
    s=Pic(height,**kw); im=film(s,title,tag,q,portrait_of(portrait) if portrait else None) if name=='film' else STYLES[name](s,title,tag,q); im=(np.clip(im,0,1)*255+.5).astype(np.uint8); out=out or name+'.png'; Image.fromarray(im).save(out); print(f'  {name} -> {out}  {im.shape[1]} x {im.shape[0]}  {time.time()-t:.0f} s'); return im
def run(a):
    import argparse,ast; p=argparse.ArgumentParser(description='Redraw a finished scene in another art style'); p.add_argument('style',choices=list(STYLES)+['every']); p.add_argument('--title'); p.add_argument('--tag'); p.add_argument('--out'); p.add_argument('--height',type=int); p.add_argument('--portrait',help='film only: another job folder whose close-up fills the sky'); p.add_argument('--page',type=float); p.add_argument('--place',type=ast.literal_eval,help='(scale,x,y)'); p.add_argument('--set',action='append',default=[],help='name=value, any setting listed at the top of the style'); o=p.parse_args(a); q={}
    for kv in o.set:
        k,v=kv.split('=',1)
        try: q[k]=ast.literal_eval(v)
        except (ValueError,SyntaxError): q[k]=v
    for n in(STYLES if o.style=='every' else [o.style]): draw(n,o.title,o.tag,None if o.style=='every' else o.out,o.height,q or None,o.portrait,o.page,o.place)
