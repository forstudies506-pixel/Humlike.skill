"""Trouser folds placed by cause: tension from crotch to hip and inner knee, slack above and below the knee, seams that hold still."""
import numpy as np
SIT=False
BENT=(True,False)      # right, left: set from the pose; a bent leg folds quite differently from a straight one
def segs(x,y,pts):
    d=np.full(x.shape,9e9); T=np.zeros(x.shape); sg=np.ones(x.shape); L=[np.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(pts[:-1],pts[1:])]; tot=sum(L); l0=0
    for (a,b),l in zip(zip(pts[:-1],pts[1:]),L):
        ux,uy=(b[0]-a[0])/l,(b[1]-a[1])/l; t=np.clip((x-a[0])*ux+(y-a[1])*uy,0,l); ex,ey=x-a[0]-t*ux,y-a[1]-t*uy; e=np.hypot(ex,ey); m=e<d; d=np.where(m,e,d); T=np.where(m,(l0+t)/tot,T); sg=np.where(m,np.sign(ux*ey-uy*ex),sg); l0+=l
    return d*sg,T
def curve(p,bow,n=9):
    a,b=np.array(p[0],float),np.array(p[1],float); t=np.linspace(0,1,n)[:,None]; nrm=np.array([-(b-a)[1],(b-a)[0]]); return [tuple(q) for q in a+(b-a)*t+nrm*bow*4*t*(1-t)]
def pipe(x,y,p,w,h,bow=0.,head=.25,lock=.55):      # a cord of cloth: steep on one side, soft on the other, thickest where it is pinched
    s,t=segs(x,y,curve(p,bow)); w_=w*(.55+.75*t); env=np.clip(t/head,0,1)**.7*np.clip((1-t)/(1-head),0,1)**.8; r=np.where(s>0,s/(w_*.75),s/(w_*1.35)); return h*env*(np.exp(-r**2)-lock*np.exp(-((s-1.55*w_)/(w_*.8))**2))
#  (start, end, width, height, bow) seen on one leg, x measured outward from the centre seam
# raised thigh: skin-tight along its top, jammed at the groin, and dragged in long lines from the crotch seam to the inner knee
WIDE=[((.10,2.05),(1.35,2.66),.110,.055,-.10),((.12,1.86),(1.40,2.32),.115,.055,-.08),((.18,1.66),(1.45,2.00),.095,.060,-.05),
      ((.12,1.50),(.98,-1.55),.075,.055,.05),((.16,1.20),(1.02,-1.85),.070,.050,.03),((.24,.75),(.92,-1.10),.060,.035,.05)]
STAND=[((.10,1.95),(1.30,2.58),.095,.070,-.10),((.12,1.76),(1.45,2.18),.100,.065,-.08),((.16,1.50),(1.15,1.55),.085,.045,-.05),((.16,1.25),(.95,-.1),.080,.030,.06)]
# sitting: the cloth jams in the lap. Deep flattened folds cross the groin crease, the rest is pulled tight over the thigh to the knee
SITF=[((.08,1.80),(1.50,2.62),.095,.070,-.10),((.10,1.58),(1.58,2.30),.115,.085,-.07),((.14,1.36),(1.52,1.96),.100,.060,-.04),((.20,1.12),(1.05,-.40),.080,.040,.05),((1.32,1.85),(1.18,.10),.085,.032,.06)]
def knee(k,bent):      # taut over the kneecap: folds only start at its corners and run back and down
    kx,ky=k
    if bent: return [((kx-.40,ky+.24),(kx-.85,ky+.62),.070,.060,.10),((kx-.42,ky+.02),(kx-.92,ky+.10),.075,.075,.08),((kx-.40,ky-.22),(kx-.90,ky-.42),.075,.070,-.08),((kx+.42,ky+.10),(kx+.86,ky+.30),.070,.055,-.08),((kx+.40,ky-.20),(kx+.85,ky-.40),.070,.055,.08),((kx-.55,ky-2.05),(kx+.22,ky-2.36),.075,.045,-.12),((kx+.52,ky-2.10),(kx-.10,ky-2.42),.075,.045,.12)]
    return [((kx-.44,ky+.30),(kx+.05,ky+.52),.070,.040,.14),((kx+.46,ky+.26),(kx+.02,ky+.46),.065,.035,-.14),((kx-.46,ky-.28),(kx+.10,ky-.52),.075,.050,-.14),((kx+.46,ky-.34),(kx-.06,ky-.64),.070,.045,.14),((kx-.50,ky-1.95),(kx+.30,ky-2.22),.080,.055,-.12),((kx+.52,ky-2.08),(kx-.20,ky-2.42),.080,.055,.12)]
def folds(x,y,z,kR,kL,wob):
    """kR,kL: knee centres (|x|,y). wob: two smooth noises that keep the lines from looking ruled"""
    o=np.zeros(x.shape); front=np.clip((z+.55)/.6,0,1)
    for sg,k,b in((-1,kR,BENT[0]),(1,kL,BENT[1])):
        L=SITF if SIT else (WIDE if b else STAND)
        m=(x*sg>-.02); X=x*sg+.07*wob[0]; Y=y+.09*wob[1]
        for a in L+knee(k,b): o+=pipe(X,Y,a[:2],a[2],a[3],a[4])*m*front
    return o
def top_folds(x,y,z,BL,TK,BH,wob,fem):
    """a shirt only folds where something pulls or gathers it: short pulls out of the armpit, long soft falls from the highest point of the chest, gathers standing
    on the belt, one slack sweep across the waist. Between those points it is smooth. Never arches across the belly: those read as sagging skin"""
    sm=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); o=np.zeros(x.shape); front=sm((z-.12)/.75); k=1.15 if fem else 1.      # nothing at the very edge: a fold there would nick the outline
    pull=[((1.98,6.92),(1.00,6.80),.115,.036,.07),((1.88,6.25),(1.46,4.95),.130,.036*k,-.07)]
    fall=[((1.28,5.50),(.66,3.70),.150,.050*k,-.05),((1.60,5.62),(1.40,3.70),.140,.056*k,.05)]
    sweep=[((1.72,4.98),(.10,4.14),.130,.056,.11)],[((1.62,4.58),(.52,3.96),.120,.040,.08)]
    belt=[((.44,BL),(.56,BL+.75),.075,.034,.05),((1.00,BL),(1.32,BL+1.55),.090,.046,-.05),((1.50,BL),(1.70,BL+.95),.080,.038,.04)] if TK else [((.95,BH),(1.02,BH+1.5),.130,.052,.03),((1.55,BH),(1.50,BH+1.8),.130,.056,-.03)]
    rim=sm((y-BL-.16)/.35) if TK else 1.
    for sg,a_ in((-1,1.),(1,.72)):
        m=(x*sg>-.02); X=x*sg+.10*wob[0]; Y=y+.10*wob[1]
        for a in pull+fall+belt+sweep[0 if sg<0 else 1]: o+=pipe(X,Y,a[:2],a[2],a[3]*a_*1.45,a[4],.38,.40)*m*front*rim
    return o
def unfold(P,F,free):
    """spreads the free points evenly between the fixed ones round them (every point at the mean of its neighbours), which cannot leave a crease"""
    from scipy.sparse import coo_matrix,diags
    from scipy.sparse.linalg import spsolve
    n=len(P); k=F.shape[1]; a=np.r_[tuple(F[:,i] for i in range(k))]; b=np.r_[tuple(F[:,(i+1)%k] for i in range(k))]; A=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),(n,n)).tocsr(); A.data[:]=1; L=(diags(np.asarray(A.sum(1)).ravel())-A).tocsr(); u=np.where(free)[0]; v=np.where(~free)[0]; R=P.copy(); e=1e-6; R[u]=spsolve((L[u][:,u]+e*diags(np.ones(len(u)))).tocsc(),e*P[u]-(L[u][:,v]@P[v])).reshape(len(u),-1); return R
def drape(Q,arm,ylo,bridge,drop,rise,tuck):
    """how a garment stands off a torso. Each level is stretched toward a taut band round it, so cloth spans the hollow of the breastbone and never dips between
    or under the breasts; then it falls from every high point no steeper inward than `drop`, and climbs to the shoulder no steeper than `rise`.
    Q: resting body. Returns a function that sets points on it"""
    from scipy.ndimage import gaussian_filter1d as g1
    from scipy.spatial import ConvexHull
    yt=8.75; dy=.06; NY=int((yt-ylo)/dy)+1; NF=256; t=(arm<.30)&(Q[:,1]>ylo-.1)&(Q[:,1]<yt+.1); q=Q[t]; iy=np.clip(((q[:,1]-ylo)/dy).round().astype(int),0,NY-1); zc=np.array([(q[iy==i,2].max()+q[iy==i,2].min())/2 if (iy==i).sum()>5 else np.nan for i in range(NY)]); ok=~np.isnan(zc); zc=g1(np.interp(np.arange(NY),np.where(ok)[0],zc[ok]),6)
    zq=np.interp(Q[:,1],ylo+dy*np.arange(NY),zc); ph=np.arctan2(Q[:,0],Q[:,2]-zq); rr=np.hypot(Q[:,0],Q[:,2]-zq); jf=np.round((ph/(2*np.pi)+.5)*NF).astype(int)%NF; R=np.full((NY,NF),np.nan); a_,b_=iy,jf[t]
    R0=np.zeros((NY,NF)); C0=np.zeros((NY,NF)); np.maximum.at(R0,(a_,b_),rr[t]); np.add.at(C0,(a_,b_),1); R=np.where(C0>0,R0,np.nan)      # the outer surface counts: under a fold one direction meets two
    from scipy.interpolate import NearestNDInterpolator as NN; I,J=np.where(C0>0); val=R[I,J]; w=NN(np.r_[np.c_[I*1.,J],np.c_[I*1.,J-NF],np.c_[I*1.,J+NF]],np.r_[val,val,val]); gi,gj=np.mgrid[0:NY,0:NF]; R=np.where(C0>0,R,w(gi,gj)); R=g1(g1(R,1.2,axis=1,mode='wrap'),1.0,axis=0,mode='nearest'); th=(np.arange(NF)/NF-.5)*2*np.pi; H=R.copy()
    for i in range(NY):
        p=np.c_[R[i]*np.sin(th),R[i]*np.cos(th)]; h=ConvexHull(p); n=h.equations[:,:2]; d=-h.equations[:,2]; u=np.c_[np.sin(th),np.cos(th)]; c=u@n.T; H[i]=np.where(c>1e-6,d/np.maximum(c,1e-6),9e9).min(1)
    bk=np.clip((ylo+dy*np.arange(NY)-tuck-.05)/.75,0,1)[:,None] if tuck is not None else 1.; r1=R+(H-R)*bridge*bk; rc=r1.copy()      # under a belt the cloth lies flat
    for i in range(NY-2,-1,-1): rc[i]=np.maximum(rc[i],rc[i+1]-drop*dy)
    if tuck is not None: k=np.clip((ylo+dy*np.arange(NY)-tuck)/1.7,0,1); k=(k*k*(3-2*k))[:,None]; rc=r1+(rc-r1)*k
    ru=r1.copy()
    for i in range(1,NY): ru[i]=np.maximum(ru[i],ru[i-1]-(rise if ylo+dy*i>5.6 else (.95 if tuck is not None else .16))*dy)
    rc=np.maximum(rc,ru); rc=np.maximum(g1(g1(rc,3.,axis=1,mode='wrap'),2.6,axis=0,mode='nearest'),R)
    yy=ylo+dy*np.arange(NY); m=(np.exp(-((yy-6.0)/1.15)**4)[:,None]*np.exp(-(th/1.75)**6)[None]); S_=g1(g1(rc,6.5,axis=1,mode='wrap'),5.5,axis=0,mode='nearest'); S_=S_+.75*np.clip(g1(g1(rc-S_,6.5,axis=1,mode='wrap'),5.5,axis=0,mode='nearest'),0,None); rc=rc*(1-m)+S_*m      # taut cloth has one broad curve over the chest
    def onto(P):
        """moves points straight in or out onto the cloth"""
        zq=np.interp(P[:,1],ylo+dy*np.arange(NY),zc); ph=np.arctan2(P[:,0],P[:,2]-zq); rr=np.hypot(P[:,0],P[:,2]-zq); fy=np.clip((P[:,1]-ylo)/dy,0,NY-1.001); i=fy.astype(int); f=fy-i; fj=((ph/(2*np.pi)+.5)*NF)%NF; j=fj.astype(int)%NF; g=fj-np.floor(fj)
        lo=-.34*np.clip((7.0-P[:,1])/.5,0,1)*np.clip((P[:,1]-4.6)/.5,0,1); dr=np.clip((rc[i,j]*(1-g)+rc[i,(j+1)%NF]*g)*(1-f)+(rc[i+1,j]*(1-g)+rc[i+1,(j+1)%NF]*g)*f-rr,lo,1.6)*np.clip((.34-arm)/.22,0,1)*np.clip((P[:,1]-ylo+.1)/.2,0,1)*np.clip((8.0-P[:,1])/.75,0,1)
        return P+np.c_[np.sin(ph)*dr,0*dr,np.cos(ph)*dr]
    return onto
def fine(x,y,z,wob):
    """seams, fly, pockets, inseam pucker: small relief added per pixel"""
    f=z>-.1; X=x+.012*wob[0]; o=np.zeros(x.shape); ln=np.zeros(x.shape); st=np.zeros(x.shape)
    def seam(p,w=.016,h=.030,stitch=None):
        s,t=segs(X,y,p); on=(np.abs(s)<.12)*f; o[...]+=-h*np.exp(-(s/w)**2)*on+h*.55*np.exp(-((np.abs(s)-.035)/.022)**2)*on; ln[...]=np.maximum(ln,np.exp(-(s/(w*.8))**2)*on)
        if stitch: L=sum(np.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(p[:-1],p[1:])); st[...]=np.maximum(st,np.exp(-((s-stitch)/.010)**2)*(np.sin(t*L/.055*np.pi)>-.35)*on)
    seam([(0,3.45),(.012,2.8),(.0,2.0),(0,1.40)])
    a=np.linspace(0,1,12); seam([(-.29,3.45),(-.285,2.45)]+[(-.285+.285*np.sin(q*np.pi/2)**1.4,2.45-.62*q) for q in a[1:]],.010,.014)
    seam([(.92,3.36),(1.04,3.02),(1.34,2.66),(1.80,2.46)],.018,.036,.055); seam([(-.92,3.36),(-1.04,3.02),(-1.34,2.66),(-1.80,2.46)],.018,.036,.055)
    def crease(p,w,h,bow):
        s,t=segs(X,y,curve(p,bow)); on=(np.abs(s)<.16)*f; env=np.sin(np.pi*np.clip(t,0,1)**.7)**.8; o[...]+=on*env*h*(np.exp(-(s/w)**2)-.8*np.exp(-((s-1.5*w)/w)**2))
    for sg,k in((-1,KP[0]),(1,KP[1])):
        kx,ky=k; m=1. if BENT[0 if sg<0 else 1] else .7
        for a,b,w,h,bw in(((.10,2.12),(.78,2.60),.036,.026,-.12),((.09,1.95),(.86,2.36),.038,.028,-.10),((.10,1.78),(.80,2.08),.036,.024,-.08),((.12,1.42),(.80,.35),.028,.022 if m==1 else .008,.06),((.16,1.05),(.88,-.55),.026,.018 if m==1 else .006,.05),
            ((kx-.30,ky+.30),(kx-.74,ky+.66),.026,.018,.14),((kx-.40,ky+.03),(kx-.92,ky-.02),.030,.030,.06),((kx-.34,ky-.24),(kx-.66,ky-.62),.024,.018,-.14),((kx+.36,ky+.12),(kx+.80,ky+.30),.026,.024,-.10),((kx+.36,ky-.18),(kx+.78,ky-.40),.026,.024,.10),((kx-.45,ky-2.0),(kx+.2,ky-2.28),.028,.024,-.12)): crease(((a[0]*sg,a[1]),(b[0]*sg,b[1])),w*1.25,h*m*.62,bw*sg)
    return o,ln,st
KP=((1.61,-2.33),(1.61,-2.33))
