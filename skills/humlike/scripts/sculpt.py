"""Hand-placed muscle definition on the resting body: soft pads and grooves in anatomical positions."""
import numpy as np, math
from mh import normals
from cfg import C, fem
def seg(Q,pts):
    d=np.full(len(Q),9e9); T=np.zeros(len(Q)); L=0; tot=sum(np.linalg.norm(np.subtract(b,a)) for a,b in zip(pts[:-1],pts[1:]))
    for a,b in zip(pts[:-1],pts[1:]):
        a=np.array(a,float);b=np.array(b,float); u=b-a; l=np.linalg.norm(u)+1e-9; t=np.clip((Q-a)@u/l**2,0,1); e=np.linalg.norm(Q-a-t[:,None]*u,axis=1); m=e<d; d[m]=e[m]; T[m]=((L+t*l)/tot)[m]; L+=l
    return d,T
sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
def displace(V,F,r,VA,ra):
    """V,r: reference body, where the anatomy is mapped. VA,ra: the body that receives it"""
    N=normals(V,F); D=np.zeros(len(V)); xy=V[:,:2]; x,y,z=V.T
    front=sm((N[:,2]+.05)/.35)*(y>1.2)*(y<8.6)*(np.abs(x)<2.75)
    def pad(pts,w,h,mask=front,Q=xy,taper=True,p=2):
        d,t=seg(Q,pts); k=np.clip(1-(d/w)**2,0,1)**(1.0 if p==2 else p); e=np.sin(np.pi*np.clip(t,.0,1))**.5*.75+.25 if taper else 1; return h*k*e*mask
    def groove(pts,w,h,mask=front,Q=xy): d,t=seg(Q,pts); return -h*np.exp(-(d/w)**2)*(np.sin(np.pi*np.clip(t,.02,.98))**.35)*mask
    M=np.zeros(len(V))
    for s in(-1,1):
        f=lambda *p:[(a*s,b) for a,b in p]
        for y0,y1,xo,h in((5.94,5.58,.60,.070),(5.53,4.98,.64,.085),(4.90,4.33,.60,.08)):      # upper three pairs follow the ribs outward
            cx=.36; yc=(y0+y1)/2; q=np.maximum(np.abs((x*s-cx)/(xo-.05)*2)**1,0); u=np.abs(x*s-cx)/((xo-.07)/2+.03); v=np.abs(y-yc-.10*(cx-x*s))/((y0-y1)/2+.03)
            M+=h*np.clip(1-u**2.5,0,1)**.8*np.clip(1-v**2.4,0,1)**.8*front
        M+=pad(f((.33,4.15),(.30,3.3),(.16,2.35)),.33,.055)
        for yy,sl,sh_ in((5.565,.13,.03),(4.945,.11,-.045),(4.27,.07,.02)): yy=yy+sh_*s; D+=groove(f((.07,yy-.02),(.34,yy+.035),(.52,yy+.01),(.70,yy-sl)),.075,.052)
        D+=groove(f((.70,6.15),(.76,5.3),(.72,4.4),(.62,3.4),(.40,2.5)),.075,.042)                    # linea semilunaris
        D+=groove(f((.05,6.02),(.42,5.86),(.95,5.52),(1.32,5.0),(1.45,4.55)),.10,.055)                # ribcage arch
        for i in range(4):                                                                            # serratus, interlocking with the oblique
            D+=pad(f((2.18-.12*i,6.12-.41*i),(1.74-.10*i,5.86-.41*i),(1.30-.04*i,5.66-.41*i)),.150,.080)
        D+=pad(f((1.42,4.35),(1.40,3.75),(1.30,3.25)),.42,.075); D+=groove(f((1.62,3.35),(1.15,2.95),(.62,2.25),(.38,1.85)),.09,.075)   # flank pad over the hip bone, 'V'
        # the chest muscle: a flat fan, thickest low and outside, thin at collarbone and breastbone. Its lower edge is nearly level with the bottom of the
        # breastbone, 4 cm under the nipple, a little lower outside, then it turns a corner and climbs to the armpit. The gap at the breastbone widens downward
        X_=x*s; yl=np.interp(X_,[0,.25,1.1,1.75,2.2,2.6],[6.10,6.06,6.02,6.14,6.46,6.94]); xl=np.interp(y,[6.0,6.15,6.5,6.95,7.4,8.0],[1.45,1.85,2.18,2.42,2.55,2.6]); xm=.05+.10*np.clip((6.95-y)/.85,0,1)
        M+=.205*sm((y-yl)/.26)*(1-.72*sm((y-6.45)/1.25))*sm((X_-xm)/.30)*sm((xl-X_)/.46)*(.88+.12*sm((X_-.45)/1.0))*front*(not fem)
        D+=groove(f((.26,6.04),(1.1,5.95),(1.72,6.05),(2.12,6.36)),.085,.036)
        D+=groove(f((.12,7.45),(.9,7.28),(1.9,7.12)),.08,.022)                                       # clavicular / sternal split of the chest
        D+=pad(f((.22,7.72),(1.0,7.88),(1.95,8.02)),.10,.045)                                       # collarbone
        D+=groove(f((1.35,7.72),(1.78,7.30),(2.15,6.80)),.09,.055)                                   # deltoid lies over the chest here
    if fem: up_=np.clip((y-5.9)/.5,0,1); D*=1-up_; M*=.8       # chest relief above is male; leave hers to the body itself
    D+=M; D+=groove([(0,7.5),(0,6.7),(0,6.1)],.075,.035); D+=groove([(0,5.95),(0,5.2),(0,4.3)],.06,.026); D+=groove([(0,3.9),(0,2.6)],.05,.015)
    # limbs: work in (distance along bone, angle round it)
    for s,sd in((-1,'R'),(1,'L')):
        def limb(a,b,ref):
            u=b-a; l=np.linalg.norm(u); u=u/l; q=V-a; t=q@u/l; e=q-np.outer(q@u,u); fr=ref-u*(ref@u); fr/=np.linalg.norm(fr); ot=np.cross(u,fr); ang=np.degrees(np.arctan2(e@ot,e@fr))*s*-1; rr=np.linalg.norm(e,axis=1); return t,ang,rr,l
        def add(t,ang,rr,l,c0,c1,wd,h,mask):      # c=(t,angle)
            aa=c0[1]+(c1[1]-c0[1])*np.clip((t-c0[0])/(c1[0]-c0[0]),0,1); da=(ang-aa+180)%360-180; arc=np.radians(da)*.42; tt=np.clip((t-c0[0])/(c1[0]-c0[0]),0,1); over=(t-(c0[0]+(c1[0]-c0[0])*tt))*l
            d=np.hypot(arc,over)/wd
            if h>0: return h*np.clip(1-d**2,0,1)*(np.sin(np.pi*tt)**.5*.7+.3)*mask
            return h*np.exp(-d**2)*(np.sin(np.pi*np.clip(tt,.02,.98))**.4)*mask
        A,B,C_=r.head['upperarm01.'+sd],r.head['lowerarm01.'+sd],r.head['wrist.'+sd]
        t,ang,rr,l=limb(A,B,np.array([0,0,1.])); mk=(rr<1.05)*(t>-.35)*(t<1.12)*(np.abs(x)>2.2)
        # angle 0 = front (biceps), +90 = outer side, 180 = back.  Flexed (raised) arm: belly shortens, rises and peaks past half-way, nearer the elbow
        fx=1. if s<0 else .45
        D+=add(t,ang,rr,l,(.34,6),(.90,-2),.36,.10+.13*fx,mk); D+=add(t,ang,rr,l,(.52,4),(.82,0),.25,.03+.13*fx,mk)      # two-headed belly, then its peak
        D+=add(t,ang,rr,l,(.46,2),(.80,-3),.040,-.022*fx,mk)                                                            # split between the heads
        D+=add(t,ang,rr,l,(.92,4),(1.04,6),.10,-.05*fx,mk)                                                                 # tendon hollow before the elbow
        D+=add(t,ang,rr,l,(.40,58),(.97,48),.075,-.085-.03*fx,mk); D+=add(t,ang,rr,l,(.36,-58),(.97,-50),.080,-.085-.03*fx,mk)
        D+=add(t,ang,rr,l,(.46,84),(.95,72),.185,.060,mk); D+=add(t,ang,rr,l,(.50,108),(.95,100),.065,-.060,mk)          # brachialis, wedged between biceps and triceps
        D+=add(t,ang,rr,l,(.22,142),(.62,138),.28,.15,mk); D+=add(t,ang,rr,l,(.20,-140),(.80,-132),.30,.17,mk)          # lateral head high, long head lower and fuller
        D+=add(t,ang,rr,l,(.42,-172),(.92,178),.11,-.060,mk); D+=add(t,ang,rr,l,(.30,-88),(.90,-90),.07,-.050,mk)         # flat tendon plate; inner-arm furrow
        D+=add(t,ang,rr,l,(-.08,42),(.40,80),.07,-.055,mk); D+=add(t,ang,rr,l,(-.08,128),(.40,96),.07,-.050,mk)
        D+=add(t,ang,rr,l,(-.12,84),(.44,88),.46,(.24 if s<0 else .16),mk); D+=add(t,ang,rr,l,(.24,136),(.47,90),.075,-.085,mk); D+=add(t,ang,rr,l,(.22,28),(.47,84),.075,-.085,mk)  # deltoid: a wedge driven between the two
        t,ang,rr,l=limb(B,C_,np.array([0,1.,0])); mk=(rr<.95)*(t>-.12)*(t<1.0)*(np.abs(x)>3.6)
        for a0,a1,w,h in((-60,-35,.25,.12),(0,0,.17,.070),(55,30,.18,.070),(120,110,.22,.085),(180,175,.18,.06)): D+=add(t,ang,rr,l,(.04,a0),(.62,a1),w,h,mk)
        for a0,a1 in((-28,-16),(28,15),(88,70),(150,140),(-105,-90)): D+=add(t,ang,rr,l,(.08,a0),(.75,a1),.055,-.055,mk)
        # ---- leg. angle 0 = front, + = outer side, - = inner side. Rhythm: outer thigh high, inner thigh low, outer calf high, inner calf low
        def leg(t,ang,l,c0,c1,wd,h,mask,R,sq=False,e=.5):
            aa=c0[1]+(c1[1]-c0[1])*np.clip((t-c0[0])/(c1[0]-c0[0]),0,1); da=(ang-aa+180)%360-180; arc=np.radians(da)*R; tt=np.clip((t-c0[0])/(c1[0]-c0[0]),0,1); over=(t-(c0[0]+(c1[0]-c0[0])*tt))*l; d=np.hypot(arc,over)/wd
            if sq: return h*np.clip(1.35*(1-d**4),0,1)*mask
            return h*np.clip(1-d**2,0,1)*(np.sin(np.pi*tt)**e*.75+.25)*mask if h>0 else h*np.exp(-d**2)*(np.sin(np.pi*np.clip(tt,.02,.98))**.4)*mask
        b=1. if s<0 else .72                                                    # the bent leg is flexed harder
        A,B=r.head0['upperleg01.'+sd],r.head['lowerleg01.'+sd]; t,ang,rr,l=limb(A,B,np.array([0,0,1.])); mk=(rr<1.7)*(t>.03)*(t<1.16)*(y<2.45)*(x*s>.02); q=lambda c0,c1,w,h,R=.70,**k:leg(t,ang,l,c0,c1,w,h,mk,R,**k)
        D+=q((.10,14),(.80,2),.30,.10)                                          # rectus femoris: a long straight bulge from hip to kneecap
        D+=q((.16,66),(.80,46),.40,.17*b+.02); D+=q((.34,62),(.72,52),.24,.06)  # vastus lateralis: high, long, ends well above the knee
        D+=q((.56,-62),(.93,-40),.30,.20*b+.03); D+=q((.74,-52),(.93,-40),.20,.08)   # vastus medialis: the teardrop, low, pressing on the knee
        D+=q((.12,-70),(.56,-92),.42,.08)                                       # adductors
        D+=q((.26,34),(.84,24),.075,-.075); D+=q((.40,-26),(.90,-18),.075,-.070) # the two valleys beside rectus femoris
        D+=q((.03,8),(.60,-74),.080,-.075); D+=q((.55,-76),(.98,-82),.070,-.060)  # sartorius, a long S from hip bone to inner knee
        D+=q((.18,98),(.98,84),.085,-.080)                                      # hollow in front of the hamstrings under the outer band
        D+=q((.24,150),(.86,125),.40,.10); D+=q((.24,-150),(.86,-135),.40,.10)   # hamstrings
        # knee: a box. kneecap plate, tendon above and below, hollows at the corners, inner side fuller
        D+=q((.90,0),(.93,0),.17,-.055,.55); D+=q((.985,0),(1.03,0),.185,.125*b+.02,.52,sq=True); D+=q((1.075,0),(1.085,0),.12,-.035,.5)
        D+=q((.95,-62),(1.04,-60),.24,.085,.52); D+=q((.96,58),(1.03,58),.20,.050,.52); D+=q((.97,-34),(1.07,-30),.060,-.055,.5); D+=q((.97,34),(1.07,30),.060,-.055,.5)
        A,B=B,r.head['foot.'+sd]; t,ang,rr,l=limb(A,B,np.array([0,0,1.])); mk=(rr<1.15)*(t>-.03)*(t<1.0)*(y<-2.1)*(x*s>.02)
        D+=q((.085,2),(.13,2),.11,.080,.45); D+=q((.13,-2),(.86,-6),.055,.075,.42); D+=q((.16,-32),(.80,-30),.16,-.045,.42)     # tuberosity, the sharp shin, its flat inner face
        D+=q((.10,30),(.62,16),.15,.085,.45); D+=q((.12,78),(.66,70),.16,.050,.48); D+=q((.14,52),(.62,46),.055,-.045,.45)
        D+=q((.06,128),(.44,120),.34,.150,.55); D+=q((.10,-122),(.60,-112),.38,.190,.55); D+=q((.46,96),(.80,100),.18,.055,.42); D+=q((.60,-94),(.86,-100),.17,.050,.42)   # calf: outer head high, inner head lower and fuller
        D+=q((.14,-66),(.62,-60),.070,-.060,.48); D+=q((.72,140),(.95,140),.10,-.05,.35); D+=q((.72,-140),(.95,-140),.10,-.05,.35)
    E=np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2); n=np.zeros(len(V)); np.add.at(n,E.ravel(),1)
    lim_=(np.abs(x)>2.5)|(y<1.9)
    for it_ in range(6): S=np.zeros(len(V)); np.add.at(S,E[:,0],D[E[:,1]]); np.add.at(S,E[:,1],D[E[:,0]]); D=np.where(lim_&(it_>=4),D,.5*D+.5*S/np.maximum(n,1))
    PA=VA+normals(VA,F)*(D*.92*C['muscle'])[:,None]
    # bring thighs and calves back to an athlete's tape: shrink each cross-section toward the bone and keep the relief
    segs=[]
    for s,sd in((-1,'R'),(1,'L')):
        for n0,n1,tk,gk in(('upperleg01.','lowerleg01.',(-.15,.04,.16,.27,.40,.55,.70,.85,.97,1.1),(1,.985,.945,.895,.845,.820,.840,.925,.985,1)),('lowerleg01.','foot.',(-.1,.05,.16,.30,.45,.65,.85,1.),(1,.99,.93,.885,.90,.96,1,1))):
            a,b=r.head0[n0+sd],r.head[n1+sd]; u=b-a; l=np.linalg.norm(u); u=u/l; q=V-a; t=q@u/l; e=q-np.outer(q@u,u); m=(x*s>0)&(t>-.15)&(t<1.1)&(np.linalg.norm(e,axis=1)<2.0)&(y<3.0)&((t<=1.)|(a[1]>0)); g=(1-np.interp(t,tk,gk))*np.clip(np.abs(x)/.35,0,1)
            aa,ab=ra.head0[n0+sd],ra.head[n1+sd]; ua=ab-aa; ua/=np.linalg.norm(ua); segs.append((m,g,aa,ua,ab))
    def lean(k):
        P=PA.copy()
        for m,g,a,u,b in segs: q=P-a; e=q-np.outer(q@u,u); P[m]-=e[m]*(k*g[m])[:,None]
        return P
    from scipy.spatial import ConvexHull
    def mid(P):
        a,b=ra.head0['upperleg01.L'],ra.head['lowerleg01.L']; ax=(b-a)/np.linalg.norm(b-a); p=a+(b-a)*.40; E_=np.concatenate([F[:,[i,(i+1)%4]] for i in range(4)]); d=(P-p)@ax; k=(d[E_[:,0]]*d[E_[:,1]]<0)&(x[E_[:,0]]>.03); i,j=E_[k].T; Q=P[i]+(P[j]-P[i])*(d[i]/(d[i]-d[j]))[:,None]-p; Q=Q[np.linalg.norm(Q,axis=1)<1.8]; u=np.cross(ax,[.1,.1,1.]); u/=np.linalg.norm(u); w=np.cross(ax,u); return ConvexHull(np.stack([Q@u,Q@w],1)).area*C['height_cm']/19.69
    goal=mid(VA)*(1-.058*C['muscle']); k=C['leg_lean']
    if k is None:
        k0,k1=0.,1.; m0,m1=mid(lean(k0)),mid(lean(k1)); k=float(np.clip((m0-goal)/max(m0-m1,1e-6),0,1.25))
    P=lean(k); displace.report=f'mid-thigh {mid(P):.1f} cm'
    return P
