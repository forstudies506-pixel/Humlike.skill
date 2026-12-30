"""Build the actual body, and beside it one fixed reference body. Both share the same mesh, so every landmark
(muscles, hems, lips, hairline) is placed once on the reference and lands correctly on any sex, age or build."""
from mh import *
import sys, pickle
from cfg import C, MIX, fem, merge, FACES, EXPRESSIONS
HERE=os.path.dirname(os.path.abspath(__file__)); V0,F,G=load_obj(); USED=None
SUF={'hip/hip-trans':('hip/hip-trans-up','hip/hip-trans-down')}
_u0=np.unique(F[G=='body']); _r0=Rig(); _W0=_r0.matrix(len(V0)); _torso=1-np.clip(sum(_W0[:,_r0.ix[n]] for n in _r0.ix if n[:8] in('upperarm','lowerarm') or n[:5] in('wrist','finge','metac'))*4,0,1)
def oval(V,wx,wz,hx,hz,cx=0):
    """cross-section shape. A real waist and pelvis are ovals, wider than deep; a tape measure alone cannot tell an oval from a circle"""
    lo,hi=V[_u0,1].min(),V[_u0,1].max(); h=(V[:,1]-lo)/(hi-lo); V=V.copy(); zc=np.median(V[_u0][(np.abs(h[_u0]-.6)<.03)&(_torso[_u0]>.9)][:,2])
    for c,s,a,b in((.625,.050,wx,wz),(.498,.040,hx,hz),(.563,.026,cx,0)): g=np.exp(-((h-c)/s)**2)*_torso; V[:,0]*=1+.1*a*g; V[:,2]+=.1*b*g*(V[:,2]-zc)
    return V
def hipjoint(r):
    """the body model carries its hip joints 7 cm too high and too far apart, so thighs swing from the belt. Put them where real ones are:
    level with the great trochanter (.512 of height) and .098 of height apart. The old position stays in head0 for the muscle map."""
    r.head0=dict(r.head)
    for s,k in(('L',1),('R',-1)): r.head['upperleg01.'+s]=np.array([k*.049*19.69*(1.03 if fem and r is not rc else 1.),.514*19.69-8.196,r.head['upperleg01.'+s][2]+.03])
_eL,_eR=np.unique(F[G=='helper-l-eye']),np.unique(F[G=='helper-r-eye'])
def eyefit(V,m,T):
    """the plain model's eyes are a third too small and too close together (13% of the face, iris 58% of the opening). Real faces, and every poster
    painter, sit near 19-20%, iris 43%, pupils .43 of the face apart; women's skulls also come out a tenth too wide"""
    def meas(): c=V[_eL].mean(0); q=V[_u0]; f=np.ptp(q[(np.abs(q[:,1]-c[1])<.10)&(q[:,2]>c[2]-.7)][:,0]); t=q[:,1].max(); return c[0]*2/f,f
    if not m: T('head/head-scale-horiz-decr',.55)
    for s in 'lr':
        for n,w in (('scale-incr',1.6 if not m else 1.15),('push1-out',1.3 if not m else 1.05),('push2-out',1.3 if not m else 1.05),('height1-incr',-.14 if not m else .06),('height2-incr',-.10 if not m else .10),('height3-incr',-.04 if not m else .06)): T(f'eyes/{s}-eye-{n}',w)
    a,_=meas(); g=((0.395 if not m else 0.4)-a)
    for s in 'lr': T(f'eyes/{s}-eye-trans-'+('out' if g>0 else 'in'),min(abs(g)/.052,1.8))
    for i_ in(_eL,_eR):      # eyeball and lids together, a little larger, fading into the socket
        c=V[i_].mean(0); d=V-c; V+=d*((.13 if not m else .06)*np.exp(-(np.linalg.norm(d,axis=1)/.40)**4))[:,None]
REF=False      # the reference body keeps its first shape, because every landmark is placed on it
def make(sex,age,mix,blend,face,expr,relief,weights,tall):
    V=V0.copy(); T=lambda n,w: target(V,n,w) if abs(w)>1e-6 and os.path.exists(R+'targets/'+n+'.target') else (None if abs(w)<=1e-6 else sys.exit(f'no body control called {n}'))
    for a,wa in(('young',1-age),('old',age)):
        if wa<=0: continue
        for e,w in blend.items(): T(f'macrodetails/{e}-{sex}-{a}',w*wa)
        for mu,we,w in mix: T(f'macrodetails/universal-{sex}-{a}-{mu}muscle-{we}weight',w*wa); T(f'macrodetails/proportions/{sex}-{a}-{mu}muscle-{we}weight-idealproportions',.9*w*wa); T(f'macrodetails/height/{sex}-{a}-{mu}muscle-{we}weight-maxheight',tall*w*wa)
    q=relief; m=sex=='male'
    for n,w in(('torso/torso-vshape-incr',(.34 if m else .10)*q),('torso/torso-muscle-pectoral-incr',(.75 if REF else .40)*q*m),('torso/torso-muscle-dorsi-incr',.6*q),('stomach/stomach-tone-incr',min(1,q*1.6)),('stomach/stomach-tone-decr',max(0,.9-q*4) if any(w_=='max' for _,w_,_ in mix) else 0)): T(n,w)
    for s in 'lr':
        for n,w in(('upperarm-muscle-incr',.9*q),('lowerarm-muscle-incr',1.0*q),('upperarm-shoulder-muscle-incr',(.8 if m else .35)*q),('upperleg-muscle-incr',.8*q),('lowerleg-muscle-incr',.6*q),('upperarm-fat-decr',.4*q),('lowerarm-fat-decr',.3*q),('hand-fingers-diameter-incr',.75*q if m else 0),('hand-fingers-distance-decr',.7 if s=='l' else .15)): T(f'armslegs/{s}-{n}',w)
    TT=lambda n,w: T((SUF[n][0] if w>=0 else SUF[n][1]) if n in SUF else n+('-incr' if w>=0 else '-decr'),abs(w))
    for n,w in weights.items():
        if n.startswith('oval/'): continue
        if n=='hand': [TT(f'armslegs/{s}-hand-scale',w) for s in 'lr']
        else: TT(n,w)
    for n,w in face.items(): T(n,w)
    if age>0: T('head/head-age-incr',.6*age)
    for n,w in expr.items(): T('expression/units/caucasian/'+n,w)
    eyefit(V,m,T)
    return oval(V,weights.get('oval/waist-breadth',0),weights.get('oval/waist-depth',0),weights.get('oval/hip-breadth',0),weights.get('oval/hip-depth',0),weights.get('oval/crest-breadth',0))
def chestfit(V,sex,age,bust,girth_cm,cm):
    """The plain model spreads a woman's bust 21-24 cm apart and lets it hang low and short, which reads as sagging. Scans put the two points 16.7 cm apart in a
    bra (18.4 without), near .725 of height, with a fuller lower half (45:55) and a straight slope above. Clothed women are drawn supported; age lowers it a little.
    Men: points .23 of the chest girth apart."""
    V=V.copy(); u=19.69/cm; D=lambda n:(lambda E:(target(E,'breast/'+n,1.),E)[1])(np.zeros_like(V)); P_=D('breast-point-incr'); m_=np.zeros(len(V)); m_[_u0]=np.linalg.norm(P_[_u0],axis=1); nl=int(np.argmax(m_*(V[:,0]>0))); nr=int(np.argmax(m_*(V[:,0]<0)))
    ap=lambda V:V[nl,0]-V[nr,0]
    if sex=='female':
        f=float(np.clip(.9-1.1*age,-.4,.9)); fm='max' if f>0 else 'min'; cup=np.clip((bust-.3)/.7,0,1); sml=np.clip((.3-bust)/.3,0,1); b_='female-young-averagemuscle-averageweight-'
        V+=(1-cup)*abs(f)*D(f'{b_}averagecup-{fm}firmness')+cup*((1-abs(f))*D(b_+'maxcup-averagefirmness')+abs(f)*D(f'{b_}maxcup-{fm}firmness'))+.8*sml*D(b_+'mincup-averagefirmness')+.30*D('breast-volume-vert-down')+.55*D('breast-point-decr')
        goal=.190*girth_cm*u; hy=(.727-.014*age-.006*max(0,bust-.5)*2)*19.69-8.196
        for n0,n1,get,g in(('breast-trans-up','breast-trans-down',lambda V:(V[nl,1]+V[nr,1])/2,hy),('breast-dist-incr','breast-dist-decr',ap,goal)):
            d=g-get(V); E=D(n0 if d>0 else n1); k=get(V+E)-get(V); V+=E*float(np.clip(d/k if abs(k)>1e-6 else 0,0,1.6))
    else:
        d=.224*girth_cm*u-ap(V); E=D('breast-dist-incr' if d>0 else 'breast-dist-decr'); k=ap(V+E)-ap(V); V+=E*float(np.clip(d/k,0,.30))
    return V
def norm(V):      # everyone is built 19.69 units tall with the soles at -8.196, so poses, cameras and ground fit any height
    u=np.unique(F[G=='body']); k=19.69/(V[u,1].max()-V[u,1].min()); V=V*k; V[:,1]+=-8.196-V[u,1].min(); return V
REF=True; VC=norm(make('male',0,(('max','average',1.),),dict(african=.25,asian=.40,caucasian=.35),FACES['strong'],EXPRESSIONS['fierce'],1.0,json.load(open(HERE+'/canon_weights.json')),.35)); rc=Rig(); rc.fit(VC); hipjoint(rc); REF=False
WT=json.load(open('weights.json')) if os.path.exists('weights.json') and not os.environ.get('NOTUNE') else {}
V=make(C['sex'],C['age'],MIX,C['blend'],C['face'],C['expression'],C['muscle'],WT,.35 if C['build']=='heroic' else .1); V=V if os.environ.get('NOTUNE') else norm(V); V=chestfit(V,C['sex'],C['age'],C['bust'],C['girths']['chest girth'],C['height_cm']); r=Rig(); r.fit(V); (None if os.environ.get('NOTUNE') else hipjoint(r)); CM=C['height_cm']/19.69
