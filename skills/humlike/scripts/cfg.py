"""Everything that makes one character different from another.
A job folder holds character.py with CHARACTER = {...}; it is laid over DEFAULT, so write only what differs."""
import os, copy, math, runpy
# tape measurements in cm: (reference height, wrist, upper arm flexed, forearm, neck, chest, waist, hip, thigh, calf), how deep the muscle is cut, body-shape mix
BUILDS={('male','slim'):((178,16.6,29.5,26.5,36.5,91,74,91,51,35.5),.30,(('average','average',.5),('average','min',.5))),
 ('male','athletic'):((178,17.5,35.5,30.5,39,102,79,96,57,38),.62,(('max','average',.5),('average','average',.5))),
 ('male','heroic'):((185,18.8,42.5,34.0,43.5,121,85.5,98,61.5,41.5),1.0,(('max','average',1.),)),
 ('male','stocky'):((178,18.3,39,32.5,42.5,112,100,104,62,41),.30,(('average','average',.4),('average','max',.6))),
 ('male','heavy'):((178,18.8,39,33,45,124,120,113,65,43),.10,(('average','max',1.),)),
 ('female','slim'):((165,14.7,25.5,23.0,30.5,82,65,89,49,33.5),.14,(('average','average',.5),('average','min',.5))),
 ('female','athletic'):((165,15.4,29.0,25.3,32.5,90,70,95,54.5,36),.34,(('max','average',.5),('average','average',.5))),
 ('female','heroic'):((172,16.0,32.5,27.5,34.5,97,74,99,58,38),.55,(('max','average',1.),)),
 ('female','stocky'):((165,16.0,32.5,27.0,35,101,87,107,62,38.5),.14,(('average','average',.4),('average','max',.6))),
 ('female','heavy'):((165,16.6,37.5,29.5,37.5,118,107,123,70,42),.05,(('average','max',1.),))}
def _lr(n,w): return {f'{n[0]}-left-{n[1]}':w,f'{n[0]}-right-{n[1]}':w}
def _ex(d):
    o={}
    for k,w in d.items(): o.update(_lr(k,w) if isinstance(k,tuple) else {k:w})
    return o
BD,BU,BI,BE,EO,EC,NL=('eyebrows','down'),('eyebrows','up'),('eyebrows','inner-up'),('eyebrows','extern-up'),('eye','opened-up'),('eye','closure'),('nose','dilatation')
EXPRESSIONS=dict(
 fierce=_ex({BD:1.0,BE:.35,EO:.05,'mouth-compression':.75,'mouth-depression':.45,'nose-compression':.7,NL:.6,'neck-platysma':.5}),
 determined=_ex({BD:.65,BE:.2,'mouth-compression':.55,'nose-compression':.25,NL:.2}),
 calm=_ex({BD:.10,'mouth-compression':.12}),
 smile=_ex({BU:.18,EC:.12,'mouth-corner-puller':.85,'mouth-compression':.1}),
 smirk=_ex({BD:.25,BE:.3,'mouth-corner-puller':.45,'mouth-compression':.35}),
 sad=_ex({BI:.85,EC:.18,'mouth-depression':.7}),
 surprised=_ex({BU:.9,EO:.8,'mouth-open':.35}))
FACES=dict(
 strong={'chin/chin-width-incr':.6,'chin/chin-bones-incr':.8,'chin/chin-prominent-incr':.35,'head/head-square':.45,'head/head-fat-decr':.8,'neck/neck-scale-horiz-incr':.4,'neck/neck-scale-depth-incr':.2,'head/head-scale-horiz-incr':.22,'head/head-scale-vert-incr':.18,'head/head-scale-depth-incr':.2},
 lean={'chin/chin-bones-incr':.4,'head/head-oval':.4,'head/head-fat-decr':.8,'cheek/l-cheek-bones-incr':.5,'cheek/r-cheek-bones-incr':.5},
 soft={'head/head-oval':.5,'head/head-fat-decr':.25,'chin/chin-width-decr':.25,'cheek/l-cheek-bones-incr':.3,'cheek/r-cheek-bones-incr':.3},
 round={'head/head-round':.6,'head/head-fat-incr':.45,'cheek/l-cheek-volume-incr':.4,'cheek/r-cheek-volume-incr':.4})
HANDS=dict(      # bends of index..little (knuckle, middle, tip), spreads, thumb turns
 claw=dict(fl=[(-6,40,26),(-12,34,22),(-6,40,26),(0,34,22)],sp=[-12,-3,8,19],th=[[('p',18),('a',-4)],[('a',14)],[('a',34)]]),
 open=dict(fl=[(-3, 8, 6), (-5, 6, 5), (-1, 9, 7), (4, 14, 9)],sp=[-8, -2, 5, 13],th=[[('p', 14), ('a', -4)], [('a', 6)], [('a', 10)]]),
 relaxed=dict(fl=[(-12, 14, 8), (-7, 22, 12), (-2, 28, 14), (3, 31, 15)],sp=[-3, -1, 2, 5],th=[[('p', 12), ('a', 0)], [('a', 8)], [('a', 12)]]),
 rest=dict(fl=[(2,14,10),(3,15,12),(5,17,12),(9,20,14)],sp=[-9,-2,5,12],th=[[('p',16),('a',-2)],[('a',8)],[('a',10)]]),
 fist=dict(fl=[(74, 96, 36), (79, 98, 38), (83, 98, 38), (86, 96, 36)],sp=[3, 0, -2, -5],th=[[('h', 71), ('a', -9), ('p', 84)], [('a', 56), ('p', 9)], [('a', 60), ('p', 8)]]),
 point=dict(fl=[(2, 8, 5), (80, 98, 38), (84, 98, 38), (82, 92, 30)],sp=[0, 0, -2, -5],th=[[('h', 71), ('a', -9), ('p', 84)], [('a', 56), ('p', 9)], [('a', 60), ('p', 8)]]),
 staff=dict(fl=[(60,75,40)]*4,sp=[13,3,-6,-15],th=[[],[],[]]))
# ---- poses. +x is the viewer's right = the character's LEFT; y up; +z toward the viewer; 1 unit = height/19.69. y=-7.38 means "ankle of a foot on the ground"
_down=dict(up=(-.20,-.97,.06),fo=(-.06,-.93,.36),hd=(-.02,-.93,.36),pn=(.95,.0,.25),hand='relaxed'); _downL=dict(up=(.20,-.97,.06),fo=(.06,-.93,.36),hd=(.02,-.93,.36),pn=(-.95,.0,.25),hand='relaxed')
_staffL=dict(up=(.52,-.84,.10),fo=(.22,-.36,.90),hd=(-.05,.20,.98),pn=(-.97,.0,.0),hand='staff')
POSES=dict(
 hero_rock=dict(weight='L',reach=.9985,root=(22,8,3),spine=(-17,-26,-13),neck=(-24,7,18),shift=(.50,0,-.10),legR=dict(ank=(-2.75,-5.05,2.45),yaw=-38),legL=dict(ank=(.80,-7.38,-.45),yaw=20),
   armR=dict(up=(-.87,-.20,.45),fo=(-.10,.93,.35),hd=(-.22,.95,.20),pn=(.30,.10,.95),hand='claw'),armL=_staffL),
 contrapposto=dict(weight='L',reach=.9985,root=(13,6,0),spine=(-15,-14,-5),neck=(-8,5,8),shift=(.35,0,0),legR=dict(ank=(-1.75,-7.38,1.25),yaw=-34),legL=dict(ank=(.66,-7.38,-.25),yaw=14),armR=_down,armL=_downL),
 hands_on_hips=dict(weight='L',reach=.9985,root=(10,5,0),spine=(-12,-12,-9),neck=(-10,5,8),shift=(.25,0,0),legR=dict(ank=(-2.05,-7.38,.75),yaw=-30),legL=dict(ank=(.95,-7.38,-.25),yaw=20),
   armR=dict(up=(-.80,-.56,-.20),fo=(.76,-.58,.30),hd=(.80,-.45,.40),pn=(.40,.20,-.90),hand='relaxed'),armL=dict(up=(.80,-.56,-.20),fo=(-.76,-.58,.30),hd=(-.80,-.45,.40),pn=(-.40,.20,-.90),hand='relaxed')),
 power_wide=dict(weight='both',reach=.985,root=(8,2,2),spine=(-5,-14,-10),neck=(-8,3,12),shift=(0,0,0),legR=dict(ank=(-2.25,-7.38,.55),yaw=-32),legL=dict(ank=(2.05,-7.38,-.45),yaw=30),
   armR=dict(up=(-.50,-.85,-.12),fo=(-.22,-.90,.38),hd=(-.16,-.92,.35),pn=(.90,.0,.42),hand='fist'),armL=dict(up=(.50,-.85,-.12),fo=(.22,-.90,.38),hd=(.16,-.92,.35),pn=(-.90,.0,.42),hand='fist')),
 stride=dict(weight='R',reach=.995,root=(-16,-5,5),spine=(9,30,-2),neck=(-14,-3,2),shift=(-.30,0,.35),legR=dict(ank=(-.55,-7.38,1.35),yaw=-6),legL=dict(ank=(.95,-7.05,-2.35),yaw=10,pitch=24),
   armR=dict(up=(-.30,-.93,-.25),fo=(-.10,-.90,.42),hd=(-.05,-.90,.42),pn=(.92,.0,.35),hand='relaxed'),armL=dict(up=(.24,-.90,.36),fo=(-.05,-.50,.86),hd=(-.10,-.45,.88),pn=(-.92,-.10,.15),hand='relaxed')),
 presenting=dict(weight='R',reach=.9985,root=(-12,-6,0),spine=(14,14,-6),neck=(8,-5,8),shift=(-.35,0,0),legR=dict(ank=(-.66,-7.38,-.25),yaw=-14),legL=dict(ank=(1.75,-7.38,1.20),yaw=32),armR=_down,
   armL=dict(up=(.72,-.62,.32),fo=(.62,.30,.72),hd=(.66,.42,.62),pn=(-.05,.80,.60),hand='open')))
# ---- seated. The seat carries the pelvis: it rolls back (root x is negative), the low back flattens, the chest comes forward again over it. Feet and thighs do the rest
_knee=lambda sd,hand='rest',t=.60,**k:{**dict(at=('thigh',sd,t,.06,1.0),hd=((.10 if sd=='L' else -.10),-.16,.98),pn=(.0,-.98,-.16),hand=hand),**k}
POSES.update(
 seated_upright=dict(root=(12,1,-12),spine=(-4,-12,14),neck=(-8,5,4),shift=(0,0,-1.6),seat=dict(kind='block'),legR=dict(ank=(-1.45,-7.38,2.55),yaw=-16),legL=dict(ank=(1.35,-7.38,2.15),yaw=20),armR=_knee('R'),armL=_knee('L')),
 seated_throne=dict(root=(14,2,-15),spine=(-6,-14,27),neck=(-10,6,-3),shift=(0,0,-1.6),seat=dict(kind='throne'),legR=dict(ank=(-2.35,-7.38,2.95),yaw=-30),legL=dict(ank=(2.00,-7.38,1.35),yaw=28),
   armR=_knee('R','rest',.50,el=(-1.,.15,-.25),hd=(.34,-.12,.93)),armL=_knee('L','rest',.62)),
 seated_lean=dict(root=(8,1,-6),spine=(-3,-8,38),neck=(-6,4,-14),shift=(0,0,-1.6),seat=dict(kind='rock'),legR=dict(ank=(-1.95,-7.38,2.65),yaw=-24),legL=dict(ank=(1.80,-7.38,1.95),yaw=24),
   armR=dict(at=(-.98,-1.35,3.85),el=(-.9,.0,.2),hd=(.22,-.80,.55),pn=(.62,-.30,-.72),hand='relaxed'),armL=dict(at=(1.02,-1.55,3.95),el=(.9,.0,.2),hd=(-.20,-.84,.50),pn=(-.62,-.30,-.72),hand='relaxed')))
# seat: dict(kind='block'|'throne'|'stool'|'rock'|'none', height=share of stature; default is the back of the knee, .245 for men and .238 for women)
DEFAULT=dict(name='Hero', style='oil', sex='male', age=0.0, build='heroic', height_cm=185.,      # age: 0 young adult, 1 elderly
 girths={}, muscle=None, bust=None, leg_lean=None,
 blend=dict(african=.25,asian=.40,caucasian=.35),        # bone structure only; skin colour is in palette
 face='strong', expression='fierce', brow=1.0, lashes=1.0,
 pose='hero_rock',
 costume=dict(top='open_vest',legs='fitted',footwear='boots',belt=True,tucked=True,scarf=False,headband=False,wraps='',gloves=False,cape=False,robe=False,hat=None,staff=False),
 # top: none open_vest closed_vest tshirt long_sleeve | legs: fitted loose shorts | footwear: boots shoes barefoot | robe: False or dict(length,open) | hat: None wide pointed
 hair=dict(style='windswept',length=1.0,wind=(.92,.30,-.20),forelocks=False,strands=34000,color=(.026,.018,.015)),        # style: windswept short crew long curly afro tied bald
 beard=dict(style='stubble',color=None),                 # none stubble short full long
 iris=(.235,.125,.045), ground='rock',                   # rock flat none
 camera=dict(W=3000,H=4200,eye=(1.2,-1.5,26.),at=(.55,2.42,0.),focal=4420),
 palette=dict(skin=(.480,.275,.178),top=(.040,.088,.064),trim=(.33,.255,.155),trousers=(.074,.066,.066),belt=(.115,.055,.030),scarf=(.36,.195,.050),staff=(.20,.125,.070),wraps=(.34,.275,.20),band=(.040,.088,.064),metal=(.13,.135,.14),footwear=(.060,.031,.019),rock=(.105,.094,.086),lips=(.40,.170,.130),gloves=(.055,.035,.025),cape=(.20,.035,.030),robe=(.055,.060,.110),hat=(.060,.045,.035)),
 extras={},                                              # new materials for extras.py: name -> dict(color=(r,g,b), finish='cloth'|'leather'|'metal')
 light=dict(key=(1.00,.83,.60),key_power=2.25,rim=(.46,.70,1.0),rim_power=1.35,exposure=.98),
 background=dict(sky=[(.030,.042,.060),(.050,.066,.085),(.100,.105,.112),(.165,.135,.115),(.120,.095,.085)],glow=(.95,.56,.23),glow_at=(.42,.33),glow_power=1.0,city=False,lightning=None,seed=3))      # lightning: staff hand None
def merge(a,b):
    o=copy.deepcopy(a)
    for k,v in b.items():
        if k in o and isinstance(o[k],dict) and isinstance(v,dict) and k not in('blend','face','expression','pose'): o[k]=merge(o[k],v)
        else: o[k]=copy.deepcopy(v)
    return o
f=os.environ.get('HUMLIKE_CHARACTER','character.py'); USER=runpy.run_path(f)['CHARACTER'] if os.path.exists(f) else {}
bad=[k for k in USER if k not in DEFAULT]
if bad: raise SystemExit(f'character.py: unknown keys {bad}. Known: {sorted(DEFAULT)}')
C=merge(DEFAULT,USER); CO=C['costume']
p=C['pose']; p=dict(base=p) if isinstance(p,str) else dict(p); C['pose']=merge(POSES[p.pop('base','contrapposto')],p)
if os.path.exists('auto.json'):      # corrections and framing worked out by auto.py for this very character
    import json; _a=json.load(open('auto.json')); C['pose']=merge(C['pose'],_a.get('pose',{})); 'camera' in _a and C['camera'].update(_a['camera'])
_en=C['expression'] if isinstance(C['expression'],str) else ''
for k,T in(('face',FACES),('expression',EXPRESSIONS)): C[k]=dict(T[C[k]]) if isinstance(C[k],str) else (dict(T[C[k].pop('base')],**C[k]) if 'base' in C[k] else C[k])
if C['sex']=='female' and _en in('fierce','determined'): C['expression']={k:v*(.55 if _en=='fierce' else .75) for k,v in C['expression'].items()}      # the scowl was drawn for a heavy male jaw; full strength ages a woman's face by decades
fem=C['sex']=='female'; SEAT=C['pose'].get('seat')
if SEAT is not None and 'camera' not in USER: C['camera'].update(eye=(7.0,.2,25.),at=(.35,-1.05,.6),focal=5250)      # a seat shortens the figure: come closer and swing round, so the thighs are not lost in foreshortening
if SEAT is not None and CO['robe']: print('  note: robes only hang from a standing figure so far; this one sits, so the robe is left off'); CO['robe']=False
if fem:
    if 'brow' not in USER: C['brow']=.95
    if 'lashes' not in USER: C['lashes']=1.35
    if 'lips' not in USER.get('palette',{}): k_=min(1.,max(.45,sum(C['palette']['skin'])/.93)); C['palette']['lips']=(.50*k_,.105*k_,.085*k_)
    if 'beard' not in USER: C['beard']['style']='none'
    if 'face' not in USER: C['face']=dict(FACES['soft'])
    if CO['top'] in('none','open_vest'): CO['top']='closed_vest'
if C['age']<0 or C['age']>1: raise SystemExit('age runs from 0 (young adult) to 1 (elderly); this engine models adults only')
B,cut,MIX=BUILDS[(C['sex'],C['build'])]; k=(C['height_cm']/B[0])**.5; hh=C['height_cm']
G0=dict(zip(('wrist girth','upper arm girth','forearm girth','neck girth','chest girth','waist girth','hip girth','thigh girth','calf girth'),[round(q*k,1) for q in B[1:]]))
G0.update({'hand length':round(hh*(.1125 if not fem else .110),1),'upper arm length':round(hh*.1816,1),'forearm length':round(hh*(.149 if not fem else .144),1)}); C['girths']={**G0,**C['girths']}; _g=C['girths']; _hv=C['build']=='heavy'
# a tape cannot tell a circle from an oval, so breadths are set too: army-survey proportions (hips .337 of their girth for men, .346 for women; waist .345, less when a belly pushes forward)
for n_,v_ in (('hip breadth',_g['hip girth']*(.346 if fem else .337)),('waist breadth',_g['waist girth']*(.330 if _hv else .345)),('crotch height',hh*.480),('shin length',hh*.2480)): _g.setdefault(n_,round(v_,1))
_g.setdefault('breadth above the hip joint',round(_g['hip breadth']*(.985 if _hv else (.93 if fem else .955)),1))      # the widest point is the top of the thigh bone, not the hip bone above it
if C['bust'] is None: C['bust']=dict(slim=.40,athletic=.50,heroic=.50,stocky=.60,heavy=.68)[C['build']]      # women: 0 flat, .45 medium, 1 full
if C['muscle'] is None: C['muscle']=cut*(1-.45*C['age'])
if CO['staff']:
    if C['pose']['armL'].get('hand')!='staff': C['pose']['armL']=copy.deepcopy(_staffL)
elif C['pose']['armL'].get('hand')=='staff': C['pose']['armL']['hand']='fist'
if not CO['staff'] and C['background']['lightning']=='staff': C['background']['lightning']='hand'
if C['beard']['color'] is None: C['beard']['color']=tuple(C['hair']['color'])
DRAFT=float(os.environ.get('HUMLIKE_SCALE','1'))
W,H=int(C['camera']['W']*DRAFT)//4*4,int(C['camera']['H']*DRAFT)//4*4; EYE,AT,FOC=C['camera']['eye'],C['camera']['at'],C['camera']['focal']*DRAFT; DIST=math.dist(EYE,AT); S=FOC/DIST/170.      # S: size on the canvas, so blurs and hairs scale with how close the camera is
DATA=os.environ.get('HUMLIKE_DATA',os.path.expanduser('~/.cache/humlike/makehuman'))+'/makehuman/data/'
SKIN,TOP,TROU,BELT,SCAR,HAIR,STAF,WRAP,BAND,EYE_,TRIM,METL,NAIL,BOOT,ROCK,CAPE,ROBE,HAT,GLOVE=range(1,20)
EX={n:20+i for i,n in enumerate(C['extras'])}; fin=lambda f:[EX[n] for n,d in C['extras'].items() if d.get('finish','cloth')==f]
CLOTHS=[TOP,TROU,SCAR,WRAP,BAND,CAPE,ROBE]+fin('cloth'); LEATHERS=[BOOT,BELT,HAT,GLOVE]+fin('leather'); METALS=[METL]+fin('metal')
def peak(x):      # swept-back hair shows its hairline: a slight peak in the middle, drawn back at the temples
    if C['hair']['style']!='swept': return x*0
    import numpy as np; a=np.abs(x); return -.075*np.exp(-(a/.20)**2)+.105*np.exp(-((a-.60)/.20)**2)
def arm(sd):
    a=copy.deepcopy(C['pose']['arm'+sd]); n_=a.pop('hand','relaxed'); h=copy.deepcopy(HANDS[n_])
    if sd=='L': h['sp']=[-q for q in h['sp']]; h['th']=[[(k,-v) for k,v in j] for j in h['th']]      # presets are written for the right hand; a left hand is its mirror image
    return {**h,**a}
