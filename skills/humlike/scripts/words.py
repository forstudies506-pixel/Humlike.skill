"""Plain words in, character sheet out. One short line describes a whole figure; anything not understood is handed back."""
import re,ast,copy
STYLES='oil ink comic strip flat nouveau cover film marble'.split()
SYN={'painting':'oil','realistic':'oil','statue':'marble','sculpture':'marble','manga':'ink','newspaper':'strip','screenprint':'flat','movie':'film','cinematic':'film','magazine':'cover'}
COL=dict(black=(.020,.020,.024),charcoal=(.045,.046,.052),grey=(.17,.17,.18),gray=(.17,.17,.18),silver=(.36,.37,.39),white=(.56,.55,.52),cream=(.52,.45,.33),beige=(.42,.33,.22),brown=(.105,.058,.030),leather=(.10,.052,.028),tan=(.30,.19,.10),
 red=(.30,.028,.024),crimson=(.24,.015,.025),maroon=(.10,.012,.016),orange=(.50,.16,.030),rust=(.24,.075,.028),copper=(.42,.17,.07),gold=(.50,.315,.09),yellow=(.60,.42,.06),mustard=(.38,.24,.035),green=(.040,.150,.060),olive=(.11,.12,.045),forest=(.022,.070,.035),
 teal=(.020,.130,.130),turquoise=(.05,.34,.33),blue=(.030,.090,.260),navy=(.012,.019,.046),sky=(.20,.38,.60),indigo=(.030,.028,.130),purple=(.095,.028,.150),violet=(.17,.07,.32),pink=(.55,.20,.25),magenta=(.35,.03,.18))
SKIN=dict(pale=(.60,.40,.31),fair=(.55,.35,.26),light=(.52,.33,.23),medium=(.46,.27,.18),olive=(.42,.26,.16),tan=(.38,.22,.14),bronze=(.34,.19,.115),brown=(.27,.145,.085),dark=(.185,.090,.055),deep=(.13,.065,.042),black=(.13,.065,.042))
HAIR=dict(black=(.018,.014,.013),brown=(.085,.048,.028),chestnut=(.11,.050,.026),auburn=(.16,.055,.025),red=(.30,.085,.025),ginger=(.34,.11,.030),copper=(.34,.11,.030),blonde=(.33,.205,.090),blond=(.33,.205,.090),grey=(.17,.166,.16),gray=(.17,.166,.16),silver=(.42,.41,.40),white=(.60,.59,.57))
EYES=dict(blue=(.075,.200,.360),green=(.030,.165,.068),brown=(.10,.050,.025),dark=(.045,.025,.016),hazel=(.19,.115,.035),grey=(.17,.21,.24),gray=(.17,.21,.24),amber=(.30,.150,.035),gold=(.36,.21,.045),violet=(.16,.09,.30))
BUILD={'slim':'slim','thin':'slim','skinny':'slim','slender':'slim','athletic':'athletic','fit':'athletic','heroic':'heroic','muscular':'heroic','stocky':'stocky','broad':'stocky','heavy':'heavy','fat':'heavy','big':'heavy','plump':'heavy'}
MOOD={'fierce':'fierce','angry':'fierce','determined':'determined','serious':'determined','brave':'determined','stern':'determined','calm':'calm','kind':'smile','smile':'smile','smiling':'smile','happy':'smile','smirk':'smirk','smirking':'smirk','sly':'smirk','sad':'sad','surprised':'surprised'}
POSE={'standing':'contrapposto','relaxed':'contrapposto','contrapposto':'contrapposto','hero_rock':'hero_rock','hero':'hero_rock','hands_on_hips':'hands_on_hips','power_wide':'power_wide','stride':'stride','striding':'stride','walking':'stride','presenting':'presenting','gesturing':'presenting',
 'sitting':'seated_upright','seated':'seated_upright','seated_upright':'seated_upright','seated_throne':'seated_throne','throne':'seated_throne','seated_lean':'seated_lean','brooding':'seated_lean'}
HSTY={'windswept':'windswept','short':'short','crew':'crew','buzzed':'crew','cropped':'crew','long':'long','curly':'curly','afro':'afro','tied':'tied','ponytail':'tied','bun':'tied','swept':'swept','slicked':'swept','slender':'swept','thin':'swept','bald':'bald'}
TOPS=dict(shirt='long_sleeve',tunic='long_sleeve',top='long_sleeve',sweater='long_sleeve',jumper='long_sleeve',hoodie='long_sleeve',jacket='long_sleeve',coat='long_sleeve',blouse='long_sleeve',tshirt='tshirt',tee='tshirt',vest='closed_vest',waistcoat='closed_vest')
LEGS=dict(trousers='fitted',pants='fitted',jeans='fitted',leggings='fitted',breeches='fitted',shorts='shorts')
SKY=dict(      # sky from top to horizon, glow, key light, rim light
 storm=dict(),
 sunset=dict(background=dict(sky=[(.045,.040,.085),(.120,.070,.110),(.300,.130,.095),(.520,.240,.090),(.300,.140,.080)],glow=(1.,.52,.18),glow_power=1.25),light=dict(key=(1.,.74,.46),rim=(.95,.52,.32))),
 dawn=dict(background=dict(sky=[(.090,.140,.270),(.210,.230,.350),(.460,.330,.310),(.720,.440,.280),(.420,.290,.220)],glow=(1.,.78,.55)),light=dict(key=(1.,.86,.70),rim=(.62,.74,1.))),
 day=dict(background=dict(sky=[(.090,.200,.400),(.160,.290,.480),(.280,.400,.540),(.460,.520,.560),(.330,.350,.340)],glow=(1.,.95,.82),glow_power=.7,seed=9),light=dict(key=(1.,.93,.80),key_power=2.35,rim=(.60,.76,1.))),
 night=dict(background=dict(sky=[(.008,.014,.034),(.014,.024,.052),(.026,.042,.080),(.044,.062,.100),(.034,.042,.060)],glow=(.55,.68,.95),glow_power=.65,seed=6),light=dict(key=(.86,.90,1.),key_power=1.95,rim=(.40,.62,1.),rim_power=1.7)),
 fire=dict(background=dict(sky=[(.030,.016,.016),(.070,.028,.020),(.170,.055,.024),(.380,.130,.034),(.260,.085,.030)],glow=(1.,.42,.10),glow_power=1.35,seed=4),light=dict(key=(1.,.78,.54),rim=(1.,.44,.16),rim_power=1.7)))
SKY['sea']=SKY['dawn']; SKY['sunrise']=SKY['dawn']; SKY['evening']=SKY['sunset']; SKY['midnight']=SKY['night']; SKY['sunny']=SKY['day']; SKY['stormy']=SKY['storm']; SKY['volcano']=SKY['fire']
_m=lambda d:{k:((-v[0],)+tuple(v[1:]) if isinstance(v,tuple) else v) for k,v in d.items()}
ARM=dict(raised=dict(up=(-.80,-.22,.46),fo=(-.16,.95,.24),hd=(-.08,.98,.14),pn=(.25,.0,.95),hand='fist'),point=dict(up=(-.36,-.70,.58),fo=(.10,.10,.98),hd=(.12,.06,.98),pn=(.75,-.65,-.15),hand='point'),
 hip=dict(up=(-.80,-.56,-.20),fo=(.76,-.58,.30),hd=(.80,-.45,.40),pn=(.40,.20,-.90),hand='relaxed'),down=dict(up=(-.20,-.97,.06),fo=(-.06,-.93,.36),hd=(-.02,-.93,.36),pn=(.95,.0,.25),hand='relaxed'),
 offer=dict(up=(-.72,-.62,.32),fo=(-.62,.30,.72),hd=(-.66,.42,.62),pn=(.05,.80,.60),hand='open'))
ACT={'raised':'raised','up':'raised','point':'point','pointing':'point','hip':'hip','down':'down','lowered':'down','offering':'offer','out':'offer'}
STOP=set('a an the of in on at with and his her their who is are wearing wears has have for to by from as very old-looking hand hands arm arms pose style colour color look looking person character original adult years year aged tall background light lit under near beside whose that it its eyes eye'.split())-{'eyes','eye'}
def rgb(name,mods,table=COL):
    c=table.get(name) or COL.get(name)
    if c is None: return None
    for m in mods:
        if m in('dark','deep'): c=tuple(v*.45 for v in c)
        if m in('light','pale'): c=tuple(min(v*2.0+.02,.78) for v in c)
        if m=='bright': c=tuple(min(v*1.45,.8) for v in c)
    return tuple(round(v,3) for v in c)
def setp(d,path,v):
    k=path.split('.')
    for q in k[:-1]:
        if not isinstance(d.get(q),dict): d[q]={'base':d[q]} if isinstance(d.get(q),str) and q in('pose','face','expression') else {}
        d=d[q]
    d[k[-1]]=v
def read(line,ch=None):
    """returns (character, words not understood, frame, big). Give an existing character to change only what the words mention"""
    new=ch is None; ch=copy.deepcopy(ch) if ch else {}; miss=[]; opt={}
    for m in re.findall(r'"([^"]*)"',line)[:2]: st=ch.get('style'); st=dict(name=st) if isinstance(st,str) else dict(st or {}); k='tag' if opt.get('t') or (not new and st.get('title')) else 'title'; st[k]=m; opt['t']=1; ch['style']=st
    s=re.sub(r'"[^"]*"',' ',line)
    for k,v in re.findall(r"([a-z_]+(?:\.[\w' /-]+?)*)=(\([^)]*\)|\[[^\]]*\]|'[^']*'|[^\s,;]+)",s):      # exact settings: pose.neck=(10,0,5)
        try: v=ast.literal_eval(v)
        except (ValueError,SyntaxError): pass
        if k in('frame','big'): opt[k]=v
        else: setp(ch,k,v)
    s=re.sub(r"[a-z_]+(?:\.[\w' /-]+?)*=(\([^)]*\)|\[[^\]]*\]|'[^']*'|[^\s,;]+)",' ',s).lower()
    for a,b in((r'hands? on (his |her |their |the )?hips','hands_on_hips'),(r'(power stance|legs wide|wide stance)','power_wide'),(r'on (a |the )?throne','seated_throne'),(r'(sitting|seated) on (a |the )?(stool|rock|block)',r'sitting seat.kind=\3'),(r'leaning forward','seated_lean'),(r'(one )?foot on (a |the )?rock','hero_rock'),
               (r't-shirt','tshirt'),(r'art nouveau','nouveau'),(r'pen and ink|black and white','ink'),(r'street poster|screen print','flat'),(r'film poster|movie poster','film'),(r'comic (book|cover)','comic'),(r'magazine cover','cover'),(r'(newspaper|comic) strip','strip'),(r'suit of armou?r|plate armou?r|armou?red','armour'),(r'\barmor\b','armour'),
               (r'clean[- ]shaven','no beard'),(r'bare[- ]?foot','barefoot'),(r'bare[- ]?chest(ed)?','shirtless'),(r'middle[- ]aged','age 50'),(r'\b(elderly|old)\b','age 72'),(r'\byoung\b','age 24'),(r'(waist[- ]up|half figure|half length)','half'),(r'(close[- ]?up|head and shoulders)','portrait'),(r'slicked back|combed back','slicked'),(r'big belly','heavy'),(r"(\d)'(\d+)\"?",lambda m:f'{round(int(m[1])*30.48+int(m[2])*2.54)}cm')): s=re.sub(a,b,s)
    for m in re.finditer(r'seat\.kind=(\w+)',s): opt['seat']=m[1]
    s=re.sub(r'seat\.kind=\w+',' ',s)
    for m in re.finditer(r'(left|right|both) (?:hands?|arms?|fists?)? ?(?:is |are )?(raised|up|pointing|point|on (?:the |his |her )?hip|down|lowered|offering|out|open|fist|claw|relaxed)(?: (fist|open|claw|high))?|(raised) (fist)|(pointing)',s):
        side,act,hand=(m[1] or 'right'),(m[2] or m[4] or m[6]),(m[3] or m[5]); act='hip' if act.startswith('on ') else act
        for sd in('RL' if side=='both' else side[0].upper()):
            if act in ACT: d=dict(ARM[ACT[act]]); d.update(dict(hand=hand) if hand in('fist','open','claw') else {}); setp(ch,'pose.arm'+sd,d if sd=='R' else _m(d))
            else: setp(ch,'pose.arm'+sd+'.hand',act)
    s=re.sub(r'(left|right|both) (?:hands?|arms?|fists?)? ?(?:is |are )?(raised|up|pointing|point|on (?:the |his |her )?hip|down|lowered|offering|out|open|fist|claw|relaxed)(?: (fist|open|claw|high))?|(raised) (fist)|(pointing)( at (the )?viewer)?',' ',s)
    pal=lambda k,c: c and setp(ch,'palette.'+k,c)
    for ph in re.split(r'[,;|.]|\band\b|\bwith\b',s):
        w=re.findall(r"[a-z_]+|\d+",ph); col=None; mods=[]; st=[]; i=0; pend=[]; hair_=False
        while i<len(w):
            t=w[i]; i+=1; c=None
            nxt=w[i] if i<len(w) else ''
            if t in('man','male','he','king') or (t.endswith('man') and not t.endswith('woman')): ch['sex']='male'
            elif t in('woman','female','she','lady','queen','witch') or t.endswith('woman'): ch['sex']='female'
            elif t in HSTY and hair_: setp(ch,'hair.style',HSTY[t]); hair_=False
            elif t in('slender','thin') and 'hair' in w[i:]: st.append(t)
            elif t=='age' and nxt.isdigit(): ch['age']=round(min(1,max(0,(int(nxt)-25)/50)),2); i+=1; opt['age']=int(nxt)
            elif t.isdigit(): n=int(t); (ch.__setitem__('height_cm',n) if n>=130 else ch.__setitem__('age',round(min(1,max(0,(n-25)/50)),2))); (n<130 and opt.__setitem__('age',n)); i+=(nxt in('cm','years','yr','yo','year'))
            elif t in('dark','light','bright','pale','deep') and nxt in COL|HAIR|SKIN.keys() and nxt!='skin': mods.append(t)
            elif t=='no' and nxt:
                if nxt=='beard': setp(ch,'beard.style','none')
                elif nxt=='belt': setp(ch,'costume.belt',False)
                elif nxt in('scarf','cape','gloves','hat','staff','headband','robe'): setp(ch,'costume.'+nxt,None if nxt=='hat' else False)
                i+=1
            elif t in('face','faced') : f=[q for q in st if q in('strong','lean','soft','round','masculine')]; f and ch.__setitem__('face','strong' if f[-1]=='masculine' else f[-1]); st=[]; pend=[]
            elif t=='skin' or t=='skinned': c=rgb(col or (mods or st or ['medium'])[-1],mods if col else [],SKIN); pal('skin',c); col=None; mods=[]; pend=[]
            elif t in('eyes','eyed'): c=rgb(col or (mods or ['brown'])[-1],mods if col else [],EYES); c and ch.__setitem__('iris',c); col=None; mods=[]; pend=[]
            elif t in('hair','haired','ponytail','bun','afro','curls','bald'):
                q=[HSTY[a] for a in st+[t] if a in HSTY]; q=['curly'] if t=='curls' else q; q and setp(ch,'hair.style',q[-1] if 'long' not in q or len(set(q))==1 else [a for a in q if a!='long'][-1]); ('long' in q and len(set(q))>1) and setp(ch,'hair.length',1.3); c=rgb(col,mods,HAIR) if col else None; c and setp(ch,'hair.color',c); col=None; mods=[]; st=[]; pend=[]; hair_=True
            elif t in('beard','bearded','stubble'): setp(ch,'beard.style','stubble' if t=='stubble' else next((a for a in st if a in('short','full','long')),'full')); c=rgb(col,mods,HAIR) if col else None; c and setp(ch,'beard.color',c); col=None; mods=[]; st=[]; pend=[]
            elif t in TOPS: setp(ch,'costume.top','open_vest' if t=='vest' and 'open' in st else TOPS[t]); (t in('coat','tunic','jacket','sweater','jumper','hoodie') and setp(ch,'costume.tucked',False)); pal('top',rgb(col,mods) if col else None); col=None; mods=[]; st=[]; pend=[]
            elif t in LEGS: setp(ch,'costume.legs','loose' if t!='shorts' and {'loose','baggy'}&set(st) else LEGS[t]); pal('trousers',rgb(col or ('navy' if t=='jeans' else None),mods) if col or t=='jeans' else None); col=None; mods=[]; st=[]; pend=[]
            elif t in('bust','chested') and st+mods+pend: q_=(st+mods+pend)[-1]; ch['bust']=dict(small=.22,flat=.05,full=.85,large=.95,big=.95).get(q_,.5); st=[]; mods=[]; pend=[]
            elif t in('small','flat') and nxt in('bust','chested','chest'): ch['bust']=dict(small=.22,flat=.05)[t]; i+=1
            elif t in('boots','shoes','sandals','barefoot'): setp(ch,'costume.footwear','shoes' if t=='sandals' else t); pal('footwear',rgb(col,mods) if col else None); col=None; mods=[]; pend=[]
            elif t in('belt','scarf','gloves','cape','cloak','headband','robe','gown','dress'):
                k={'cloak':'cape','gown':'robe','dress':'robe'}.get(t,t); setp(ch,'costume.'+k,dict(length=.88,open=0) if t in('gown','dress') else True); pal({'headband':'band'}.get(k,k),rgb(col,mods) if col else None); (k=='robe' and [pal(q_,rgb(col,mods) if col else None) for q_ in('top','trousers') if q_ not in ch.get('palette',{})]); col=None; mods=[]; pend=[]
            elif t=='hat': setp(ch,'costume.hat','pointed' if 'pointed' in st else 'wide'); pal('hat',rgb(col,mods) if col else None); col=None; mods=[]; st=[]; pend=[]
            elif t in('staff','spear','harpoon'): setp(ch,'costume.staff','plain'); pal('staff',rgb(col,mods) if col else None); t!='staff' and opt.__setitem__('spear',t); col=None; mods=[]; pend=[]
            elif t in('armour','sword','horns','wings'): opt[t]=(rgb(col,mods) if col else True); col=None; mods=[]; pend=[]
            elif t in('wraps',): setp(ch,'costume.wraps','RL')
            elif t=='shirtless': setp(ch,'costume.top','none')
            elif t in('portrait','half','bust','full') and nxt not in('beard','bust','chested'): opt['frame']='portrait' if t=='bust' else t
            elif t in('big','large') and not nxt.isalpha() : opt['big']=True
            elif t in STYLES or t in SYN: q=ch.get('style'); q=dict(name=q) if isinstance(q,str) else dict(q or {}); q['name']=SYN.get(t,t); ch['style']=q; pend=[]
            elif t in SKY: [setp(ch,f'{a}.{k}',v) for a,d in SKY[t].items() for k,v in d.items()]; opt['sky']=t
            elif t=='city': setp(ch,'background.city',True)
            elif t in('rock','flat') and nxt=='ground': ch['ground']=t; i+=1
            elif t in('african','asian','european','indian'): ch['blend']=dict(african=dict(african=.85,asian=.05,caucasian=.10),asian=dict(african=.05,asian=.85,caucasian=.10),european=dict(african=.03,asian=.12,caucasian=.85),indian=dict(african=.18,asian=.32,caucasian=.50))[t]
            elif t in POSE: b=POSE[t]; p=ch.get('pose'); ch['pose']={**p,'base':b} if isinstance(p,dict) else b
            elif t in('freckles','freckled'): setp(ch,'palette.blush',1.3)
            elif t in MOOD and nxt not in('face',): ch['expression']=MOOD[t]
            elif t in BUILD and nxt not in('hair',) : ch['build']=BUILD[t]
            elif t in('green','blue','red','brown','grey') and col in('forest','olive','navy','sky','maroon','crimson','rust','charcoal','silver','teal'): pass      # forest green, navy blue: the first word is the colour
            elif t in COL or t in HAIR or t in SKIN or t in EYES: col=t; pend.append(t)
            elif t in HSTY or t in('strong','lean','soft','round','masculine','loose','baggy','fitted','open','full','pointed','wide'): st.append(t); pend.append(t)
            elif t in('ground','sky','cm'): pass
            elif t not in STOP and len(t)>1: miss.append(t)
        miss+=pend
    if (opt.get('age') or 99)<18 or re.search(r'\b(child|children|kid|kids|baby|toddler|teen|teens|teenager|teenage|preteen|minor|schoolgirl|schoolboy|infant)\b',s) or (re.search(r'\b(girl|boy)\b',s) and 'age' not in opt): raise SystemExit('this engine only has adult bodies (18 and over): say man or woman, or give an adult age')
    if 'seat' in opt: p=ch.get('pose','seated_upright'); p=dict(base=p) if isinstance(p,str) else p; p['seat']=dict(kind=opt['seat']); p.setdefault('base','seated_upright'); ch['pose']=p
    if new:
        ch.setdefault('sex','male'); f=ch['sex']=='female'; ch.setdefault('age',.15); ch.setdefault('build','athletic'); ch.setdefault('height_cm',168 if f else 181); ch.setdefault('expression','determined' if ch['build']=='heroic' else 'calm'); ch.setdefault('face','soft' if f else ('strong' if ch['build']=='heroic' else 'lean')); ch.setdefault('pose','contrapposto'); setp(ch,'costume.belt',ch.get('costume',{}).get('belt',True)); ch['costume'].setdefault('top','long_sleeve')
        if 'beard' not in ch: ch['beard']=dict(style='none' if f else 'stubble')
        if 'color' not in ch.get('hair',{}): setp(ch,'hair.color',HAIR['silver'] if ch['age']>.8 else HAIR['grey'] if ch['age']>.6 else HAIR['brown'])
        if 'style' not in ch['hair']: ch['hair']['style']='short' if not f else 'tied'
    return ch,miss,opt
if __name__=='__main__': import sys,pprint; pprint.pprint(read(' '.join(sys.argv[1:])))
