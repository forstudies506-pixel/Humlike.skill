"""One line in, one finished picture out: words -> character -> body -> corrected pose -> scene -> light -> colour -> style -> look.png"""
import sys,os,json,pprint,runpy,subprocess,time,shutil
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import words,props
LATE=('palette','iris','brow','lashes','background','light')
def sh(s,args=(),cwd=None,env=None):
    with open(os.path.join(cwd or '.','log.txt'),'a') as l: l.write(f'> {s}\n'); l.flush(); q=subprocess.run([sys.executable,os.path.join(HERE,s),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=cwd,env={**os.environ,**(env or {})}); l.write(q.stdout)
    if q.returncode: print(f'STOPPED in {s}: '+' | '.join(x.strip() for x in q.stdout.strip().splitlines()[-4:] if x.strip(' ^~'))[-300:]); sys.exit(1)
    return q.stdout
def save(ch,where='.'): open(os.path.join(where,'character.py'),'w').write('CHARACTER='+pprint.pformat(ch,width=170,compact=True,sort_dicts=False)+'\n')
def sheet():
    """one small picture that shows all that needs looking at: the finished page, then face, hands, hips, knees, feet enlarged"""
    import numpy as np,pickle; from PIL import Image,ImageDraw,ImageFont; import cfg; from mh import Cam
    fin=Image.open('finished.png').convert('RGB'); Ht=700; o=Image.new('RGB',(int(fin.width*Ht/fin.height)+4+2*232,Ht),(20,20,20)); f=fin.resize((int(fin.width*Ht/fin.height),Ht),Image.LANCZOS); o.paste(f,(0,0)); x0=f.width+4
    me=pickle.load(open('meta.pkl','rb')); P,G=me['P'],me['G']; ref=Image.open('ref.png').convert('RGB'); cam=Cam(cfg.EYE,cfg.AT,cfg.FOC,cfg.W,cfg.H); px=lambda q:cam(np.array(q,float)[None])[0]; pp=cfg.FOC/cfg.DIST
    pg=json.load(open('page.json')) if os.path.exists('page.json') else None; st=(cfg.C['style'] if isinstance(cfg.C['style'],str) else cfg.C['style'].get('name','oil'))
    face=P['head']+G['head']@np.array([0,.55,.9]); hand=lambda s:.45*P['wrist.'+s]+.55*(P['finger3-1.'+s]+(P['finger3-3.'+s]-P['finger3-1.'+s])*.45); hip=(P['upperleg01.L']+P['upperleg01.R'])/2; kn=(P['lowerleg01.L']+P['lowerleg01.R'])/2; ft=(P['foot.L']+P['foot.R'])/2; sp=lambda a,b:abs(P[a+'.L'][0]-P[a+'.R'][0])/2+b
    L=(('face',face,1.75),('hand R',hand('R'),1.35),('hand L',hand('L'),1.35),('hips',hip,2.5),('knees',kn,sp('lowerleg01',1.5)),('feet',ft,sp('foot',1.5)))
    L=[q_ for q_ in L if 0<px(q_[1])[0]<cfg.W and 0<px(q_[1])[1]<cfg.H]; cl=2 if len(L)>3 else 1; o=o.crop((0,0,x0+cl*232-4,Ht)); d=ImageDraw.Draw(o); k=0      # parts outside the frame are left out
    for nm,c,r in L:
        q=px(c); r_=r*pp*cfg.DIST/max(q[2],1); src=ref; cx,cy=q[0],q[1]
        if nm=='face' and pg and st not in('film',): s_=ref.height/pg['H']; cx,cy,r_=(pg['k']*(ref.height/pg['H']) if 0 else pg['k'])*q[0]+pg['ox'],pg['k']*q[1]+pg['oy'],r_*pg['k']; src=fin if fin.height==pg['H'] else fin.resize((pg['W'],pg['H']))
        t=src.crop(tuple(int(v) for v in(cx-r_,cy-r_,cx+r_,cy+r_))).resize((228,228),Image.LANCZOS); X_,Y_=x0+(k%cl)*232,(k//cl)*234; o.paste(t,(X_,Y_)); d.text((X_+4,Y_+3),nm,fill=(255,230,90)); k+=1
    o.save('look.png'); print(json.dumps(o.size))
def main(line,fix):
    t0=time.time(); import humlike
    if not os.path.exists(humlike.ROOT+'/makehuman/data/3dobjs/base.obj') or any(__import__('importlib.util').util.find_spec(m) is None for m in('numba','cv2','scipy')): humlike.setup(quiet=True)
    old=runpy.run_path('character.py')['CHARACTER'] if os.path.exists('character.py') else None
    if fix and old is None: sys.exit('nothing to fix here: no character.py in this folder')
    prev=json.load(open('.opt')) if fix and os.path.exists('.opt') else {}; ch,miss,opt=words.read(line,old if fix else None); opt={**prev,**{k:v for k,v in opt.items() if k!='t'}}
    if not fix or any(k in opt and opt.get(k)!=prev.get(k) for k in('armour','sword','spear','horns')): props.apply(ch,{k:(tuple(v) if isinstance(v,list) else v) for k,v in opt.items()})
    if opt.get('age',99)<18: sys.exit('This engine draws adults only: give an age of 18 or more.')
    st=ch.get('style') or {}; st=dict(name=st) if isinstance(st,str) else dict(st); nm=st.get('name','oil')
    if not fix and nm=='flat': opt.setdefault('frame','half')
    save(ch); json.dump(opt,open('.opt','w')); os.environ['HUMLIKE_SCALE']=str(1. if opt.get('big') else .6)
    stage=0
    if fix and os.path.exists('hair2d.npz') and opt==prev: q=[k for k in {**old,**ch} if old.get(k)!=ch.get(k)]; stage=3 if all(k=='style' for k in q) else 2 if all(k in LATE+('style',) for k in q) else 0
    if fix and stage and ('light' in q): stage=min(stage,1)
    [os.remove(f) for f in('finished.png','look.png') if os.path.exists(f)]
    open('log.txt','w').write(line+'\n'); sys.argv=['x']; r=None
    if stage<3: [os.remove(f) for f in('painting.png',) if os.path.exists(f)]; shutil.rmtree('face',ignore_errors=True)
    if stage<1:
        humlike.body(lambda s,env=None:sh(s,env=env)); r=json.loads(sh('auto.py',[json.dumps({k:v for k,v in dict(frame=opt.get('frame'),style=nm,horns=bool(opt.get('horns'))).items() if v})]).strip().splitlines()[-1]); sh('pose.py'); sh('scene.py')
    if stage<2: sh('light.py')
    if stage<3: sh('colour.py')
    a=[nm,'--out','finished.png']
    for k in('title','tag'): a+=['--'+k,str(st[k])] if st.get(k) else []
    for k,v in(st.get('set') or {}).items(): a+=['--set',f'{k}={v!r}']
    if nm=='oil' and (stage<3 or not os.path.exists('painting.png')): sh('paint.py')
    if nm=='film' and opt.get('frame','full')=='full':      # the film poster's big face in the sky: the same person, camera close
        if stage<3 or not os.path.exists('face/ref.npy'):
            os.makedirs('face',exist_ok=True); [shutil.copy(f,'face') for f in('scene.npz','strands.npz','meta.pkl','grip.pkl','weights.json','character.py','.body','extras.py','relief.py') if os.path.exists(f)]
            sh('auto.py',[json.dumps(dict(frame='portrait'))],'face'); save({**ch,'camera':dict(W=3000,H=4200,**json.load(open('face/auto.json'))['camera'])},'face'); sh('light.py',(),'face',{'HUMLIKE_SCALE':'.45'}); sh('colour.py',(),'face',{'HUMLIKE_SCALE':'.45'})
        a+=['--portrait','face']
    sh('style.py',a); w,h=json.loads(sh('draw.py').strip().splitlines()[-1])
    print(f"done {nm}, {time.time()-t0:.0f} s"+(f"; checks {r['ok']}/{r['n']}" if r else '')+(f" (repaired {', '.join(r['fixed'])})" if r and r['fixed'] else '')+(f"; STILL WRONG: {' / '.join(r['left'])}" if r and r['left'] else '')+(f"\nignored words: {' '.join(dict.fromkeys(miss))}" if miss else '')+f"\nfinished.png  look.png {w}x{h}")
if __name__=='__main__': sheet()
