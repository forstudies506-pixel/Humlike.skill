#!/usr/bin/env python3
"""humlike: build, pose, dress, light and paint a believable human figure.
  python3 humlike.py draw "WORDS"       everything from one line of plain words -> finished.png and look.png (the check sheet)
  python3 humlike.py fix "WORDS"        change only what the words mention and redraw what depends on it
 Step by step, for a hand-written character.py:
  python3 humlike.py setup              once: packages and the CC0 base body
  python3 humlike.py new                write a starter character.py in this folder
  python3 humlike.py body               solve the body to the tape measurements
  python3 humlike.py check              balance and silhouette test -> check.png        (quick; repeat until it is right)
  python3 humlike.py scene              hands, clothes, hair, ground -> scene.png        (about a minute)
  python3 humlike.py light | colour | paint     -> light.png, ref.png, painting.png
  python3 humlike.py style NAME [--title "HERO NAME"] [--tag "A short line"]    redraw the finished scene as oil, ink, comic, strip,
                                        flat, nouveau, cover, film, marble, or every one of them  (seconds; references/styles.md)
  python3 humlike.py all [--draft] [--scale .7]     everything; --draft is half size, --scale any size.
                                        Full size needs about 11 GB of memory, half size about 3. Run one full-size job at a time
Run it from an empty job folder; every file is written there."""
import sys,os,subprocess,time,hashlib,json
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.environ.get('HUMLIKE_DATA',os.path.expanduser('~/.cache/humlike/makehuman')); PIN='a8bc2d54ff0ac92e78ff71431b1023eda42bf482'
def run(s,env=None): t=time.time(); print('>',s[:-3],flush=True); q=subprocess.run([sys.executable,os.path.join(HERE,s)],env={**os.environ,**(env or {})}); print(f'  {time.time()-t:.0f} s'); q.returncode and sys.exit(q.returncode)
def setup(quiet=False):
    try: import numba,scipy,PIL,cv2
    except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','--break-system-packages','numpy','scipy','numba','pillow','opencv-python-headless'],check=True)
    if not os.path.exists(ROOT+'/makehuman/data/3dobjs/base.obj'):
        os.makedirs(os.path.dirname(ROOT),exist_ok=True); subprocess.run(['git','clone','-q','--filter=blob:none','--no-checkout','https://github.com/makehumancommunity/makehuman.git',ROOT],check=True); subprocess.run(['git','-C',ROOT,'sparse-checkout','set','--no-cone','/LICENSE*','/makehuman/data/3dobjs/base.obj','/makehuman/data/rigs/','/makehuman/data/targets/','!/makehuman/data/targets/**/*.png','!/makehuman/data/targets/genitals/','!/makehuman/data/targets/**/*child*','!/makehuman/data/targets/**/*baby*'],check=True); subprocess.run(['git','-C',ROOT,'checkout','-q',PIN],check=True)
    quiet or print('ready:',ROOT)
def body(run=run):
    sys.path.insert(0,HERE); import cfg; h=hashlib.md5(json.dumps([cfg.C[k] for k in('sex','age','build','height_cm','girths','muscle','bust','blend','face','expression')],sort_keys=True).encode()).hexdigest()
    if os.path.exists('weights.json') and os.path.exists('.body') and open('.body').read()==h: return run is not globals()['run'] or print('> body unchanged')
    if os.path.exists('weights.json'): os.remove('weights.json')
    run('tune.py',{'NOTUNE':'1'}); open('.body','w').write(h)
def main():
    a=[x for x in sys.argv[1:] if x[:1]!='-']; c=a[0] if a else ''
    if c in('draw','fix'): import draw; return draw.main(' '.join(sys.argv[2:]),c=='fix')
    if '--draft' in sys.argv: os.environ['HUMLIKE_SCALE']='.5'
    if '--scale' in sys.argv: v=sys.argv[sys.argv.index('--scale')+1]; os.environ['HUMLIKE_SCALE']=str(float(v)); a=[x for x in a if x!=v]
    if c=='setup': return setup()
    if c=='new':
        if os.path.exists('character.py'): sys.exit('character.py is already here')
        open('character.py','w').write(open(os.path.join(HERE,'..','examples','starter.py')).read()); return print('wrote character.py')
    steps=dict(body=[body],check=[body,'check.py'],scene=[body,'pose.py','check.py','scene.py'],light=['light.py'],colour=['colour.py'],paint=['paint.py'],all=[body,'pose.py','check.py','scene.py','light.py','colour.py','paint.py'])
    if c=='style': q=[x for i,x in enumerate(sys.argv[2:]) if x not in('--draft',)]; return sys.exit(subprocess.run([sys.executable,os.path.join(HERE,'style.py')]+q).returncode)
    if c not in steps: return print(__doc__)
    st={}
    if c=='all': import runpy; st=runpy.run_path('character.py').get('CHARACTER',{}).get('style') or {}; st=dict(name=st) if isinstance(st,str) else st
    for s in steps[c]:
        if s=='paint.py' and st.get('name','oil')!='oil': continue
        s() if callable(s) else run(s)
    if c=='all':
        q=[st.get('name','oil')]+(['--out','finished.png'] if st.get('name','oil')=='oil' else [])
        for k in('title','tag','portrait'): q+=['--'+k,st[k]] if st.get(k) else []
        for k,v in(st.get('set') or {}).items(): q+=['--set',f'{k}={v!r}']
        sys.exit(subprocess.run([sys.executable,os.path.join(HERE,'style.py')]+q).returncode)
if __name__=='__main__': main()
