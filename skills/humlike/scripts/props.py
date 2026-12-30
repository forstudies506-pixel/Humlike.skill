"""Things a person may carry or wear, picked by one word: armour, sword, spear or harpoon, horns. Writes extras.py for the scene step."""
import os,shutil,runpy
HERE=os.path.dirname(os.path.abspath(__file__)); EXA=os.path.join(HERE,'..','examples')
IRON=dict(color=(.30,.31,.33),finish='metal'); BRASS=dict(color=(.50,.315,.115),finish='metal',polish=.7)
SPEAR='''i_=np.linspace(0,1,14); R_=np.interp(i_,[0,.25,.30,1],[.13,.11,%s,.008]); tubeM([sc+sax*(6.1+2.0*q_) for q_ in i_],R_,EX['iron'],7,flat=.32)
'''
HORNS='''for s_ in(-1,1):
    q_=np.linspace(0,1,26)[:,None]; c_=np.array([s_*.62,11.20,.62])+np.array([s_*1.05,.20,.10])*q_+np.array([-s_*.35,1.55,-.25])*q_**2; c_=((c_-rc.head['head'])*1.0)@ps.G['head'].T+ps.P['head']; tubeM(c_,.20*(1-q_[:,0])**.8+.012+.012*np.sin(q_[:,0]*60)*(1-q_[:,0]),EX['horn'],8)
'''
def apply(ch,opt):
    """adds the named props to the character and returns the text of extras.py"""
    co=ch.setdefault('costume',{}); ex=ch.setdefault('extras',{}); t=''
    for f in('extras.py','relief.py'):
        if os.path.exists(f) and open(f).readline().startswith('# from words'): os.remove(f)
    if opt.get('armour'):
        k=runpy.run_path(os.path.join(EXA,'knight.py'))['CHARACTER']; cape=co.get('cape'); co.update(k['costume']); co['cape']=dict(length=.90,margin=.52) if cape else False; ex.update(k['extras']); pal=ch.setdefault('palette',{})
        for q in('top','trousers','footwear','gloves','staff','metal'): pal[q]=k['palette'][q]
        if isinstance(opt['armour'],tuple): ex['plate']={**ex['plate'],'color':opt['armour']}
        if pal.get('cape'): ex['sash']={**ex['sash'],'color':tuple(v*.6 for v in pal['cape'])}
        po=ch.get('pose','contrapposto'); po=dict(base=po) if isinstance(po,str) else dict(po); ar=dict(po.get('armR') or {}); ar['hand']=ar.get('hand','fist') if ar.get('hand') in('fist','point') else 'fist'; po['armR']=ar; ch['pose']=po      # steel fingers are shaped for a closed hand
        t+='# from words\n'+open(os.path.join(EXA,'knight_extras.py')).read(); open('relief.py','w').write('# from words\n'+open(os.path.join(EXA,'knight_relief.py')).read())
    elif opt.get('sword'):
        s=open(os.path.join(EXA,'knight_extras.py')).read(); a=s.index('# ---- the sword'); b=s.index("print('  armour:'"); co['staff']='plain'; ex.update(blade=dict(color=(.36,.375,.40),finish='metal',polish=.95),brass=dict(BRASS)); t+="# from words\nBR=EX['brass']; parts[:]=[q_ for q_ in parts if q_[5][0] not in(6,7)]\n"+s[a:b]
    if opt.get('spear') and not t: co['staff']='plain'; ex['iron']=dict(IRON); t+='# from words\n'+SPEAR%('.34' if opt['spear']=='harpoon' else '.26')
    if opt.get('horns'): ex['horn']=dict(color=(.24,.19,.13),finish='leather'); t+=('' if t else '# from words\n')+HORNS
    if t: open('extras.py','w').write(t)
    if not ex: ch.pop('extras')
