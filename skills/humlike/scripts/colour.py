"""Colour and air: local colour, warm key, cool rim, light inside the skin, then sky, weather and haze."""
import numpy as np,pickle,math
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter as gf,zoom,distance_transform_edt as edt,map_coordinates
from mh import Cam
G=np.load('gb.npz'); n,key,rim,amb,ao,M,Gp,Rx,Sx,Zd,hand,crease,tint,nailm,vein,wl,wsh,vd,face=[G[k] for k in('n','key','rim','amb','ao','M','G','Rx','Sx','Zd','hand','crease','tint','nailm','vein','wl','wsh','vd','face')]
f32=lambda a:a.astype(np.float32); n,key,rim,amb,ao,vd=map(f32,(n,key,rim,amb,ao,vd)); H,W=M.shape; hit=M>0; me=pickle.load(open('meta.pkl','rb'))
from cfg import C,CO,S,EX,SKIN,TOP,TROU,BELT,SCAR,HAIR,STAF,WRAP,BAND,METL,BOOT,ROCK,CAPE,ROBE,HAT,GLOVE,CLOTHS,LEATHERS,METALS
from cfg import EYE_ as EYE
if (M==CAPE).any():      # thin slivers of back light leak through folded cloth in the shadow map: brush them out
    from scipy.ndimage import grey_opening
    k_=2*int(round(7*S))+3; q_=M==CAPE; rim=np.where(q_,gf(grey_opening(rim*q_,(k_,k_)),2*S),rim)
PAL,LI,BG,BRD=C['palette'],C['light'],C['background'],C['beard']['style']; U=lambda v:np.asarray(v,float)/np.linalg.norm(v)
import cfg; cam=Cam(cfg.EYE,cfg.AT,cfg.FOC,W,H)
def noise(s,seed,sm=1.0):
    r=np.random.default_rng(seed); a=r.standard_normal((int(H/s)+4,int(W/s)+4)).astype(np.float32); a=gf(a,sm); a=zoom(a,s,order=1)[:H,:W]; return a/a.std()
n1,n2,n3,n15=noise(60,1),noise(12,2),noise(3,3),noise(26,4)
KC,RC=np.array(LI['key'],np.float32)*LI['key_power'],np.array(LI['rim'],np.float32)*LI['rim_power']
isS=M==SKIN; isR=M==ROCK; ec=np.mean([np.abs(e) for e in me['eyes']],0); X,Y,Z=Rx[...,0],Rx[...,1],Rx[...,2]
PPU=cam.f/cfg.DIST      # pixels to one body unit
def ear_px():      # the ears themselves, found by where each pixel sits on the reference head
    o=np.zeros((H,W),bool); q=isS&(np.abs(X)>.70)&(Y>9.6)&(Y<10.55)&(Z>.2)&(Z<.8)
    if q.any() and 'ear' in me: from scipy.spatial import cKDTree; o[q]=cKDTree(me['ear']).query(Rx[q])[0]<.055
    return o
# ---------- local colour
alb=np.zeros((H,W,3),np.float32)
for k,c in {SKIN:PAL['skin'],TOP:PAL['top'],TROU:PAL['trousers'],BELT:PAL['belt'],SCAR:PAL['scarf'],HAIR:tuple(np.array(C['hair']['color'])*.75),STAF:PAL['staff'],WRAP:PAL['wraps'],BAND:PAL['band'],EYE:(.62,.58,.53),METL:PAL['metal'],BOOT:PAL['footwear'],ROCK:PAL['rock'],CAPE:PAL['cape'],ROBE:PAL['robe'],HAT:PAL['hat'],GLOVE:PAL['gloves'],**{EX[n_]:d_['color'] for n_,d_ in C['extras'].items()}}.items(): alb[M==k]=c
g=lambda cx,cy,rx,ry:np.exp(-(((X-cx)/rx)**2+((Y-cy)/ry)**2))
fm=face.astype(np.float32); nosey=ec[1]-.50; NB=ec[1]-.59; my=ec[1]-.808
red=fm*(.55*g(0,nosey,.20,.17)+(.66 if C['sex']=='female' else .48)*PAL.get('blush',1.)*(g(.52,ec[1]-.42,.27,.22)+g(-.52,ec[1]-.42,.27,.22))+.55*(np.abs(X)>.86)+.18*g(0,ec[1]-1.25,.25,.16)); red+=isS*(.42*tint+.16*np.clip(n15,-1,1.5)*~face)
yel=fm*(.45*g(0,ec[1]+.42,.6,.22)); 
alb*=(1+isS[...,None]*(red[...,None]*np.array([.07,-.22,-.21],np.float32)+yel[...,None]*np.array([.06,.05,-.10],np.float32)))
elbow=np.zeros((H,W),np.float32)
for s in 'RL':
    for nme,rr in(('lowerarm01.',.36),('finger2-1.',.16),('finger3-1.',.16),('finger4-1.',.15)): h=me['head'][nme+s]; elbow+=np.exp(-((Rx-h)**2).sum(2)/rr**2)
alb*=(1+(isS*np.clip(elbow,0,1))[...,None]*np.array([.03,-.20,-.20],np.float32))
beard=fm*np.clip((ec[1]-.60-.33*np.clip(.36-np.abs(X),0,.36)/.36*0-Y)/.16,0,1)*np.clip((Y-9.45)/.2,0,1); beard=np.maximum(beard*(np.clip((np.abs(X)-.05)*9+(ec[1]-1.05-Y)*8,0,1) if BRD not in('full','long') else np.clip((my-.105-Y)/.03+(np.abs(X)>.30),0,1)),fm*g(0,ec[1]-.665,.25,.050)*.9)
bk=np.clip(dict(none=0.,stubble=0.,short=.62,full=.82,long=.82)[BRD]*beard*(1+.2*n3),0,.92)[...,None]; alb=alb*(1-bk)+np.array(C['beard']['color'],np.float32)*.9*bk; alb*=np.clip(1-dict(none=0.,stubble=1.,short=0.,full=0.,long=0.)[BRD]*beard[...,None]*np.array([.36,.27,.20],np.float32)*(1+.22*n3[...,None]),.08,1)
lipU=np.clip(1-np.abs(X)/.30,0,1); up_=my+.074*lipU**.6-.018*np.exp(-(X/.045)**2); lo_=my-.092*lipU**.55; lips=fm*np.clip((up_-Y)/.018+.5,0,1)*np.clip((Y-lo_)/.022+.5,0,1)*(np.abs(X)<.30); lips=gf(lips.astype(np.float32),2.2*S)
FEM=C['sex']=='female'; lk=.86 if FEM else .60; upl=lips*np.clip((Y-my+.004)/.012+.5,0,1); alb=alb*(1-lips[...,None]*lk)+np.array(PAL['lips'],np.float32)*lips[...,None]*lk; alb*=(1-(.30 if FEM else .22)*upl)[...,None]      # the upper lip faces down: painters keep it darker than the lower
nyn=np.clip(-n[...,1]*1.5,0,1); nos=np.maximum(g(.100,NB+.085,.052,.034),g(-.100,NB+.085,.052,.034))*nyn; und=g(0,NB+.085,.24,.085)*nyn; wing=np.maximum(g(.232,NB+.14,.026,.075),g(-.232,NB+.14,.026,.075))
nosed=fm*np.clip(.92*nos+.30*und+.26*wing+.20*g(0,NB-.035,.17,.050)+.24*g(0,my-.165,.17,.036)+.13*(g(.60,ec[1]-.78,.17,.24)+g(-.60,ec[1]-.78,.17,.24)),0,.92); alb*=(1-nosed)[...,None]*(1+nosed[...,None]*np.array([.10,-.04,-.06],np.float32))
mline=fm*np.exp(-((Y-my-.004-.030*(X/.27)**2)/.0105)**2)*np.clip((.285-np.abs(X))/.05,0,1); alb*=(1-.72*gf(mline,.8))[...,None]
if not FEM and CO['top'] in('none','open_vest'):      # bare male chest: small flat ovals, 2.8 cm wide, a tone darker than the skin; the breastbone line stays soft
    for sg in(1,-1): q_=np.clip(1.25-np.hypot((X-sg*1.13)/.135,(Y-6.46)/.110),0,1)*(Z>.6); q_=gf((np.minimum(q_*3,1)*isS).astype(np.float32),1.6*S); t_=np.clip(1.2-np.hypot((X-sg*1.13)/.036,(Y-6.455)/.032),0,1)*(Z>.6)*isS; alb*=(1-q_[...,None]*np.array([.30,.46,.46],np.float32))*(1-.22*np.minimum(t_*2,1)[...,None])
# brows: hundreds of hairs, dense at the root and feathered out
brow=np.zeros((H,W),np.float32)
for e in me['eyes']:
    s=np.sign(e[0]); x_=X*s; p=[(abs(e[0])-.215,e[1]+.115),(abs(e[0])-.06,e[1]+.19),(abs(e[0])+.17,e[1]+.245),(abs(e[0])+.40,e[1]+.150)]; yy=np.interp(x_,[a[0] for a in p],[a[1] for a in p]); th=np.interp(x_,[p[0][0],p[0][0]+.05,p[2][0],p[3][0]],[.040,.062,.044,.010]); on=np.clip((x_-p[0][0]+.02)/.05,0,1)*np.clip((p[3][0]-x_)/.05,0,1); q=1-((Y-yy)/th)**2; hr=.5+.5*np.sin((x_*1.0+(Y-yy)*(1.3-1.0*np.clip((x_-p[0][0])/.5,0,1)))*150+4*n2); brow=np.maximum(brow,fm*on*np.clip(q*1.5,0,1)*(.62+.38*hr))
bw_=np.clip(gf(brow,1.6*S)*(.80 if FEM else .74)*C['brow'],0,.88)[...,None]; alb=alb*(1-bw_)+np.minimum(np.array(C['hair']['color'],np.float32)*.42,.16)*bw_
alb=np.where((nailm&isS)[...,None],alb*.52+np.array([.62,.41,.33],np.float32)*.48,alb); nr=gf((nailm&isS).astype(np.float32),1.6); nr=np.clip(1-np.abs(nr-.42)/.34,0,1)*isS*hand; alb=alb*(1-.42*nr)[...,None]
bd=np.abs(X)-(.62+.52*np.clip((Y-3.0)/3.6,0,1)+.20*np.clip((Y-6.6)/1.2,0,1)); OV=CO['top']=='open_vest'; tr=(M==TOP)&(bd<.16)&(Z>.1)&OV; alb[tr]=PAL['trim']
seam=np.exp(-((bd-.165)/.010)**2)*(M==TOP)*(Z>.1)*OV; alb*=(1-.7*seam)[...,None]
seamL=G['seamL'].astype(np.float32); stch=G['stch'].astype(np.float32); alb*=(1-.62*seamL)[...,None]; alb=alb*(1-.6*stch[...,None])+np.array([.26,.17,.09],np.float32)*.6*stch[...,None]
alb*=(1-.55*wl)[...,None]*(1-.26*gf(crease,1.6)*isS)[...,None]*(1+vein*isS*.0)[...,None]
alb*=np.where(isR[...,None],(1+.09*n15+.05*n2+.03*n3)[...,None]*(1+np.stack([.05*n1,.01*n1,-.05*n1],-1)),1.); alb[(M==BOOT)&(Gp==21)]=np.array(PAL['footwear'])*.55; alb*=(1+(.07*n2+.06*n15+.03*n3)*np.where(M==TROU,.45,1.))[...,None]; be=edt(M==BELT); alb*=(1-.45*np.exp(-(be/3.2)**2)*(M==BELT))[...,None]*(1+np.stack([.03*n1,.0*n1,-.04*n1],-1))
wood=(M==STAF)*(.13*np.sin(Z*60+3*n1+.6*np.sin(Y*2))); alb*=(1+wood)[...,None]
hl=11.16-1.45*np.clip((.95-Z)/1.15,0,1)**1.3; hl=np.minimum(hl,11.05-.98*np.clip((.90-Z)/.34,0,1)**1.05); hl=hl+cfg.peak(X)*(Z>.3); earm=ear_px(); hz_=np.clip((Y-hl+.05)/.16+.22*n3,0,1)*isS*(Y>9.7)*(np.abs(X)<1.3)*~earm; hz_=gf(hz_.astype(np.float32),3.0*S)*isS*(C['hair']['style']!='bald'); hz_=hz_*(np.clip(1-edt(M!=HAIR)/(.050*PPU),0,1) if (M==HAIR).any() else 1.)*~earm; alb=alb*(1-.90*hz_[...,None])+np.clip(np.array(C['hair']['color'],np.float32)*1.2,0,1)*.90*hz_[...,None]
EARM=earm
# a painter's cavity: turn of the form, darker where it folds in, lighter where it crests
def cav(q): q=q*S; a=np.gradient(gf(n[...,0]*hit,q),axis=1)-np.gradient(gf(n[...,1]*hit,q),axis=0); return a*q*2.2
edge_=np.clip(edt(hit)/9,0,1); cv=np.clip(cav(4)*.8+cav(11)*1.1+cav(24)*.9,-1,1)*edge_
# eyes
gz=U(me['G']['head'].T@(cam.eye-me['P']['head'])); yw,pt=np.clip(math.atan2(gz[0],gz[2]),-.42,.42),np.clip(math.asin(gz[1]),-.09,.12); gz=np.array([math.sin(yw)*math.cos(pt),math.sin(pt),math.cos(yw)*math.cos(pt)])      # eyes follow the viewer only a little way: rolled far down or up they look startled
eyeM=M==EYE; spec_eye=np.zeros((H,W),np.float32)
for e in me['eyes']:
    k=eyeM&(np.sign(X)==np.sign(e[0])); d=Rx-e; d/=np.maximum(np.linalg.norm(d,axis=2,keepdims=True),1e-6); a=np.degrees(np.arccos(np.clip(d@U(gz),-1,1))); irc=np.clip((26.5-a)/2.0,0,1); pu=np.clip((9.8-a)/1.8,0,1); ring=np.exp(-((a-25.5)/2.6)**2); th=np.arctan2(d[...,1]-U(gz)[1],d[...,0]-U(gz)[0])
    c=np.array([.74,.70,.65],np.float32)*(1-.25*np.clip((a-30)/25,0,1))[...,None]; ic=np.array(C['iris'],np.float32)*(1+.35*np.sin(th*23+n3)*np.clip((a-10)/8,0,1)*.6+.9*np.clip((a-13)/12,0,1)*(d[...,1]<U(gz)[1]))[...,None]
    c=c*(1-irc[...,None])+ic*irc[...,None]; c=c*(1-(.75*ring)[...,None]); c=c*(1-pu[...,None])+.006*pu[...,None]; alb[k]=c[k]; hl=U(U(gz)+np.array([-.16,.13,0])); spec_eye+=k*np.clip((np.einsum('ijk,k->ij',d,hl)-.9952)/.0022,0,1)
# ---------- light on form
irr_k=(key*np.where(face,.62,np.where(isS,.69,.92)))[...,None]*KC; irr_r=(rim*np.where(face,LI.get('face_rim',.55),np.where(isS,.85,1.)))[...,None]*RC; irr_a=amb*np.array([.92,.96,1.06],np.float32)*.50
fill=np.clip((n*U([-.12,.42,.90])).sum(2),0,1).astype(np.float32)*np.clip(ao,0,1); rcl=(M==CAPE)[...,None]
D=irr_k+irr_r+irr_a+rcl*(.06+.20*np.clip((n*U([.55,.25,.80])).sum(2),0,1)**1.5)[...,None]*np.array([.85,.95,1.15],np.float32)+fill[...,None]*np.array([.40,.37,.36],np.float32)*np.where(hand,1.75,np.where(isS,1.,.55))[...,None]+(ao*.045)[...,None]*np.array([.9,.55,.35],np.float32)
def sss(A,m,rs):       # light travels furthest in red: soft red edges where light turns to shadow
    o=np.zeros_like(A); mm=m.astype(np.float32)
    for c,r_ in enumerate(rs):
        a=np.zeros_like(mm)
        for w_,q in((.42,.35),(.36,1.),(.22,2.4)): a+=w_*gf(A[...,c]*mm,r_*q)/np.maximum(gf(mm,r_*q),1e-3)
        o[...,c]=a
    return np.where(m[...,None],o,A)
Sk=S if S<1 else S**.55      # close up, light still only travels a little way under the skin
D=sss(D,isS|eyeM,(6.2*Sk,2.7*Sk,1.4*Sk))
pl_=np.where(M==TOP,.50,np.where(np.isin(M,CLOTHS),.22,0.)).astype(np.float32); D*=np.clip(1+pl_*np.clip(gf(n[...,1]*hit,3*S),-.8,.5)-pl_*.10,.45,1.3)[...,None]      # planes: cloth facing up takes the light, cloth facing down (under the chest, under a fold) falls into shade
term=np.clip(key/.25,0,1)*np.clip((.5-key)/.4,0,1); D*=(1+(isS*term)[...,None]*np.array([.18,-.02,-.08],np.float32))
occl=np.clip(ao,0,1)
D*=np.exp(np.where(isS,.62,np.where(M==TROU,.58,.40))*np.minimum(cv,.55))[...,None]
D=D*(.55+.45*np.clip(ao,0,1)**.8)[...,None]
LIDS=[]; lid_=np.zeros((H,W),np.float32); shade_=np.zeros((H,W),np.float32); wh=1.25 if FEM else 1.
for e in me['eyes']:
    k=eyeM&(np.sign(X)==np.sign(e[0])); xs=np.where(k.any(0))[0]
    if len(xs)<5: continue
    x0,x1=xs[0],xs[-1]; ew=x1-x0+1.; cols=np.arange(x0,x1+1); top=np.array([np.argmax(k[:,c]) if k[:,c].any() else np.nan for c in cols],float); bot=np.array([H-1-np.argmax(k[::-1,c]) if k[:,c].any() else np.nan for c in cols],float); q=~np.isnan(top); top=gf(np.interp(cols,cols[q],top[q]),ew*.02,mode='nearest'); bot=gf(np.interp(cols,cols[q],bot[q]),ew*.02,mode='nearest'); eh=float((bot-top).max())+1
    LIDS.append(dict(x=cols,top=top,bot=bot,w=ew,h=eh,s=np.sign(e[0]))); m_=int(ew*.35)+3; ya,yb=max(0,int(top.min()-ew*.5)),min(H,int(bot.max()+ew*.35)); xa,xb=max(0,x0-m_),min(W,x1+m_+1); gx=np.arange(xa,xb); T_,B_=np.interp(gx,cols,top),np.interp(gx,cols,bot); u=(gx-x0)/ew
    LIDS[-1]['box']=(ya,yb,xa,xb); LIDS[-1]['tb']=(T_,B_); LIDS[-1]['u']=u
if len(LIDS)==2: LIDS[0]['out'],LIDS[1]['out']=((-1,1) if LIDS[0]['x'][0]<LIDS[1]['x'][0] else (1,-1))
for l in LIDS:
    ya,yb,xa,xb=l['box']; T_,B_=l['tb']; u=l['u']; ew,eh=l['w'],l['h']; o_=l.get('out',1); v=u if o_>0 else 1-u; gy=np.arange(ya,yb)[:,None]; du=gy-T_[None]; db=gy-B_[None]; end=np.clip((v+.03)/.08,0,1)*np.clip((1.10-v)/.10,0,1)
    if o_: du=du+np.clip(v-.98,0,1)*ew*.35      # the line runs on past the outer corner, lifting a little
    th=np.maximum(ew*(.040+.040*np.clip(v,0,1))*C['lashes']**.6,.9); line=np.clip((du+th+.5)/1.,0,1)*np.clip((ew*.018+.8-du)/1.,0,1)*end
    low=np.exp(-((db-.6)/max(ew*.014,.6))**2)*np.clip((v-.35)/.5,0,1)*np.clip((1.02-v)/.05,0,1)*.42; cre=np.exp(-((du+ew*(.150 if FEM else .115))/max(ew*.022,.7))**2)*np.clip((v+.02)/.2,0,1)*np.clip((1.12-v)/.2,0,1)*(.32 if FEM else .32); inn=eyeM[ya:yb,xa:xb]
    lid_[ya:yb,xa:xb]=np.maximum(lid_[ya:yb,xa:xb],np.maximum(np.maximum(line*.93,low*~inn),cre*~inn)*((~inn)&isS[ya:yb,xa:xb]|inn)); shade_[ya:yb,xa:xb]=np.maximum(shade_[ya:yb,xa:xb],inn*.62*np.exp(-(np.clip(du,0,None)/(eh*.20))**2))
D*=(1-shade_)[...,None]; alb=alb*(1-lid_[...,None])+np.array([.020,.013,.011],np.float32)*lid_[...,None]
L=alb*D
def spec(l,p,vsb): h=U(l)-vd; h/=np.linalg.norm(h,axis=2,keepdims=True); return np.clip((n*h).sum(2),0,1)**p*vsb
KEY=U([-.62,.60,.50]); RIM=U([.80,.42,-.42]); fres=(1-np.clip(-(n*vd).sum(2),0,1))**3
vk=np.clip(key*3,0,1); vr=np.clip(rim*3,0,1)
hzs=1-.85*np.clip(np.maximum(hz_,beard*(BRD in('short','full','long'))),0,1); skK=float(np.clip(sum(PAL['skin'])/.80,.42,1.)); wet=isS*hzs*(1+.45*np.clip(n2,-1,2))*np.where(face,.85,1); L+=(spec(KEY,16,vk)*.060*wet+spec(KEY,60,vk)*.045*wet)[...,None]*KC*.9*skK; L+=((spec(RIM,14,vr)*.10+fres*.22*vr)*isS*hzs)[...,None]*RC*skK
L+=(isS*lips*(1-.8*np.clip(upl,0,1))*(spec(KEY,26,vk)*(.16 if FEM else .035)+(.10 if FEM else .015)*np.exp(-((Y-my+.050)/.016)**2-((X+.05)/.10)**2)))[...,None]*KC
cl=np.isin(M,CLOTHS); L+=((fres*.10*vr)*cl)[...,None]*RC+((fres*.05*occl)*cl)[...,None]*np.array([.6,.7,.8],np.float32)
L+=((M==BELT)*(spec(KEY,18,vk)*.10+spec(RIM,10,vr)*.05))[...,None]*KC; L+=(np.isin(M,[q_ for q_ in LEATHERS if q_!=BELT])*(spec(KEY,14,vk)*.050+spec(RIM,10,vr)*.040+fres*.05*vr))[...,None]*KC*np.array([1,.95,.95],np.float32); L+=(isR*(fres*.05*vr))[...,None]*RC; mt=np.isin(M,METALS); L+=(mt*(spec(KEY,46,vk)*.42+spec(KEY,6,vk)*.07))[...,None]*KC+(mt*(spec(RIM,14,vr)*.34+fres*.30*vr+.035*occl))[...,None]*RC
# polished metal has almost no colour of its own: it shows the sky, the ground and the lights around it
pol=np.zeros((H,W),np.float32); tin=np.zeros((H,W,3),np.float32)
for n_,d_ in C['extras'].items():
    if d_.get('finish')=='metal': q_=M==EX[n_]; pol[q_]=d_.get('polish',.5); tin[q_]=np.array(d_['color'],np.float32)/max(d_['color'])
if pol.any():
    r_=vd-2*(n*vd).sum(2)[...,None]*n; ry=r_[...,1]+.05*n15*.35; ss_=lambda a,b,v:(lambda q:q*q*(3-2*q))(np.clip((v-a)/(b-a),0,1)); dt=lambda v:np.clip((r_*U(v)).sum(2),0,1)
    zen,hor,gr0,gr1=[np.array(v,np.float32) for v in((.10,.145,.20),(.50,.47,.41),(.030,.026,.024),(.15,.125,.10))]
    front=ss_(-.1,.95,r_[...,2]); hor=hor*(1-.80*front)[...,None]*(1+.35*ss_(0,1,-r_[...,0]))[...,None]; zen=zen*(1-.35*front)[...,None]      # what lies behind the painter is dim, so steel is dark in the middle and bright toward its edges
    env=hor*(1-ss_(.05,.75,ry))[...,None]+zen*ss_(.05,.75,ry)[...,None]; env=env*ss_(-.10,.06,ry)[...,None]+(gr0*ss_(-.75,-.12,ry)[...,None]+gr1*(1-ss_(-.75,-.12,ry))[...,None])*(1-ss_(-.10,.06,ry))[...,None]
    env+=(ss_(.86,.985,dt([-.62,.60,.50]))*1.15*(.25+.75*vk))[...,None]*KC*.62+(ss_(.70,.93,dt([.80,.42,-.42]))*.85*(.3+.7*vr))[...,None]*RC+(ss_(.86,.97,dt([.75,.10,.65]))*.20)[...,None]*np.array([.75,.9,1.1],np.float32)
    fz=(1-np.clip(-(n*vd).sum(2),0,1))**5; tc=tin*(1-fz[...,None])+fz[...,None]; ref_=env*tc*(.62*np.clip(ao*1.15,0,1)**1.35+.05)[...,None]; L=L*(1-.86*pol)[...,None]+ref_*pol[...,None]
L+=spec_eye[...,None]*np.array([2.2,2.1,1.9],np.float32)*np.clip(ao*2,.3,1)[...,None]
# the scarf is thin: light glows through its far side
tail=Gp==10; L+=(tail*np.clip(1-key*2,0,1)*.13)[...,None]*np.array(PAL['scarf'],np.float32)*2.64
np.savez('lit.npz',L=L.astype(np.float16))
HZ=cam(np.array([[0,cfg.EYE[1],-3000.]]))[0][1]/H; 
# ================= BACKGROUND: a storm with one break of gold
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); sc=4; h_,w_=H//sc,W//sc; r=np.random.default_rng(12); GX,GY_=BG['glow_at']; SD=BG['seed']
def fbm(ax,ay,oct_,seed,wx=0,wy=0):
    y,x=np.mgrid[0:h_,0:w_].astype(np.float32); x=x*ax+wx; y=y*ay+wy; o=np.zeros((h_,w_),np.float32); a=1.;tot=0
    g=np.random.default_rng(seed).standard_normal((256,256)).astype(np.float32); g=gf(g,.8,mode='wrap'); g/=g.std()
    for k in range(oct_): o+=a*map_coordinates(g,[y*2**k+k*17.3,x*2**k+k*31.7],order=1,mode='grid-wrap'); tot+=a*a; a*=.56
    return o/math.sqrt(tot)
q1=fbm(.0075,.013,5,1); q2=fbm(.0075,.013,5,2); c1=fbm(.0062,.0125,7,SD,.16*q1,.14*q2); lit=fbm(.0062,.0125,7,SD,.16*q1+.11,.14*q2+.17)   # same clouds, nudged toward the light: the difference is their lit side
c2=fbm(.018,.034,6,5,.3*q2,.3*q1); Yv,Xv=np.mgrid[0:h_,0:w_].astype(np.float32); Yv/=h_; Xv/=w_
dens=1/(1+np.exp(-(c1*1.5+.35*c2+.25))); edge=np.clip((c1-lit)*2.0,-1,1.2); gl=np.exp(-(((Xv-GX)/.40)**2+((Yv-GY_)/.17)**2)); gl2=np.exp(-(((Xv-GX-.05)/.21)**2+((Yv-GY_+.075)/.085)**2)); hz=np.exp(-((Yv-HZ)/.13)**2)+.6*np.exp(-(((Xv-.2)/.5)**2+((Yv-.52)/.14)**2))
ramp=lambda t,cs:np.stack([np.interp(t,np.linspace(0,1,len(cs)),[c[i] for c in cs]) for i in range(3)],-1).astype(np.float32)
sky=ramp(np.clip(Yv*1.25,0,1),BG['sky'])
GP=BG['glow_power']; GC=np.array(BG['glow'],np.float32); B=sky*(1.35-.95*dens)[...,None]; B+=(np.clip(edge,0,1.2)*(.16+1.15*gl*GP)*(1-.35*dens))[...,None]*GC*np.array([.38,.40,.50],np.float32); B+=(np.clip(-edge,0,1)*.04)[...,None]*np.array([.4,.6,.9],np.float32)
B+=(gl*(1-dens)**1.3*.80*GP)[...,None]*GC+(gl2*(1.05-.80*dens)*GP)[...,None]*np.clip(GC*np.array([1.05,1.2,1.4],np.float32),0,1.3)*.75+(hz*.16*(1-Xv*.6))[...,None]*np.array([.62,.40,.24],np.float32)
# lightning: one great arc from the clouds to the staff, answered from his open hand
tipS=cam((me['sc']+me['sax']*8.0)[None])[0][:2]; tips=[cam(me['P'][f'finger{i}-3.R'][None])[0][:2] for i in(2,3,4,5)]; BL=Image.new('F',(W,H)); BLs=[]
def path(p,q,rough,seed,nseg=6,bow=0):
    rg=np.random.default_rng(seed); p,q=np.array(p,float),np.array(q,float); m=(p+q)/2+np.array([-(q-p)[1],(q-p)[0]])*bow; L_=[p,m,q] if bow else [p,q]
    for k in range(nseg):
        N=[L_[0]]
        for u,v in zip(L_[:-1],L_[1:]): d=v-u; N+=[u+d*rg.uniform(.4,.6)+np.array([-d[1],d[0]])*rg.choice([-1,1])*rg.uniform(.35,1)*rough,v]
        L_=N
    return np.array(L_)
core=np.zeros((H,W),np.float32)
def strike(p,q,w,rough,seed,dep=2,bow=0,b=1.):
    global core
    L_=path(p,q,rough,seed,6 if dep==2 else 5,bow); im=Image.new('L',(W,H)); d=ImageDraw.Draw(im); m=len(L_)
    for i in range(m-1): d.line([tuple(L_[i]),tuple(L_[i+1])],fill=int(255*b),width=max(1,int(round(w*(1-.45*i/m)))))
    core=np.maximum(core,np.asarray(im,np.float32)/255); rg=np.random.default_rng(seed+99)
    if dep:
        for i in rg.choice(np.arange(8,m-10),5 if dep==2 else 2,replace=False): a=math.atan2(*(L_[min(i+6,m-1)]-L_[i])[::-1])+rg.choice([-1,1])*rg.uniform(.35,.9); l=np.linalg.norm(np.subtract(q,p))*rg.uniform(.10,.30); strike(L_[i],L_[i]+l*np.array([math.cos(a),math.sin(a)]),w*.42,.17,int(rg.integers(1e6)),dep-1,0,b*.75)
if BG['lightning']=='staff': strike((tipS[0]-640*S,-20),tipS+[0,8],10*S,.15,7,2,.09); strike(tipS+[-6,-2],np.array(tips[1])+[26,-34],6*S,.10,23,1,.17,.95)
elif BG['lightning']=='hand': strike((tips[1][0]+520*S,-20),np.array(tips[1])+[14,-26],9*S,.15,7,2,-.07)
if BG['lightning']:
    for a,b,s in((0,1,41),(1,2,42),(2,3,43)): strike(np.array(tips[a])+[4,-20*S],np.array(tips[b])+[4,-20*S],3*S,.16,s,0,.10,.8)
glow=gf(core,5)*2.2+gf(core,22)*5+gf(core,85)*13+gf(core,230)*13; np.savez('bolt.npz',core=core,glow=glow.astype(np.float32))
B=np.stack([zoom(B[...,i],sc,order=1)[:H,:W] for i in range(3)],-1); dn=zoom(dens,sc,order=1)[:H,:W]
B+=(gf(core,150)*15*(.35+1.0*np.clip(dn,0,1)))[...,None]*np.array([.20,.27,.36],np.float32)
# far city, dissolved in rain haze
rg=np.random.default_rng(9); hor=int(H*(HZ+.075)); cty=np.zeros((H,W),np.float32); cc=np.zeros((H,W,3),np.float32)
for lay,(base,col,hmin,hmax,al) in enumerate(((hor+30,(.115,.098,.092),110,430,.62),(hor+190,(.062,.060,.066),90,330,.80))):
    x=-30
    while x<W+30:
        w=int(rg.integers(100,230)); h=int(rg.integers(hmin,hmax)*(1.0-.35*math.exp(-((x/W-.42)/.16)**2))); y0=base-h; x0,x1=max(0,x),min(W,x+w)
        if x1>x0:
            cc[y0:,x0:x1]=np.array(col,np.float32)*rg.uniform(.85,1.15); cty[y0:,x0:x1]=al; sd=int(w*.30); pass
            if rg.random()<.35: cty[y0-60:y0,x0+w//2:x0+w//2+5]=al; cc[y0-60:y0,x0+w//2:x0+w//2+5]=col
            for _ in range(int(h*w/9000)): a,b=int(rg.integers(y0+12,y0+h)),int(rg.integers(x0,x1)); cc[a:a+7,b:b+5]=np.array([.85,.52,.20],np.float32)*rg.uniform(.25,.6)
        x+=w-int(rg.integers(4,34))
cty=gf(cty,5.0)*(1. if BG['city'] else 0.)*np.clip(1.25-.9*np.clip((yy-H*(HZ-.06))/(H*.20),0,1),0,1); cc=np.stack([gf(cc[...,i],3.0) for i in range(3)],-1); B=B*(1-cty[...,None])+cc*cty[...,None]
fog=np.exp(-((yy-(H*(HZ+.13)))/(H*.10))**2)*np.clip(.6+.28*n1,0,1); B=B*(1-.55*fog[...,None])+np.array([.150,.128,.118],np.float32)*.55*fog[...,None]
gnd=np.clip((yy-H*.93)/(H*.06),0,1); B=B*(1-.85*gnd[...,None])+np.array([.030,.028,.031],np.float32)*(1+.35*n1)[...,None]*.85*gnd[...,None]
# ================= put him in the storm
far=np.where((M==ROCK)&(C['ground']=='flat'),np.clip((Zd-cfg.DIST-7)/24,0,1),0.); far=far*far*(3-2*far); m=gf((hit*(1-far)).astype(np.float32),.9)[...,None]; from scipy.ndimage import median_filter as mf
lg=L.mean(-1); md=mf(lg,7); bad=hit&(lg<md*.42)&~np.isin(M,[EYE]); L=np.where(bad[...,None],np.stack([mf(L[...,i],7) for i in range(3)],-1),L)
cen=np.stack([gf(L[...,i]*hit,1.6)/np.maximum(gf(hit.astype(np.float32),1.6),1e-3) for i in range(3)],-1); L=np.where(hit[...,None],L,cen)
mist=np.clip((Zd-cfg.DIST-1.9)/7.5,0,1)*isR*(.60+.12*n1); L=L*(1-mist[...,None])+np.array([.145,.125,.115],np.float32)*mist[...,None]; img=B*(1-m)+L*m; 
import strands as sh; from numpy.random import default_rng
img,HA,hq=sh.draw(img,Zd,cam,me,KEY,RIM,KC,RC); np.savez('hair2d.npz',A=HA.astype(np.float16),q=hq[0][:,:,:2].astype(np.float32))
# brows and lashes: short hairs laid along the bone
fy,fx=np.where(face); from scipy.spatial import cKDTree; ft=cKDTree(np.stack([X[fy,fx],Y[fy,fx]],1)); at=lambda a,b:(lambda k:(fx[k],fy[k]))(ft.query([a,b])[1]); g_=default_rng(5); SS=3; ex,ey=at(0,ec[1]); BW,BH=int(520*max(S,.6)),int(340*max(S,.6)); cx0,cy0=int(np.clip(ex-BW//2,0,W-BW)),int(np.clip(ey-BH//2,0,H-BH)); br=Image.new('L',(BW*SS,BH*SS),0); bd_=ImageDraw.Draw(br)
def hair(a,b,c,w,v):
    P_=[np.array(at(*q),float) for q in(a,b,c)]; ts=np.linspace(0,1,7)[:,None]; q=(1-ts)**2*P_[0]+2*ts*(1-ts)*P_[1]+ts**2*P_[2]; q=(q-[cx0,cy0])*SS
    for k in range(6): bd_.line([tuple(q[k]),tuple(q[k+1])],fill=int(v),width=max(1,int(round(w*(1-k/7)*SS))))
for e in me['eyes']:
    s=np.sign(e[0]); ax=abs(e[0]); px=np.array([-.22,-.05,.15,.325])+ax; py=np.array([.120,.195,.245,.150])+e[1]
    for _ in range(int(330*np.clip(S,1,3)**1.2)):
        t_=g_.random()**.92; xr=px[0]+(px[3]-px[0])*t_; th=np.interp(t_,[0,.12,.5,1],[.030,.056,.040,.006])*C['brow']; yr=np.interp(xr,px,py)+g_.uniform(-1,1)*th; aa=np.interp(t_,[0,.25,.6,1],[1.05,.52,.10,-.38])+g_.normal(0,.14); l=g_.uniform(.075,.125)*(1-.3*t_); dx,dy=math.cos(aa)*l,math.sin(aa)*l; hair((s*xr,yr),(s*(xr+dx*.55),yr+dy*.62),(s*(xr+dx),yr+dy*.92-.008),1.25*S,g_.uniform(130,235)*min(1,.35+.65*C['brow']))
zt=(hz_>.12)&(hz_<.80)&~EARM&(Y<11.02)&(Y>9.98)&face&((C['hair']['style']!='swept')|(np.abs(X)>.84)); ty,tx=np.where(zt); fw_=cam(me['P']['head'][None]+me['G']['head']@np.array([0,0,1.]))[0][:2]-cam(me['P']['head'][None])[0][:2]; bk_=-fw_/np.linalg.norm(fw_)
for q in (g_.choice(len(ty),min(2600 if C['hair']['style']!='swept' else int(5200*max(1,S)),len(ty)*2)) if len(ty) else []):
    x_,y_=tx[q]+g_.normal(0,2.5),ty[q]+g_.normal(0,3); l=g_.uniform(12,30)*S; dv=np.array([bk_[0]*.55+g_.normal(0,.12),.85]) if C['hair']['style']!='swept' or abs(X[ty[q],tx[q]])>.80 else np.array([bk_[0]*.35+g_.normal(0,.12),-.90]); P_=np.array([[x_-dv[0]*l*.35,y_-dv[1]*l*.35],[x_+dv[0]*l*.1,y_+dv[1]*l*.2],[x_+dv[0]*l*.75,y_+dv[1]*l*.6]]); ts=np.linspace(0,1,6)[:,None]; qq=((1-ts)**2*P_[0]+2*ts*(1-ts)*P_[1]+ts**2*P_[2]-[cx0,cy0])*SS
    for k in range(5): bd_.line([tuple(qq[k]),tuple(qq[k+1])],fill=int(g_.uniform(110,230)),width=max(1,int(round(1.3*S*(1-k/7)*SS))))
if LIDS:      # lashes: single strokes off the lid's own edge, longest at the outer corner, sweeping up and out
    SL=4; bx=[min(l['box'][0] for l in LIDS),max(l['box'][1] for l in LIDS),min(l['box'][2] for l in LIDS),max(l['box'][3] for l in LIDS)]; la=Image.new('L',((bx[3]-bx[2])*SL,(bx[1]-bx[0])*SL),0); ld=ImageDraw.Draw(la); LN=dict(n=34,l=.215) if FEM else dict(n=16,l=.075)
    for l in LIDS:
        o_=l.get('out',1); ew=l['w']
        for j in range(LN['n']):
            v=.10+.93*max(0.,(j+g_.uniform(-.3,.3))/(LN['n']-1))**.85; u_=v if o_>0 else 1-v; x_=l['x'][0]+u_*ew; y_=np.interp(x_,l['x'],l['top'])-ew*.02; ln=ew*LN['l']*(.45+.75*np.clip(v,0,1)**1.2)*g_.uniform(.8,1.15)*min(C['lashes'],1.5)**.7; an=np.radians(82-62*np.clip(v,0,1)**1.3+g_.normal(0,4)); dx,dy=o_*math.cos(an)*ln,-math.sin(an)*ln; P_=[(x_,y_),(x_+dx*.62,y_+dy*.28),(x_+dx,y_+dy)]; ts=np.linspace(0,1,7)[:,None]; qq=((1-ts)**2*np.array(P_[0])+2*ts*(1-ts)*np.array(P_[1])+ts**2*np.array(P_[2])-[bx[2],bx[0]])*SL
            for k in range(6): ld.line([tuple(qq[k]),tuple(qq[k+1])],fill=235,width=max(1,int(round(max(ew*.020,.55)*(1-k/6.6)*SL))))
            if FEM and v>.45 and j%3==0: yb_=np.interp(x_,l['x'],l['bot']); ld.line([((x_-bx[2])*SL,(yb_+1-bx[0])*SL),((x_+o_*ew*.03*v-bx[2])*SL,(yb_+ew*.055-bx[0])*SL)],fill=120,width=max(1,int(ew*.010*SL)))
    la=np.asarray(la.resize((bx[3]-bx[2],bx[1]-bx[0]),Image.LANCZOS),np.float32)/255; w_=(isS|eyeM)[bx[0]:bx[1],bx[2]:bx[3]]; img[bx[0]:bx[1],bx[2]:bx[3]]=img[bx[0]:bx[1],bx[2]:bx[3]]*(1-(la*w_)[...,None])+np.array([.012,.009,.008],np.float32)*(la*w_)[...,None]
B1=np.zeros((H,W),np.float32); B1[cy0:cy0+BH,cx0:cx0+BW]=np.asarray(br.resize((BW,BH),Image.LANCZOS),np.float32)/255; B1*=face; img=img*(1-.86*B1[...,None])+np.minimum(np.array(C['hair']['color'],np.float32)*np.where(brow>.04,.30,.60 if C['hair']['style']!='swept' else .46)[...,None],np.where(brow>.04,.13,9.)[...,None])*(.75+key*np.where(brow>.04,1.1,2.4 if C['hair']['style']!='swept' else 1.5))[...,None]*.86*B1[...,None]
hit=hit|(HA>.5); behind=np.where(hit,0.,1.-HA); tz=np.zeros((H,W),np.float32)
gC=np.array([.55,.78,1.0],np.float32); front=np.maximum(behind,(np.isin(M,METALS))*.5); img+=(glow*.052)[...,None]*gC*np.maximum(front,.28)[...,None]; img+=(gf(core,.8)*behind*3.2)[...,None]*np.array([.92,.97,1.0],np.float32)
low=.55*np.clip((yy-H*.93)/(H*.08),0,1)**1.3*np.clip(.72+.20*n1,0,1); img=img*(1-.72*low[...,None])+np.array([.050,.045,.046],np.float32)*.72*low[...,None]
sm=gf(np.clip(img-.75,0,3).mean(-1),26)*.55; img+=sm[...,None]*np.array([1,.8,.55],np.float32)
vg=1-.42*np.clip(np.hypot((xx/W-.47)/.75,(yy/H-.40)/.78)-.45,0,1)**1.5; img*=vg[...,None]
# tone: filmic shoulder, warm lights, slightly green-blue darks like old umber grounds
E=LI['exposure']; t=img*E; t=(t*(2.51*t+.03))/(t*(2.43*t+.59)+.14); t=np.clip(t,0,1)**(1/2.2); lum=t.mean(-1,keepdims=True); t=np.clip(lum+(t-lum)*.96,0,1); t=t+.10*(t*t*(3-2*t)-t); t+=np.clip(.28-lum,0,1)*np.array([-.010,.012,.018],np.float32)+np.clip(lum-.55,0,1)*np.array([.030,.010,-.035],np.float32); t=np.clip(t,0,1)
np.save('ref.npy',(t*255).astype(np.uint8)); Image.fromarray((t*255).astype(np.uint8)).save('ref.png'); Image.fromarray((t*255).astype(np.uint8)).resize((1000,int(1000*H/W)),Image.LANCZOS).save('ref_s.png')
