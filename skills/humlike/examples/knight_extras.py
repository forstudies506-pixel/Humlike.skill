# Full plate, every piece its own overlapping sheet. x,y,z: where each skin point sits on the resting body.
ST,BR,ML,SA=EX['plate'],EX['brass'],EX['mail'],EX['sash']; ax_=np.abs(x); sd_=np.sign(x)
RIV=[]
def sheet(B,u,v,m,deg=6,w=None):
    """one smooth hammered surface through the points in m, as a function of two coordinates that run over the plate"""
    u,v=u[m],v[m]; u=(u-u.mean())/np.ptp(u)*2; v=(v-v.mean())/np.ptp(v)*2; A=np.stack([u**i*v**j for i in range(deg+1) for j in range(deg+1-i)],1); o=B.copy(); o[m]=A@np.linalg.lstsq(A,B[m],rcond=None)[0]; return o
def plate(keep,off,base,tag,mat=ST,trim=True,flare=.0,riv=0,nl=6,rim=None):
    """one sheet of steel: base surface pushed out by off, cut where keep crosses 0. s carries the distance to the edge, so rims and trim are drawn sharp"""
    ff=FB[(keep>0)[FB].any(1)]; used=np.unique(ff); mp=np.full(nb,-1); mp[used]=np.arange(len(used)); n=lap(normals(base,FB),nl); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6)
    P=base+n*(off+flare*np.exp(-np.clip(keep,0,None)/.12))[:,None]; kk_=keep if rim is None else np.where(keep<rim-1e-6,keep,np.maximum(keep,.5)); A=np.concatenate([np.c_[P,X0,np.clip(keep,-9,9),np.clip(kk_,-9,9)]])[used]
    if tag not in(86,87): A,F_,_=subdiv(A,mp[ff],[])      # one more round of smoothing, edge distance included, so rims stay clean in a close-up
    else: F_=mp[ff]
    add(A[:,:3],F_,mat,A[:,3:6],tag,A[:,6],np.maximum(A[:,7],0)+(1. if trim else 20.))
    if riv:
        c=np.where(np.abs(keep-.17)<.045)[0]; got=[]
        for i in c[np.argsort(np.abs(keep[c]-.17))]:
            if all(np.linalg.norm(P[i]-P[j])>riv for j in got): got.append(i)
        for i in got: RIV.append((P[i],n[i]))
    return P
ramp=lambda v,a,b:np.clip((v-a)/(b-a),0,1)
# ---- the shirt under it all is mail
for k,p_ in enumerate(parts):
    if p_[5][0]==3: q=list(p_); q[3]=np.full(len(p_[0]),ML); parts[k]=tuple(q)
    if p_[5][0] in(24,22): q=list(p_); q[3]=np.full(len(p_[0]),ST); q[2]=np.full(len(p_[0]),25.); parts[k]=tuple(q)
    if p_[5][0]==2: q=list(p_); q[3]=np.where(p_[4][:,1]>-.2,ML,TROU); parts[k]=tuple(q)
    if p_[5][0]==21: q=list(p_); c_=q[0].mean(0); q[0]=(q[0]-c_)*np.array([.80,1.,.80])+c_; q[3]=np.full(len(p_[0]),BOOT); parts[k]=tuple(q)
parts[:]=[p_ for p_ in parts if p_[5][0] not in(6,7)]        # the plain rod is replaced by the sword
# ---- cuirass

from scipy.sparse.linalg import spsolve
from scipy.sparse import diags
def heal(P,m):
    """stretch a clean skin across the points in m, as if the detail there had never been"""
    i=np.where(m)[0]; o=np.where(~m)[0]; L_=(diags(_dg)-_ad).tocsr()[i]; R_=P.copy(); R_[i]=np.stack([spsolve(L_[:,i].tocsc(),-(L_[:,o]@P[o,c_])) for c_ in range(3)],1); return R_
nip=(z>.3)&(y>5.5)&(y<7.25)&(ax_>.35)&(ax_<1.95)&(armw<.10); TOP0=TOPB; TOPB=heal(TOPB,nip)
T0=lap(TOPB,420); n0=lap(normals(T0,FB),30); n0/=np.maximum(np.linalg.norm(n0,axis=1,keepdims=True),1e-6); l0=lap(np.clip(((TOPB-T0)*n0).sum(1),0,None),90); l0=lap(np.maximum(l0,((TOPB-T0)*n0).sum(1)-.05),45); TT=T0+n0*l0[:,None]
fz=(z>-.2)&(armw<.35)&(ax_<2.5)&(y>4.0)&(y<8.1); px_=lambda q:np.stack([(x[q]/2.5)**i*((y[q]-6.05)/2.05)**j for i in range(5) for j in range(5-i)],1); wf=np.clip(Nrest[fz][:,2]+.15,.02,1)*np.where(nip[fz],.02,1.); co_=np.linalg.lstsq(px_(fz)*wf[:,None],TT[fz]*wf[:,None],rcond=None)[0]      # the front of a breastplate is one hammered sheet: fit one smooth surface through it
mf_=np.clip((2.35-ax_)/.45,0,1)*np.clip((y-4.05)/.4,0,1)*np.clip((8.0-y)/.4,0,1)*np.clip((z-.10)/.45,0,1)*(armw<.35); mf_=lap(mf_*mf_*(3-2*mf_),12); mf_[~fz]=0; TF=TT.copy(); TF[fz]=px_(fz)@co_; TT=lap(TT*(1-mf_[:,None])+TF*mf_[:,None],110); keel=.17*np.clip(1-np.sqrt(ax_**2+.0016)/.95,0,1)**1.25*ramp(z,0,.5)*np.exp(-((y-5.5)/1.7)**4); globe=.10*np.exp(-((y-5.9)/1.0)**2)
hole=(np.hypot((ax_-2.95)/1.12,(y-6.95)/1.62)-1)*1.15; neck_=np.hypot(x,(z+.02)*1.05)-1.22; low=y-(4.20+.10*ax_*(z>0))
kb=np.minimum.reduce([hole,np.where(y>7.0,neck_,9.),low,8.4-y,(.42-aw)*1.6])
nT=lap(normals(TT,FB),6); nT/=np.maximum(np.linalg.norm(nT,axis=1,keepdims=True),1e-6); need=((TOP0-TT)*nT).sum(1)+.24-(.22+keel+globe); need=lap(np.where((kb>-.3)&(kb<.42)&(armw<.5),np.clip(need,0,.5),0),30); need=lap(need*1.5,160)      # steel always clears the mail beneath it
plate(kb,.22+keel+globe+need,TT,60,flare=.05,riv=.0)
pk=np.minimum.reduce([low+.02,(5.02+1.05*np.clip(1-ax_/1.05,0,1)**1.35-.10*ramp(ax_,1.1,2.)-y)*.75,np.where(z>-.25,9.,(z+.25)*1.+.2),(.3-aw)*2.5])       # plackart: rises to a point on the breastbone
plate(pk,.285+keel*1.05+globe+need,TT,61,flare=.03,riv=.46)
# the mail shirt stops where steel covers it, so it can never show through
for k,p_ in enumerate(parts):
    if p_[5][0]==3: q=list(p_); xr=p_[4]; from_=cKDTree(X0).query(xr)[1]; q[6]=np.minimum(p_[6],np.minimum(.16-kb,LU+.95-Sa)[from_]); parts[k]=tuple(q)
# ---- fauld: four hoops over the hips, each tucked under the one above, then the hanging tassets
FBs=lap(Pbase,110); hipout=.05*ramp(3.6-y,0,1.2)
for i in range(5):
    a=4.46-.44*i; b=a-.56; dip=(.08+.05*i)*np.clip(1-ax_/1.3,0,1)*(z>0)       # each hoop dips a little at the centre line
    k_=np.minimum.reduce([a-y,y-(b-dip),(.05-armw)*9]); plate(k_,.200+.024*i+hipout+.085*ramp(a-y,0,a-b),FBs,62,rim=a-y)
bz=2.98+.17*x; belt_=np.minimum(.155-np.abs(y-bz),(.05-armw)*9); plate(belt_,.395+hipout+.03,FBs,66,mat=BELT,trim=False)
i0=np.argmin((x+.55)**2+(y-(2.98-.09))**2+50*(z<.3)); nB=lap(normals(FBs,FB),8); cB=FBs[i0]+nB[i0]*(.50+hipout[i0]); uB=U(ps.G['root']@np.array([-.17,1.,0])); uB=U(uB-nB[i0]*(uB@nB[i0])); rB=np.cross(uB,nB[i0])
ring_=lambda c,a,b,u_,v_,r_,m_,n_=40,tag=67,fl=1.: tubeM([c+u_*a*np.sign(math.cos(t))*abs(math.cos(t))**.6+v_*b*np.sign(math.sin(t))*abs(math.sin(t))**.6 for t in np.linspace(0,2*np.pi,n_)],r_,m_,tag,12,fl,up=nB[i0])
ring_(cB,.27,.25,rB,uB,.045,BR); tubeM([cB+rB*t+nB[i0]*.03 for t in np.linspace(-.27,.24,8)],.028,BR,67,10)
# ---- legs
LB=lap(Pskin,14); LB2=lap(Pskin,40)
for sd,k in(('L',1),('R',-1)):
    hj,kj,aj=rc.head['upperleg01.'+sd],rc.head['lowerleg01.'+sd],rc.head['foot.'+sd]; on=x*k>.0
    lx=np.where(y>kj[1],np.interp(y,[kj[1],hj[1]],[kj[0],hj[0]*1.25]),np.interp(y,[aj[1],kj[1]],[aj[0],kj[0]])); lz=np.where(y>kj[1],np.interp(y,[kj[1],hj[1]],[kj[2],hj[2]]),np.interp(y,[aj[1],kj[1]],[aj[2],kj[2]]))
    dx,dz=(x-lx)*k,z-lz; an=np.degrees(np.arctan2(dx,dz)); rr=np.hypot(dx,dz); ky=kj[1]          # angle round the leg: 0 front, 90 outer side
    arc=lambda c,h:(h-np.abs((an-c+180)%360-180))*np.pi/180*np.clip(rr,.45,1.0)
    og=np.where(on&(armw<.04),9.,-1.)*1.
    # cuisse, with its own upper lame
    ku=np.minimum.reduce([og,1.30+.55*np.clip(dx,-.5,1)-y,y-(ky+.52),arc(18,118)]); ridge_=.075*np.clip(1-np.abs(dx-.02)/.55,0,1)**1.4*(dz>0)
    plate(ku,.17+ridge_+.05*np.exp(-((y+.2)/1.3)**2),LB,70,flare=.03)
    # tasset over the top of the thigh
    cur=.50*np.clip(np.abs(dx-.20)/.95,0,1)**1.8
    for i,(a,b) in enumerate(((2.62,1.74),(1.98,.98),(1.22,.02))):
        k_=np.minimum.reduce([og,a-y,y-(b+cur),arc(24,66-3*i)]); plate(k_,.455-.030*i+.085*ramp(a-y,0,a-b)+.075*np.clip(1-np.abs(dx-.20)/.6,0,1)**1.3*(dz>0),LB2,71,flare=.02,rim=(a-y) if i else None)
    # knee: two lames and a cop with a fan on the outer side
    plate(np.minimum.reduce([og,(ky+.80)-y,y-(ky+.30),arc(14,98)]),.215+.05*ramp(ky+.8-y,0,.5),LB,72,rim=(ky+.80)-y)
    plate(np.minimum.reduce([og,(ky-.22)-y,y-(ky-.78),arc(14,98)]),.215+.05*ramp(ky-.2-y,0,.5),LB,72,rim=(ky-.22)-y)
    cop=.20*np.exp(-((dx-.0)/.42)**2-((y-ky-.02)/.36)**2)*(dz>0); fan_=np.exp(-((an-88)/30)**2); kk=np.minimum.reduce([og,.46+.30*fan_-np.abs(y-ky-.02),arc(22,104)]); plate(kk,.26+cop+.10*fan_+.05*np.clip(1-np.abs(y-ky)/.05,0,1)*(dz>0),LB,73,flare=.02,riv=0)
    # greave: closed all round, sharp down the shin, flaring over the foot
    kg=np.minimum.reduce([og,(ky-.62)-y,y-(-7.02+.10*(dz>0)),arc(0,181)]); plate(kg,.150+.080*np.clip(1-np.abs(dx+.03)/.40,0,1)**1.3*(dz>0)+.10*np.exp(-((y+7.05)/.28)**2)+.03*np.exp(-((y-ky+.7)/.25)**2),LB,74,rim=(ky-.62)-y)
# ---- arms
AB=lap(Pbase,10); AB2=lap(Pbase,46)
def swell(B,it=220):
    """fill the hollows between muscles and keep the high points: steel bridges what skin follows"""
    C0_=lap(B,it); n=lap(normals(C0_,FB),20); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6); l=((B-C0_)*n).sum(1); l=lap(np.maximum(l,lap(l,60)),50); l=lap(np.maximum(l,lap(l,60)),40); return C0_+n*l[:,None]
AB3=swell(AB2)
for sd,k in(('L',1),('R',-1)):
    A_,B_,C__=[rc.head[n+'.'+sd] for n in('upperarm01','lowerarm01','wrist')]; u1,u2=U(B_-A_),U(C__-B_); on=np.where(x*k>0,9.,-1.)
    q=X0-A_; t1=q@u1; f1=U(np.array([0,1.,0])-u1*u1[1]); e1=q-np.outer(t1,u1); o1=np.cross(u1,f1)*k; a1=np.degrees(np.arctan2(e1@o1,e1@f1)); r1=np.linalg.norm(e1,axis=1)
    rad=np.clip(r1,.5,1.05)*np.pi/180; upx=U(np.array([k*.72,.70,0]))
    # rerebrace: a plain tube on the upper arm
    plate(np.minimum.reduce([on,t1-1.45,(LU-.62)-Sa,(armW[sd]-.6)*9]),.17+0*x,AB,80,flare=.02)
    # lames first, then the great shoulder cop on top
    for a,b,o_ in((1.05,1.95,.255),(.52,1.45,.315)): plate(np.minimum.reduce([on,t1-a,b-t1,(98-np.abs(a1))*rad,2.1-r1]),o_+.075*ramp(t1,a,b),AB2,81,riv=.0)
    med=np.where(t1<0,ax_-(1.30+.42*np.clip((7.5-y)/1.0,0,1)+.12*(z<0)),9.); front_=np.where(np.abs(a1)>70,1,0)
    kp=np.minimum.reduce([on,med,.98-t1+.10*np.cos(np.radians(a1)*2),(102-np.abs(a1))*rad+np.where(t1<0,-.1*t1,0),y-6.05,(headw<.25)*9.-.1])
    rid=.09*np.clip(1-np.abs(t1-.20)/.22,0,1); AS=AB3; plate(kp,.20+.20*ramp(t1,-1.25,-.25)+.13*np.exp(-(((t1-.1)/.75)**2))*np.clip(np.cos(np.radians(a1)),0,1)+rid,AS,82,flare=.05,riv=.0)
    # couter: cop on the point of the elbow, and a wing
    bk_=U(u1-u2+np.array([0,0,-.25])); q=X0-B_; um=U(u1+u2); t2=q@um; bk_=U(bk_-um*(bk_@um)); e2=q-np.outer(t2,um); o2=np.cross(um,bk_); a2=np.degrees(np.arctan2(e2@o2,e2@bk_)); r2=np.linalg.norm(e2,axis=1)
    out_=np.degrees(np.arctan2(f1@o2,f1@bk_)); wing=np.exp(-((((a2-out_+180)%360-180)/38)**2)); ke=np.minimum.reduce([on,.50+.26*wing-np.abs(t2),(128-np.abs(((a2-out_*.35)+180)%360-180))*np.clip(r2,.35,.6)*np.pi/180,1.1-r2,(armW[sd]-.6)*9])
    plate(ke,.24+.20*np.exp(-(a2/42)**2-(t2/.36)**2)+.12*wing*np.exp(-(t2/.55)**2)+.04*np.clip(1-np.abs(t2)/.06,0,1),AB,83,flare=.02)
    # vambrace and the flared cuff of the gauntlet
    s2=Sa-LU; plate(np.minimum.reduce([on,s2-.55,LF*.70-s2,(armW[sd]-.6)*9]),.165+.03*np.exp(-((s2-.6)/.2)**2),AB,84)
    plate(np.minimum.reduce([on,s2-LF*.42,LF*1.02-((X0-B_)@u2),(armW[sd]-.6)*9]),.155+.24*ramp(LF*.98-(X0-B_)@u2,0,LF*.56)**1.3,AB,85,flare=.03,riv=.40)
    # back of the hand and each finger bone
    hw_=wsum([n for n in allb if n.endswith('.'+sd) and n[:5] in('wrist','metac')]); m2,m3,m5,wr=[rc.head[n+'.'+sd] for n in('finger2-1','finger3-1','finger5-1','wrist')]; hd_=U(m3-wr); ac_=U(m5-m2); pn_=rc.tail['finger3-3.'+sd]-m3; pn_=pn_-hd_*(pn_@hd_); pn_=U(pn_-ac_*(pn_@ac_)); Lh=np.linalg.norm(m3-wr)
    HBs=lap(Pbase,3); qh=X0-wr; th_=qh@hd_; bkside=-(Nrest@pn_)
    for a,b in((.02,.42),(.34,.72),(.64,1.06)): plate(np.minimum.reduce([on,th_-Lh*a,Lh*b-th_-.05*np.abs((X0-(m2+m5)/2)@ac_)**2*3,(bkside-.10)*.35,(armW[sd]-.6)*9,(1.15-np.linalg.norm(qh,axis=1))]),.075+.035*ramp(th_,Lh*a,Lh*b),HBs,86,trim=False,nl=2)
    for i in range(1,6):
        for j in(1,2,3):
            if i==1 and j==1: continue
            nm=f'finger{i}-{j}.{sd}'; w_=W2_[:,ix[nm]]; h_,tl_=rc.head[nm],rc.tail[nm]; d_=U(tl_-h_); l_=np.linalg.norm(tl_-h_); tt_=(X0-h_)@d_; dors=-(Nrest@U(pn_-d_*(pn_@d_))) if i>1 else -(Nrest@U(.35*np.cross(d_,np.cross(U(m2-rc.head['finger1-1.'+sd]),d_))+.8*pn_))
            near=.30-np.linalg.norm(X0-h_-np.outer(np.clip(tt_,0,l_),d_),axis=1)
            plate(np.minimum.reduce([on,tt_+.05,l_*(1.04 if j<3 else 1.2)-tt_,(dors-.02)*.16,(w_-.18)*.6,near]),.032+.022*ramp(tt_,0,l_),HBs,87,trim=False,nl=1)
# ---- gorget
rn_=np.hypot(x,z+.05); xs,ys,zs=lap(X0,160).T; ga=np.minimum.reduce([(1.-np.hypot(xs/1.74,(ys-8.26-.25*ramp(-zs,-.1,.3))/1.10))*1.15,8.06-ys,(.35-aw)*2]); plate(ga,.345+need*.8+.05*ramp(8.0-ys,0,.6),TT,90,riv=.40,rim=8.06-ys)
gb=np.minimum.reduce([y-7.86,8.80+.12*np.clip(-z,0,1)-y,1.45-rn_,(.2-aw)*3]); plate(gb,.20+.13*ramp(y,8.15,8.85)+.06*ramp(8.2-y,0,.4),lap(Pbase,16),91)
# ---- rivets
sph=[(0,1.)]+[(math.sin(a),math.cos(a)) for a in np.linspace(.35,1.57,5)]
for p_,n_ in RIV:
    if not np.linalg.norm(n_)>.5: continue
    a_=U(np.cross(n_,[.3,.9,.2])); b_=np.cross(n_,a_); th=np.linspace(0,2*np.pi,13)[:-1]; P=np.concatenate([p_+.052*(np.outer(np.cos(th)*r_,a_)+np.outer(np.sin(th)*r_,b_))+n_*.040*h_ for r_,h_ in sph]); add(P,grid(len(sph),12,True)[:,::-1],BR,P*0+[340.,0,0],92,None,np.full(len(P),25.))
# ---- cloth between the tassets
fr=np.argmin(x**2+(y-2.45)**2+50*(z<.3)); top_=FBs[fr]+nB[fr]*.34; nu,nv=90,40; uu,vv=np.meshgrid(np.linspace(0,1,nu),np.linspace(-1,1,nv),indexing='ij'); Lc=5.6; wd_=.50+.17*uu; fl_=.055*np.sin(vv*7.5+1.2*np.sin(uu*3)+.6)*(.25+uu)+.03*np.sin(vv*13-uu*4)*uu
yb_=uu*Lc-.38*np.clip(1-np.abs(vv),0,1)*uu**6*-1; gx_=ps.G['root'][:,0]; gz_=np.array([.10,0,1.]); P=top_+(vv*wd_)[...,None]*U(gx_*[1,0,1])-yb_[...,None]*np.array([0,1.,0])+(fl_+.16*np.sin(uu*2.6)*.6-.10*uu**2)[...,None]*U(gz_)+(.20*uu**2)[...,None]*np.array([1.,0,0])
de=np.minimum((1-np.abs(vv))*wd_,(1-uu)*Lc); add(P.reshape(-1,3),grid(nu,nv)[:,::-1],SA,np.stack([uu.ravel()*0+320,uu.ravel()*Lc,(vv*wd_).ravel()],1),93,None,de.ravel()+1.)
# ---- the sword: point down, his left hand round the grip
UPS=False; sax=-sax if UPS else sax; tb=-11.4 if UPS else tb      # held high the blade leaves by the thumb
FL=U(np.array([.42,.0,1.])); FL=U(FL-sax*(FL@sax)); WD=np.cross(sax,FL); at_=lambda t:sc+sax*t
tubeM([at_(t) for t in np.linspace(-1.02,1.02,30)],[RS*(1.02+.10*math.cos(t*1.5)) for t in np.linspace(-1.02,1.02,30)],BELT,95)
tubeM([at_(-1.12)+WD*(t if abs(t)<1.49 else np.sign(t)*1.43)-sax*(.10*(abs(t)/1.5)**2) for t in np.linspace(-1.5,1.5,40)],[(.085+.055*(abs(t)/1.5)**6+.07*math.exp(-(t/.25)**2))*(.02 if abs(t)>1.49 else 1.) for t in np.linspace(-1.5,1.5,40)],BR,95,20,.9,up=FL)
tubeM([at_(t) for t in(1.0,1.02,1.10,1.24,1.38,1.46,1.47)],[.06,.15,.22,.25,.21,.10,.01],BR,95,8)
lb=tb+1.17; n=80; tt_=np.linspace(0,1,n); hw_=np.interp(tt_,[0,.02,.90,.955,1],[.30,.29,.215,.15,.004]); th_=np.interp(tt_,[0,.9,1],[.060,.040,.004]); fu=np.interp(tt_,[0,.02,.60,.66,1],[.4,.55,.5,0,0])
for s_ in(1,-1):
    for prof in(((-1,0.),(-.72,.95)),((-.72,.95),(-.34,1.)),((-.34,1.),(-.12,.45)),((-.12,.45),(.12,.45)),((.12,.45),(.34,1.)),((.34,1.),(.72,.95)),((.72,.95),(1,0.))):      # bevel, flat, fuller: each facet keeps its own hard edge
        P=[]
        for a_,h_ in prof: hh_=np.where((abs(a_)<.3),h_*fu/.5+(1-fu/.5)*1.,h_); P.append(at_(0)+sax*((-1.17+lb*tt_)[:,None])+WD*(a_*hw_)[:,None]+FL*(s_*hh_*th_)[:,None])
        P=np.stack(P,1).reshape(-1,3); add(P,grid(n,2)[:,::s_],EX['blade'],np.stack([np.full(2*n,360.),np.repeat(tt_*9,2),np.tile([prof[0][0],prof[1][0]],n)],1),96,None,np.full(2*n,25.))
print('  armour:',len(RIV),'rivets')
HAIR_CLEAR=lambda Q:.42*np.clip((9.15-Q[:,1])/.5,0,1)          # hair lies over the collar, not through it
