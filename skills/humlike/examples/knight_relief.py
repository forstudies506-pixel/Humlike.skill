# engraved and hammered detail, drawn sharp at any size. Rx: place on the resting body, G_: which piece, ed: distance to the plate's edge
X_,Y_,Zz=Rx[...,0],Rx[...,1],Rx[...,2]; g2=lambda v,w:np.exp(-(v/w)**2)
# fluting on the plackart: rays that rise from the waist
an_=np.arctan2(X_,Y_-3.35); fl_=(G_==61)&(Zz>0); bump+=fl_*.020*np.abs(np.sin(an_*10.5+np.pi/2*0))**.7*np.clip((ed-.16)/.10,0,1)*np.clip((Y_-4.30)/.3,0,1)
# two engraved lines following the edge on the big plates
for t_ in(60,82,71,70,73,83,85,74,90): bump-=(G_==t_)*.0075*(g2(ed-.125,.010)+g2(ed-.155,.008))
# sabaton: steel lames over the foot
sb=(G_==24); q_=Y_*13.; fr_=q_-np.floor(q_); bump+=sb*(Y_>.20)*(Y_<.80)*(.030*fr_-.02*g2(fr_-.03,.06))
# mail: rows of rings
ml=M==EX['mail']; f_=15.5; u_=(X_*.86+Zz*.50+.10*n1*0)*f_; v_=Y_*f_*1.15; u_=u_+.5*(np.floor(v_)%2); d_=np.abs(np.hypot(u_-np.floor(u_)-.5,(v_-np.floor(v_)-.5)*.95)-.36); bump+=ml*.013*np.clip(1-d_/.15,0,1)
# a hammer leaves the steel very slightly uneven
bump+=np.isin(M,METALS)*(~ml)*(M!=EX['blade'])*(.0022*gf(n15r,3*cfg.S)+.0012*gf(n1,2))/max(1.,cfg.S)**1.6      # same dents whether seen from afar or close

# his mark, inlaid in brass on the breast: three blades rising from one root
em=np.full((H,W),-1.,np.float32)
for a_,L_,w_ in((0.,1.02,.135),(.62,.80,.115),(-.62,.80,.115)):
    xx_=X_; yy_=Y_-(6.02 if a_==0 else 6.06); u2_=yy_*np.cos(a_)+np.abs(xx_)*np.sin(abs(a_))*np.where(np.sign(xx_)==np.sign(a_) if a_ else True,1,-1); v2_=xx_*np.cos(a_)-yy_*np.sin(a_); u2_=xx_*np.sin(a_)+yy_*np.cos(a_)
    wd_=np.where(u2_<.34*L_,u2_/(.34*L_),(L_-u2_)/(.66*L_))*w_; em=np.maximum(em,np.where((u2_>.02)&(u2_<L_),wd_-np.abs(v2_),-1.))
em=np.where((G_==60)&(Zz>.3),em,-1.); bump+=np.clip(em,0,.12)*.30+.012*np.clip(em/.012,0,1); M[(em>0)]=cfg.EX['brass']

# leather cord wound round the grip
gr_=G_==95; bump+=(gr_&(M==cfg.BELT))*.020*np.abs(np.sin(np.pi*(Y_*5.2+Zz)))**.6
