"""Creases, nails, veins and wrap lines, found from where each pixel sits on the resting hand. Run inside light.py, sharing its names."""
crease=np.zeros((H,W),np.float32); tint=np.zeros((H,W),np.float32); nailm=np.zeros((H,W),bool)
def bandk(d,w): return np.clip(1.25-np.abs(d)/w,0,1)
for s in 'RL':
    sg=1 if s=='L' else -1; wr=HD['wrist.'+s]; m3=HD['finger3-1.'+s]; hd=U(m3-wr); ac=U(HD['finger5-1.'+s]-HD['finger2-1.'+s]); tip=TL['finger3-3.'+s]; pn=tip-m3; pn=pn-hd*(pn@hd); pn=U(pn-ac*(pn@ac)); Lp=np.linalg.norm(m3-wr)
    k=isS&(Rx[...,0]*sg>4)&(((Rx-wr)@hd)>-1.2)&(np.linalg.norm(Rx-wr,axis=2)<2.6); idx=np.where(k); X=Rx[idx].astype(float); hx=((X-wr)@hd)>-.12; h2=np.zeros((H,W),bool); h2[idx[0][hx],idx[1][hx]]=1; hand|=h2
    best=np.full(len(X),9e9); fi=np.zeros(len(X),int); ju=np.zeros(len(X),int); tt=np.zeros(len(X)); pal=np.zeros(len(X)); sid=np.zeros(len(X)); rad=np.zeros(len(X))
    for i in range(1,6):
        for j in((2,3) if i==1 else(1,2,3)):
            a,b=HD[f'finger{i}-{j}.{s}'],TL[f'finger{i}-{j}.{s}']; d=U(b-a); l=np.linalg.norm(b-a); t=(X-a)@d; tc=np.clip(t,0,l*1.15); e=X-a-tc[:,None]*d; D=np.linalg.norm(e,axis=1); m=D<best; 
            if i==1: p_=U(np.cross(d,np.cross(U(HD['finger2-1.'+s]-HD['finger1-1.'+s]),d))); p_=U(p_*.35+pn*.8-d*((p_*.35+pn*.8)@d))
            else: p_=U(pn-d*(pn@d))
            q_=np.cross(d,p_); best[m]=D[m]; fi[m]=i; ju[m]=j; tt[m]=(t/l)[m]; pal[m]=(e@p_/np.maximum(D,1e-6))[m]; sid[m]=(e@q_/np.maximum(D,1e-6))[m]; rad[m]=D[m]
    c=np.zeros(len(X)); w=.0125
    for i in range(1,6):
        ln={j:np.linalg.norm(TL[f'finger{i}-{j}.{s}']-HD[f'finger{i}-{j}.{s}']) for j in(1,2,3)}
        f=(fi==i)&(rad<.19)
        P_=f&(pal>.05); Dd=f&(pal<-.12); arc=.030*sid**2
        dj=lambda j,t0: (tt-t0)*ln[j]
        wt=w*np.clip(1.15-np.abs(sid)**2.5,.25,1)*1.25
        # palm side: flexion folds
        if i>1:
            c=np.maximum(c,bandk(dj(2,.02)-arc,wt)*(P_&(ju==2))); c=np.maximum(c,.85*bandk(dj(2,.13)-arc,wt*.62)*(P_&(ju==2))*(np.abs(sid)<.8)); c=np.maximum(c,.8*bandk(dj(1,.93)+arc,wt*.55)*(P_&(ju==1))*(np.abs(sid)<.7))
            c=np.maximum(c,bandk(dj(1,.52)-arc*.8,wt)*(P_&(ju==1))); c=np.maximum(c,.6*bandk(dj(1,.62)-arc,wt*.5)*(P_&(ju==1))*(np.abs(sid)<.6))
        c=np.maximum(c,bandk(dj(3,.03)-arc,wt)*(P_&(ju==3))); c=np.maximum(c,.6*bandk(dj(3,.13)-arc,wt*.5)*(P_&(ju==3))*(np.abs(sid)<.55))
        # back of the finger: loose skin over the knuckles, bowed away from the joint
        for o_,ww,wd in((-.055,.8,.50),(-.018,1.,.66),(.02,1.,.66),(.058,.8,.5)):
            for jj in((2,) if i>1 else(3,)): dd=np.where(ju==jj,dj(jj,0),np.where(ju==jj-1,(tt-1)*ln[jj-1],9)); c=np.maximum(c,.9*bandk(dd-o_-np.sign(o_+1e-9)*.035*sid**2*1.6,w*.62*ww)*Dd*(np.abs(sid)<wd))
        if i>1:
            for o_ in(-.022,.016): dd=np.where(ju==3,dj(3,0),np.where(ju==2,(tt-1)*ln[2],9)); c=np.maximum(c,.75*bandk(dd-o_-np.sign(o_)*.03*sid**2,w*.5)*Dd*(np.abs(sid)<.5))
        na=np.degrees(np.arctan2(sid,-pal)); ne=((tt-.66)/.36)**2+(na/(47 if i>1 else 52))**2; nl=(ju==3)&f&(ne<1)&(pal<0); nailm[idx[0][nl],idx[1][nl]]=1; c=np.where((ju==3)&f&(pal<0)&(np.abs(ne-1)<.16)&(tt<.92),np.maximum(c,.85),c)
        tint[idx]=np.maximum(tint[idx],np.where(f&(ju==3),.9*np.clip(tt,0,1),np.where(f&(ju==2),.45*np.clip(1-tt*2.4,0,1),0)))
    # palm lines
    pu=((X-wr)@hd)/Lp; mid=(HD['finger2-1.'+s]+HD['finger5-1.'+s])/2; wdh=np.linalg.norm(HD['finger5-1.'+s]-HD['finger2-1.'+s]); pw=((X-mid)@ac)/wdh; front=((X-(wr+np.outer((X-wr)@hd,hd)))@pn)>.0
    def pal_line(pts,wid,taper=True):
        pts=np.array(pts,float); z_=np.zeros(len(X)); Lc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0)*[wdh,Lp],axis=1))]; 
        tq=np.linspace(0,1,170); from_=np.stack([np.interp(tq,Lc/Lc[-1],pts[:,k_]) for k_ in(0,1)],1); from_=gf(np.vstack([from_[:1]]*20+[from_]+[from_[-1:]]*20),[9,0])[20:-20]
        d2=np.full(len(X),9e9); tb=np.zeros(len(X))
        for g_,h_ in zip(tq,from_): d_=((pw-h_[0])*wdh)**2+((pu-h_[1])*Lp)**2; m=d2>d_; d2[m]=d_[m]; tb[m]=g_
        ww=wid*(np.sin(np.pi*np.clip(tb*.86+.10,0,1))**.7 if taper else 1); return np.clip(1.25-np.sqrt(d2)/np.maximum(ww,1e-5),0,1)*front*(rad>.0)
    fing=(fi>1)&(rad<.17)&((ju>1)|(tt>.42))
    for pts,wid in(([(-.60,.62),(-.32,.56),(-.17,.38),(-.12,.18),(-.20,.03)],.026),([(-.58,.68),(-.20,.62),(.18,.50),(.46,.38)],.020),([(.66,.70),(.32,.72),(.05,.77),(-.14,.86)],.019),([(-.02,.50),(.02,.32),(-.03,.14)],.009),([(-.42,-.03),(0,.00),(.42,-.02)],.016),([(-.36,-.12),(.02,-.09),(.38,-.11)],.011),([(-.45,.40),(-.36,.30),(-.34,.18)],.009),([(.48,.22),(.36,.17)],.009),([(.50,.30),(.40,.26)],.008)): c=np.maximum(c,pal_line(pts,wid)*~fing)
    crease[idx]=np.maximum(crease[idx],c)
# ---------- veins on the forearms: raised cords, drawn as a thin broken shadow line
def fore(s,X):
    b,c=HD['lowerarm01.'+s],HD['wrist.'+s]; u=U(c-b); L_=np.linalg.norm(c-b); q=X-b; t=q@u/L_; e=q-np.outer(q@u,u); f=U(np.array([0,1.,0])-u*u[1]); o=np.cross(u,f); return t,np.degrees(np.arctan2(e@o,e@f)),L_,np.linalg.norm(e,axis=1)
vein=np.zeros((H,W),np.float32); wl=np.zeros((H,W),np.float32); wsh=np.zeros((H,W),np.float32)
for s in 'RL':
    sg=1 if s=='L' else -1; k=(isS|(M==WRAP))&(Rx[...,0]*sg>3.4)&~hand; idx=np.where(k); t,an,L_,rr=fore(s,Rx[idx].astype(float)); vv=np.zeros(len(t))
    for a0 in(-150,-95,-40,20,80,140):
        for pts in([(.16,a0),(.34,a0+16),(.52,a0+6),(.62,a0+20)],[(.36,a0+15),(.47,a0+34),(.60,a0+36)]):
            aa=np.interp(t,[p[0] for p in pts],[p[1] for p in pts]); da=np.radians((an-aa+180)%360-180)*rr; on=(t>pts[0][0])&(t<pts[-1][0]); tp=np.clip(np.minimum(t-pts[0][0],pts[-1][0]-t)*12,0,1); vv=np.maximum(vv,np.clip(1.2-np.abs(da)/(.010*tp+1e-4),0,1)*on*.8)
    vein[idx]=np.where(M[idx]==SKIN,vv,0); sp=t*L_/.17+np.radians(an)/(2*np.pi)+.25*np.sin(2*np.radians(an)+t*20)*.4; fr=sp-np.floor(sp); e=np.minimum(fr,1-fr)*.17
    wl[idx]=np.where(M[idx]==WRAP,np.clip(1.3-e/.015,0,1),0); wsh[idx]=np.where(M[idx]==WRAP,np.clip(1-fr/.35,0,1),0)

