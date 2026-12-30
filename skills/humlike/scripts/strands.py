"""Draw hair strand by strand: each one shaded as a thin fibre, darkened by the hair above it, laid back to front."""
import numpy as np, numba as nb
from scipy.ndimage import gaussian_filter as gf, map_coordinates
U=lambda v:np.asarray(v,float)/np.linalg.norm(v)
@nb.njit(cache=True)
def splat(img,al,Z,xy,zz,col,wd,op,ss,rt):
    H,W=Z.shape
    for s in range(xy.shape[0]):
        n=xy.shape[1]
        for k in range(n-1):
            x0,y0=xy[s,k]; x1,y1=xy[s,k+1]; L=max(1,int(np.hypot(x1-x0,y1-y0)/.45))
            for j in range(L):
                t=j/L; x=x0+(x1-x0)*t; y=y0+(y1-y0)*t; z=zz[s,k]+(zz[s,k+1]-zz[s,k])*t; w=wd[s]*(1-((k+t)/(n-1))**3*.75); r=int(w+1.5); ix,iy=int(x),int(y)
                if ix<3 or iy<3 or ix>=W-3 or iy>=H-3: continue
                if z>Z[iy,ix]+.06: continue
                for a in range(-r,r+1):
                    for b in range(-r,r+1):
                        d=np.hypot(ix+b+.5-x,iy+a+.5-y); c=min(1.,max(0.,w*.5+.5-d))*op[s]*.62*min(1.,.10+(k+t)*rt)
                        if c>0:
                            for q in range(3): img[iy+a,ix+b,q]=img[iy+a,ix+b,q]*(1-c)+(col[s,k,q]*(1-t)+col[s,k+1,q]*t)*c
                            al[iy+a,ix+b]=al[iy+a,ix+b]*(1-c)+c
from cfg import DIST as cam_dist
def draw(img,Zd,cam,me,KEY,RIM,KC,RC,sc=2,amb=(.34,.40,.50)):
    d=np.load('strands.npz'); st=d['st'].astype(float); n=st.shape[0]
    if not n: return img,np.zeros(Zd.shape,np.float32),(np.zeros((0,2,3)),None)
    from cfg import C; g=np.random.default_rng(3); q=cam(st.reshape(-1,3)).reshape(n,-1,3); x0,y0=np.floor(q[...,:2].reshape(-1,2).min(0)-20).astype(int); x1,y1=np.ceil(q[...,:2].reshape(-1,2).max(0)+20).astype(int); x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,img.shape[1]),min(y1,img.shape[0])
    crop=np.repeat(np.repeat(img[y0:y1,x0:x1],sc,0),sc,1).astype(np.float32).copy(); Z=np.repeat(np.repeat(Zd[y0:y1,x0:x1],sc,0),sc,1).astype(np.float64); al=np.zeros(Z.shape,np.float32)
    T=np.gradient(st,axis=1); T/=np.maximum(np.linalg.norm(T,axis=2,keepdims=True),1e-9); P=st
    # opacity volume: how much hair lies between a point and each light
    lo=P.reshape(-1,3).min(0)-.1; cs=.045; dim=tuple(((P.reshape(-1,3).max(0)+.1-lo)/cs).astype(int)+2); vol,_=np.histogramdd(P.reshape(-1,3),bins=dim,range=[(lo[i],lo[i]+dim[i]*cs) for i in range(3)]); vol=gf(vol,.8)
    hc=me['hc']
    def trans(L,k):
        o=np.zeros(P.shape[:2])
        for i in range(1,15): c=((P+L*(.05*i+.02)-lo)/cs-.5).reshape(-1,3).T; o+=map_coordinates(vol,c,order=1,mode='constant').reshape(o.shape)
        sh=np.exp(-k*o); w=P+L*.35-hc; b=(w*w).sum(2); return sh*np.clip(((P-hc)@L)/.55+.75,.45*np.clip(np.linalg.norm(P-hc,axis=2)-1.1,0,1),1)
    tk,tr,tu=trans(KEY,.0125),trans(RIM,.010),trans(np.array([0,1.,.15]),.009); V=P-cam.eye; V/=np.linalg.norm(V,axis=2,keepdims=True)
    def fib(L,p,sh):
        tl=(T*L).sum(2); H_=L-V; H_/=np.linalg.norm(H_,axis=2,keepdims=True); th=(T*H_).sum(2)+sh; return np.sqrt(np.clip(1-tl**2,0,1)),np.clip(1-th**2,0,1)**(p/2)
    dk,s1=fib(KEY,60,.06); _,s2=fib(KEY,16,-.10); dr,r1=fib(RIM,14,0); t=np.linspace(0,1,P.shape[1])[None]
    ct=g.normal(0,1,d['cid'].max()+1)[d['cid']][:,None]; sn=g.normal(0,1,(n,1)); tone=np.exp(.24*ct+.20*sn); root=.42+.58*np.clip(t*3.2,0,1); B=np.where(d['kind'][:,None,None]==1,np.array(C['beard']['color']),np.array(C['hair']['color']))*tone[...,None]
    gl_=np.where(d['kind'][:,None]==1,.55,dict(curly=.28,afro=.20,short=.55,crew=.40,tied=.60,long=.70,swept=.60).get(C['hair']['style'],1.))      # tight or cropped hair hardly shines
    c=B*((dk*tk)[...,None]*KC*1.15+(dr*tr*np.where(d['kind'][:,None]==1,.28,1.))[...,None]*RC*.55+tu[...,None]*np.array(amb)*1.0+.05)*root[...,None]+(gl_*(s1*.030*np.exp(.4*sn)+s2*.022)*tk*min(1+6*np.array(C['hair']['color']).mean(),1.7))[...,None]*KC*np.array([1,.80,.62])*root[...,None]+(gl_*np.where(d['kind'][:,None]==1,.25,1.)*r1*.075*tr)[...,None]*RC*root[...,None]
    zz=q[...,2]; short=d['short']; wd=np.where(short,.9,g.uniform(1.0,1.9,n))*np.where(d['kind']==1,.72,1.)*sc*.72*(cam.f/cam_dist/178.); op=np.where(short,.55,np.where(d['fly'],.75,.95)); order=np.argsort(-zz[:,6:12].mean(1)); order=np.concatenate([order[~d['esc'][order]],order[d['esc'][order]]])
    xy=(q[...,:2]-[x0,y0])*sc; splat(crop,al,Z,xy[order],zz[order],c[order].astype(np.float32),wd[order].astype(float),op[order].astype(float),sc,.55*16/P.shape[1])
    h,w=(y1-y0),(x1-x0); h=min(h,img.shape[0]-y0); w=min(w,img.shape[1]-x0); dn=crop[:h*sc,:w*sc].reshape(h,sc,w,sc,3).mean((1,3)); out=img.copy(); out[y0:y0+h,x0:x0+w]=dn; A=np.zeros(Zd.shape,np.float32); A[y0:y0+h,x0:x0+w]=al[:h*sc,:w*sc].reshape(h,sc,w,sc).mean((1,3))
    ang=np.arctan2(np.gradient(q[...,1],axis=1),np.gradient(q[...,0],axis=1)); return out,A,(q,ang)
