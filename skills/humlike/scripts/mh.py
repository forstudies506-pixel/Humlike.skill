import numpy as np, json, os, math
from numba import njit, prange
from cfg import DATA as R
if not os.path.exists(R+'3dobjs/base.obj'): raise SystemExit('Base body missing. Run:  python3 '+os.path.join(os.path.dirname(os.path.abspath(__file__)),'humlike.py')+' setup')
def load_obj():
    V=[];F=[];G=[];g=''
    for l in open(R+'3dobjs/base.obj'):
        if l[:2]=='v ': V.append([float(x) for x in l.split()[1:4]])
        elif l[:2]=='g ': g=l.split()[1]
        elif l[:2]=='f ':
            f=[int(x.split('/')[0])-1 for x in l.split()[1:]]
            if len(f)==3: f.append(f[2])
            F.append(f);G.append(g)
    return np.array(V),np.array(F),np.array(G)
def target(V,name,w):
    p=R+'targets/'+name+'.target'
    for l in open(p):
        if l[0]=='#' or not l.strip(): continue
        a=l.split(); V[int(a[0])]+=w*np.array([float(a[1]),float(a[2]),float(a[3])])
class Rig:
    def __init__(s):
        r=json.load(open(R+'rigs/default.mhskel')); s.b=r['bones']; s.j=r['joints']; s.w=json.load(open(R+'rigs/default_weights.mhw'))['weights']
        s.order=[]; seen=set()
        def add(n):
            if n in seen: return
            p=s.b[n]['parent']
            if p: add(p)
            seen.add(n); s.order.append(n)
        for n in s.b: add(n)
    def fit(s,V):
        J=lambda k:V[s.j[k]].mean(0)
        s.head={n:J(b['head']) for n,b in s.b.items()}; s.tail={n:J(b['tail']) for n,b in s.b.items()}
    def matrix(s,nv):
        W=np.zeros((nv,len(s.order)),np.float32); ix={n:i for i,n in enumerate(s.order)}
        for n,l in s.w.items():
            for v,w in l: W[v,ix[n]]=w
        W/=np.maximum(W.sum(1,keepdims=True),1e-9); s.ix=ix; return W
def rot(ax,deg):
    ax=np.asarray(ax,float); ax=ax/np.linalg.norm(ax); a=math.radians(deg); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
    return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
def subdiv(V,F,attrs):
    """Catmull-Clark; attrs are carried linearly"""
    nv=len(V); nf=len(F); FP=V[F].mean(1)
    E=np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2); Es=np.sort(E,1); fid=np.repeat(np.arange(nf),4)
    U,inv,cnt=np.unique(Es,axis=0,return_inverse=True,return_counts=True); inv=inv.ravel(); ne=len(U)
    mid=V[U].mean(1); s=np.zeros((ne,V.shape[1])); np.add.at(s,inv,FP[fid]); EP=np.where((cnt==2)[:,None],(mid*2+s)/4,mid)
    n=np.zeros(nv); np.add.at(n,F.ravel(),1); Q=np.zeros_like(V); np.add.at(Q,F.ravel(),FP[np.repeat(np.arange(nf),4)]); Q/=np.maximum(n,1)[:,None]
    ne_=np.zeros(nv); Rm=np.zeros_like(V)
    for k in(0,1): np.add.at(ne_,U[:,k],1); np.add.at(Rm,U[:,k],mid)
    Rm/=np.maximum(ne_,1)[:,None]; m=np.maximum(n,1)[:,None]; NV=(Q+2*Rm+(m-3)*V)/m
    bd=np.zeros(nv,bool); bd[U[cnt==1].ravel()]=1
    if bd.any():
        B=np.zeros_like(V); bn=np.zeros(nv); be=U[cnt==1]; 
        for k in(0,1): np.add.at(B,be[:,k],V[be[:,1-k]]); np.add.at(bn,be[:,k],1)
        NV[bd]=(.75*V+.25*B/np.maximum(bn,1)[:,None])[bd]
    NV[n==0]=V[n==0]
    e=inv.reshape(nf,4)+nv; f=np.arange(nf)+nv+ne
    NF=np.concatenate([np.stack([F[:,k],e[:,k],f,e[:,(k-1)%4]],1) for k in range(4)])
    A=[np.concatenate([a,a[U].mean(1),a[F].mean(1)]) for a in attrs]
    return np.concatenate([NV,EP,FP]),NF,A
def normals(V,F):
    a=V[F[:,2]]-V[F[:,0]]; b=V[F[:,3]]-V[F[:,1]]; n=np.cross(a,b); N=np.zeros_like(V)
    for k in range(4): np.add.at(N,F[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
@njit(cache=True)
def raster(P,F,W,H,KV=np.zeros(0)):
    """P: screen x,y,depth(smaller=closer). returns zbuf, face id, barycentrics"""
    Z=np.full((H,W),1e18); FI=np.full((H,W),-1,np.int32); B0=np.zeros((H,W),np.float32); B1=np.zeros((H,W),np.float32)
    for f in range(F.shape[0]):
        a,b,c=F[f,0],F[f,1],F[f,2]; x0,y0,z0=P[a];x1,y1,z1=P[b];x2,y2,z2=P[c]
        ar=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if ar==0 or min(z0,z1,z2)<.25: continue          # nothing behind or touching the lens
        i0=max(0,int(math.ceil(min(x0,x1,x2)-.5))); i1=min(W-1,int(math.floor(max(x0,x1,x2)-.5))); j0=max(0,int(math.ceil(min(y0,y1,y2)-.5))); j1=min(H-1,int(math.floor(max(y0,y1,y2)-.5)))
        for j in range(j0,j1+1):
            for i in range(i0,i1+1):
                X=i+.5;Y=j+.5
                w1=((X-x0)*(y2-y0)-(x2-x0)*(Y-y0))/ar; w2=((x1-x0)*(Y-y0)-(X-x0)*(y1-y0))/ar; w0=1-w1-w2
                if w0<-1e-6 or w1<-1e-6 or w2<-1e-6: continue
                if KV.size and w0*KV[a]+w1*KV[b]+w2*KV[c]<0: continue
                z=w0*z0+w1*z1+w2*z2
                if z<Z[j,i]: Z[j,i]=z;FI[j,i]=f;B0[j,i]=w0;B1[j,i]=w1
    return Z,FI,B0,B1
def tri(F): 
    T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]); return T[(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]
class Cam:
    def __init__(s,eye,at,f,W,H,cx=.5,cy=.5,roll=0):
        s.eye=np.array(eye,float); w=np.array(at,float)-s.eye; w/=np.linalg.norm(w); u=np.cross(w,[math.sin(math.radians(roll)),math.cos(math.radians(roll)),0]); u/=np.linalg.norm(u); v=np.cross(u,w); s.M=np.stack([u,v,w]); s.f=f; s.W,s.H=W,H; s.cx,s.cy=cx*W,cy*H
    def __call__(s,V): q=(V-s.eye)@s.M.T; return np.stack([s.cx+s.f*q[:,0]/q[:,2],s.cy-s.f*q[:,1]/q[:,2],q[:,2]],1)
def interp(A,T,FI,B0,B1):
    m=FI>=0; t=T[FI[m]]; w0=B0[m][:,None];w1=B1[m][:,None]; A=A.reshape(len(A),-1); o=np.zeros(FI.shape+(A.shape[1],),np.float32); o[m]=A[t[:,0]]*w0+A[t[:,1]]*w1+A[t[:,2]]*(1-w0-w1); return o
