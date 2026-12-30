"""Callipers for the pelvis. Stands the body to attention, heels together, the way anthropometric surveys measure,
then compares breadths and heights with real people. Girth alone cannot catch a pelvis that is too flat and wide."""
from pose import *
from cfg import fem
# medians of 4,082 men and 1,986 women (ANSUR II), as shares of standing height
REF=dict(male=dict(hip=.196,waist=.185,depth=.140,crotch=.481,troch=.512,shoulder=.290),female=dict(hip=.217,waist=.183,depth=.142,crotch=.479,troch=.518,shoulder=.276))[C['sex']]
_arm=sum(W2_[:,r.ix[n]] for n in r.ix if n[:8] in('upperarm','lowerarm') or n[:5] in('wrist','finge','metac'))
_mid=np.abs(V2c[:,0])
def attention():
    c=stance(dict(spine=(0,0,0),neck=(0,0,0),root=(0,0,0),shift=(0,0,0),weight='both',reach=.9985,legR=dict(ank=(-.62,-7.38,-.1),yaw=-8),legL=dict(ank=(.62,-7.38,-.1),yaw=8))); return build(c)
def profile(P,m=None):
    """breadth and depth at each height, from cut edges so thin rows of points cannot mislead"""
    E=np.unique(np.sort(np.stack([F2r,np.roll(F2r,-1,1)],-1).reshape(-1,2),1),axis=0); k=(_arm<.30); E=E[k[E].all(1)]; ys=np.arange(-3.,6.6,.08); o=[]
    for q in ys:
        d=P[:,1]-q; e=E[(d[E[:,0]]*d[E[:,1]]<0)]; t=(d[e[:,0]]/(d[e[:,0]]-d[e[:,1]]))[:,None]; Q=P[e[:,0]]+(P[e[:,1]]-P[e[:,0]])*t; o.append((np.ptp(Q[:,0]),np.ptp(Q[:,2]),np.abs(Q[:,0]).min()))
    return ys,np.array(o)
def survey(P,ps=None,show=True,label=''):
    ys,o=profile(P); hj=(ps.P['upperleg01.L'][1] if ps else r.head['upperleg01.L'][1]); H_=19.69; h=lambda q:(q+8.196)/H_
    m=(np.abs(P[:,0])<.24)&(_arm<.3)&(_mid<.12)&(P[:,1]<hj+.3)&(P[:,1]>hj-2.); cr=P[m][:,1].min()       # the crotch: lowest point of the centre line
    a=(ys>hj-1.1)&(ys<hj+1.0); i=np.where(a)[0][o[a,0].argmax()]; b=(ys>hj+.9)&(ys<hj+3.6); j=np.where(b)[0][o[b,0].argmin()]; d=o[(ys>cr)&(ys<hj+1.),1].max()
    s=dict(hip=o[i,0]/H_,hip_at=h(ys[i]),waist=o[j,0]/H_,waist_at=h(ys[j]),depth=d/H_,crotch=h(cr))
    if show: print(f'  {label:12s} hip {s["hip"]:.3f} (real {REF["hip"]}) at {s["hip_at"]:.3f}   waist {s["waist"]:.3f} (real {REF["waist"]}) at {s["waist_at"]:.3f}   depth {s["depth"]:.3f} ({REF["depth"]})   crotch {s["crotch"]:.3f} ({REF["crotch"]})   hip/waist {s["hip"]/s["waist"]:.2f} ({REF["hip"]/REF["waist"]:.2f})')
    return s,ys,o
if __name__=='__main__':
    ps=attention(); print(C['name'],C['sex'],C['build']); 
    for n,P in(('tuned',V2r),('muscled',V2d)): survey(ps.skin(P,W2_),ps,label=n)
