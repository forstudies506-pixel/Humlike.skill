"""Tape-measure the mannequin: scale it to a chosen height and read girths in cm."""
from body import *
from scipy.spatial import ConvexHull
ids=np.isin(G,['body']); FF=F[ids]
def girth(V,W_dom,p,ax,mask,lim=99):
    E=np.concatenate([FF[:,[i,(i+1)%4]] for i in range(4)]); d=(V-p)@ax; a,b=E[:,0],E[:,1]; k=(d[a]*d[b]<0)&mask[a]&mask[b]; t=d[a][k]/(d[a][k]-d[b][k]); Q=V[a][k]+(V[b][k]-V[a][k])*t[:,None]
    u=np.cross(ax,[.3,.2,.9]); u/=np.linalg.norm(u); v=np.cross(ax,u); q=np.stack([(Q-p)@u,(Q-p)@v],1); q=q[np.hypot(*q.T)<lim]
    if len(q)<4: return 0,0
    return ConvexHull(q).area, np.ptp(Q[:,0])
_E=np.unique(np.sort(np.stack([FF,np.roll(FF,-1,1)],-1).reshape(-1,2),1),axis=0)
def standing(V,Wt,H0,lo):
    """legs swung together about the true hip joints, as in a body survey, so hip width is not the width of a straddle"""
    P=V.copy()
    for s,k in(('L',1),('R',-1)):
        w=sum(Wt[:,r.ix[n]] for n in r.ix if n.endswith('.'+s) and (n[:8] in('upperleg','lowerleg') or n[:4]in('foot','toe1','toe2','toe3','toe4','toe5'))); h=np.array([k*.049*H0,lo+.514*H0,0]); a=r.head['foot.'+s]-h; t=np.array([k*.032*H0,a[1]+h[1],0])-h; d=math.atan2(t[0],-t[1])-math.atan2(a[0],-a[1]); c,q=math.cos(d),math.sin(d); e=V-h; P+=w[:,None]*(np.stack([c*e[:,0]-q*e[:,1],q*e[:,0]+c*e[:,1],e[:,2]],1)-e)
    return P
def callipers(P,mask,y):
    d=P[:,1]-y; e=_E[(d[_E[:,0]]*d[_E[:,1]]<0)&mask[_E].all(1)]; t=(d[e[:,0]]/(d[e[:,0]]-d[e[:,1]]))[:,None]; Q=P[e[:,0]]+(P[e[:,1]]-P[e[:,0]])*t; return (np.ptp(Q[:,0]),np.ptp(Q[:,2])) if len(Q)>3 else (0,0)
def tape(V,cm=C['height_cm'],show=True):
    r.fit(V); Wt=r.matrix(len(V)); wb=lambda f:sum(Wt[:,r.ix[n]] for n in r.ix if f(n)); used=np.zeros(len(V),bool); used[np.unique(FF)]=1
    top,bot=V[used][:,1].max(),V[used][:,1].min(); k=cm/(top-bot); arm=(wb(lambda n:n[:8]in('upperarm','lowerarm') and n.endswith('.L'))>.35)&used; leg=(wb(lambda n:n[:8] in('upperleg','lowerleg') and n.endswith('.L'))>.35)&used; tor=(wb(lambda n:n[:8]in('upperarm','lowerarm') or n[:5]in('wrist','finge','metac'))<.35)&used
    H_,T_=r.head,r.tail; U=lambda v:v/np.linalg.norm(v); o={}
    def limb(a,b,m,t0,t1,fn=max): ax=U(b-a); return fn(girth(V,None,a+(b-a)*t,ax,m,1.6)[0] for t in np.linspace(t0,t1,9))*k
    a,b,c=H_['upperarm01.L'],H_['lowerarm01.L'],H_['wrist.L']; o['upper arm girth']=limb(a,b,arm,.45,.75); o['forearm girth']=limb(b,c,arm,.10,.40); wm=used&(wb(lambda n:(n[:5]in('lower','wrist','metac')) and n.endswith('.L') and 'leg' not in n)>.5); o['wrist girth']=limb(b,c,wm,.88,.98,min)
    a2,b2,c2=H_['upperleg01.L'],H_['lowerleg01.L'],H_['foot.L']; o['thigh girth']=limb(a2,b2,leg,.18,.40); o['calf girth']=limb(b2,c2,leg,.15,.45); Y=np.array([0,1.,0]); 
    o['neck girth']=min(girth(V,None,np.array([0,y,.1]),Y,used&(wb(lambda n:n[:4]in('neck','head') or n=='spine01')>.5),1.3)[0] for y in np.linspace(H_['neck01'][1],H_['neck03'][1]+.3,8))*k
    ch=[(girth(V,None,np.array([0,y,0]),Y,tor)[0]*k,y) for y in np.linspace(H_['spine03'][1]-.8,H_['upperarm01.L'][1]-.4,26)]; o['chest girth']=max(ch)[0]; o['waist girth']=min(girth(V,None,np.array([0,y,0]),Y,tor)[0]*k for y in np.linspace(H_['spine05'][1]+.3,H_['spine03'][1]+.6,16)); o['hip girth']=max(girth(V,None,np.array([0,y,0]),Y,used&tor)[0]*k for y in np.linspace(H_['upperleg01.L'][1]-.7,H_['upperleg01.L'][1]+.3,8))
    H0=top-bot; Q=standing(V,Wt,H0,bot); hb=[callipers(Q,tor,bot+q*H0) for q in np.linspace(.475,.535,9)]; o['hip breadth']=np.mean([callipers(Q,tor,bot+q*H0)[0] for q in(.500,.510,.520)])*k; o['breadth above the hip joint']=callipers(Q,tor,bot+.557*H0)[0]*k; o['breadth at the hip bone']=callipers(Q,tor,bot+.595*H0)[0]*k; o['hip depth']=max(q[1] for q in hb)*k; wb_=[callipers(Q,tor,bot+q*H0) for q in np.linspace(.585,.665,11)]; j=int(np.argmin([q[0] for q in wb_])); o['waist breadth']=wb_[j][0]*k; o['waist depth']=wb_[j][1]*k; o['chest breadth']=max(callipers(Q,tor,bot+q*H0)[0] for q in np.linspace(.70,.75,5))*k
    m_=tor&(np.abs(V[:,0])<.012*H0)&(V[:,1]>bot+.42*H0)&(V[:,1]<bot+.56*H0); o['crotch height']=(V[m_][:,1].min()-bot)*k
    o['shoulder breadth (joints)']=np.linalg.norm(H_['upperarm01.L']-H_['upperarm01.R'])*k; m=used&(np.abs(V[:,1]-H_['upperarm01.L'][1]+.3)<.35); o['shoulder breadth (outside)']=np.ptp(V[m&(np.abs(V[:,0])<3.6)][:,0])*k
    o['upper arm length']=np.linalg.norm(b-a)*k; o['forearm length']=np.linalg.norm(c-b)*k; o['hand length']=np.linalg.norm(T_['finger3-3.L']-c)*k; o['thigh length']=np.linalg.norm(b2-a2)*k; o['shin length']=np.linalg.norm(c2-b2)*k; nk=used&(np.abs(V[:,0])<.25)&(V[:,1]>bot+.80*(top-bot))&(V[:,2]>.045*(top-bot)); o['head height']=(top-V[nk][:,1].min())*k if nk.any() else np.nan
    if show: 
        for n,v in o.items(): print(f'{n:28s}{v:7.1f} cm   {v/cm:.3f} H')
    return o,k
if __name__=='__main__': tape(V)
