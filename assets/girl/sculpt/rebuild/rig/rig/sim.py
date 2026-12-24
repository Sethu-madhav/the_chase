"""skirt, hair, braids, fangs and bag: small chains of points that hang from her, with weight, stiffness and contact with legs, back and spear"""
import numpy as np
from numba import njit
from retarget import *
ch=np.load('rig/chains.npz')
CH=[]                                              # name of each bone in the chain, stiffness from top to tip, thickness
NS=len(ch['A'])
for c in range(NS): CH.append((['Skirt%02d_%d'%(c+1,k+1) for k in range(4)],(.15,.065,.034,.022),.012,0))
for c in range(4): CH.append((['Hair%d_%d'%(c+1,k+1) for k in range(3)],(.06,.022,.012),.016,1))
for n in('L_Front','L_Side','R_Front','R_Side'): CH.append((['Braid_%s_%d'%(n,k+1) for k in range(3)],(.03,.010,.006),.010,1))
for i in range(4): CH.append((['Fang%d'%(i+1)],(.045,),.018,2))
CH.append((['Bag'],(.12,),.020,2))
MX=5; NC=len(CH); IDX=-np.ones((NC,MX-1),int); STF=np.zeros((NC,MX)); THK=np.zeros(NC); KIND=np.zeros(NC,int); REST=np.zeros((NC,MX,3)); LEN=np.zeros((NC,MX-1)); PARB=np.zeros(NC,int); r_len=r_['len']
for c,(b,st,th,kd) in enumerate(CH):
    for k,n in enumerate(b):
        IDX[c,k]=BI[n]; STF[c,k+1]=st[k]; REST[c,k]=RP[BI[n]]; REST[c,k+1]=RP[BI[n]]+RR[BI[n]][:,1]*r_len[BI[n]]; LEN[c,k]=r_len[BI[n]]
    THK[c]=th; KIND[c]=kd; PARB[c]=PAR[BI[b[0]]]
NP=(IDX>=0).sum(1)
def cap(b,p,q,ra,rb,kinds): return (BI[b],p,q,ra,rb,kinds)     # contact shapes: two ends in the rest pose + sizes, which chains feel them
CAP=[]; ND=np.load('light/new.npz')['D']
for s,sg in(('L',1),('R',-1)):
    CAP+=[cap('Thigh.'+s,(sg*.094,-.006,.74),(sg*.112,-.004,.47),.082,.066,()),cap('Shin.'+s,(sg*.117,.006,.44),(sg*.146,.036,.15),.066,.046,())]
CAP+=[cap('Hips',(-.055,-.012,.80),(.055,-.012,.80),.098,.098,(0,2)),cap('UpperChest',(-.10,.030,1.195),(.10,.030,1.195),.070,.070,(1,)),cap('UpperChest',(-.055,.030,1.10),(.055,.030,1.10),.078,.078,(1,)),cap('Neck',(0,.016,1.27),(0,.004+ND[1],1.35+ND[2]),.043,.043,(1,)),cap('Pauldron.R',(-.112,.028,1.272),(-.20,.028,1.245),.058,.062,(1,)),cap('Shoulder.L',(.13,.028,1.235),(.16,.028,1.225),.052,.052,(1,)),cap('Spear',(-.932,0,.7),(-.932,0,1.35),.030,.030,(1,))]
CB=ar([c[0] for c in CAP]); CP=ar([c[1] for c in CAP],float); CQ=ar([c[2] for c in CAP],float); CR=ar([[c[3],c[4]] for c in CAP]); CK=ar([[k in c[5] for k in range(3)] for c in CAP])
NA,NT,T0,T1=24,16,-.18,1.06
def leg_tables():
    z=np.load('rig/lab.npz'); nm=[str(x) for x in z['names']]; V=np.load('rig/light.npz')['V_Girl']; V=V[np.isin(z['L'],[nm.index(k) for k in('trouser','khaki','wrap')])&(V[:,2]<.90)]; T=[]
    for s,sg in(('L',1),('R',-1)):
        for b,k in(('Thigh.'+s,'Shin.'+s),('Shin.'+s,'Foot.'+s)):
            a,e=RP[BI[b]],RP[BI[k]]; ax=e-a; ln=np.linalg.norm(ax); ax/=ln; X=unit(np.cross(ar([0,1.,0]),ax)); Y=np.cross(ax,X); W=V[V[:,0]*sg>.004]-a; t=W@ax/ln; an=np.arctan2(W@Y,W@X)%(2*np.pi); r=np.hypot(W@X,W@Y); tab=np.full((NT,NA),np.nan)
            for i in range(NT):
                for j in range(NA):
                    m=(np.abs(t-(T0+(T1-T0)*i/(NT-1)))<.05)&(np.abs((an-2*np.pi*j/NA+np.pi)%(2*np.pi)-np.pi)<.16)&(r<.125)
                    if m.sum()>3: tab[i,j]=np.percentile(r[m],90)
            for i in range(NT):                    # gaps: from the neighbours around, then along
                k_=~np.isnan(tab[i])
                if k_.sum()>4: q=np.nonzero(k_)[0]; tab[i]=np.interp(np.arange(NA),np.r_[q-NA,q,q+NA],np.tile(tab[i][q],3))
            for j in range(NA):
                q=np.nonzero(~np.isnan(tab[:,j]))[0]; tab[:,j]=np.interp(np.arange(NT),q,tab[q,j])
            T.append((BI[b],a,ax,X,Y,ln,tab))
    return T
LT=leg_tables(); LB=ar([t[0] for t in LT]); LA=ar([t[1] for t in LT]); LX=ar([[t[3],t[4],t[2]] for t in LT]); LL=ar([t[5] for t in LT]); LR=ar([t[6] for t in LT])
SM=[]                                              # places on the cloth that are tested: on the bones, between them, and between the columns
for c in range(NS):
    for k in range(1,5):
        for u in(0.,1/3,2/3):
            for h in(0.,.5): SM.append((c,(c+1)%NS,k,(1-u)*(1-h),u*(1-h),(1-u)*h,u*h))
def layers():                                      # inner layers of the skirt lie closer to the legs than its bones do: keep that much more distance
    V=np.load('rig/light.npz')['V_Skirt']; SK=ch['SK']; O=ar([0,0.]); az=np.arctan2(V[:,0],-V[:,1]); r=np.hypot(V[:,0],V[:,1]); out=[]
    for c,d,k,w0,w1,w2,w3 in SM:
        x=SK[c,k]*w0+SK[d,k]*w1+SK[c,k-1]*w2+SK[d,k-1]*w3; m=(np.abs((az-np.arctan2(x[0],-x[1])+np.pi)%(2*np.pi)-np.pi)<.20)&(np.abs(V[:,2]-x[2])<.03); out.append(np.clip(np.hypot(x[0],x[1])-np.percentile(r[m],4),.0,.045) if m.sum()>10 else 0.)
    return ar(out)+.005
SMd=layers(); SMi=ar([x[:3] for x in SM],int); SMw=ar([x[3:] for x in SM],float)
@njit(cache=True)
def legpush(x,M,o,ln,tab,thk,f):                 # -> how far to move x so that it is outside this leg
    q0=x[0]-o[0]; q1=x[1]-o[1]; q2=x[2]-o[2]; a=M[0,0]*q0+M[0,1]*q1+M[0,2]*q2; b=M[1,0]*q0+M[1,1]*q1+M[1,2]*q2; t=(M[2,0]*q0+M[2,1]*q1+M[2,2]*q2)/ln
    if t<T0 or t>T1: return 0.
    r=np.sqrt(a*a+b*b)+1e-9
    if r>.15: return 0.
    i=(t-T0)/(T1-T0)*(NT-1); i0=min(int(i),NT-2); fi=i-i0; j=(np.arctan2(b,a)%(2*np.pi))/(2*np.pi)*NA; j0=int(j)%NA; fj=j-int(j); j1=(j0+1)%NA; R=(tab[i0,j0]*(1-fj)+tab[i0,j1]*fj)*(1-fi)+(tab[i0+1,j0]*(1-fj)+tab[i0+1,j1]*fj)*fi+thk; d=R-r
    if d<=0: return 0.
    for q in range(3): f[q]=(M[0,q]*a+M[1,q]*b)/r*d
    return d
def fangs():                                       # which piece of cloth lies under each fang, and how far under it at rest
    I=[];W_=[]; SK=ch['SK']; A=ch['A']%(2*np.pi)
    for c in range(NC):
        if KIND[c]!=2: continue
        for h in(1.,.75):
            x=REST[c,0]*(1-h)+REST[c,1]*h; q=(np.arctan2(x[0],-x[1])%(2*np.pi))/(2*np.pi/NS); a=int(q)%NS; b=(a+1)%NS; u=q-int(q); fk_=(SK[a,0,2]-x[2])/(SK[a,0,2]-SK[a,1,2])
            if fk_<0: continue
            P0,P1=SK[a,0]*(1-fk_)+SK[a,1]*fk_,SK[b,0]*(1-fk_)+SK[b,1]*fk_; T=(SK[a,1]-SK[a,0])*(1-u)+(SK[b,1]-SK[b,0])*u; N=unit(np.cross(T,P1-P0)); d=float((x-P0*(1-u)-P1*u)@N); I.append((c,a,b)); W_.append((h,u,fk_,max(min(d,.045),.012)))
    return ar(I,int),ar(W_,float)
FGi,FGw=fangs()
@njit(cache=True)
def run(anchor,goal,c0,c1,CR,CK,STF,LEN,NP,THK,KIND,P0,NS,wind,sub,drag,seed,LM,LO,LL,LR,SMi,SMw,cloth,fang,FGi,FGw):
    T,NC,MX,_=goal.shape; P=P0.copy(); V=np.zeros_like(P); out=np.zeros_like(goal); dt=1./30/sub; np.random.seed(seed); nb=np.zeros((NS,MX)); f_=np.zeros(3); xx=np.zeros(3); M_=np.zeros((len(LL),3,3)); O_=np.zeros((len(LL),3))
    for c in range(NS):
        d=(c+1)%NS
        for k in range(MX): nb[c,k]=np.sqrt(((goal[0,c,k]-goal[0,d,k])**2).sum())
    for t in range(T):
        a=max(t-1,0)
        for s in range(sub):
            u=(s+1)/sub; O=P.copy()
            for j in range(len(LL)):
                M_[j]=LM[a,j]*(1-u)+LM[t,j]*u; O_[j]=LO[a,j]*(1-u)+LO[t,j]*u
                for q in range(3): M_[j,q]/=np.sqrt((M_[j,q]**2).sum())
            for c in range(NC):
                n=NP[c]; P[c,0]=anchor[a,c]*(1-u)+anchor[t,c]*u
                for k in range(1,n+1):
                    V[c,k,2]-=9.81*dt; vh=(anchor[t,c]-anchor[a,c])*30.; V[c,k]=(vh+(V[c,k]-vh)*np.exp(-drag[KIND[c]]*dt))*np.exp(-wind[KIND[c]]*dt); P[c,k]+=V[c,k]*dt
            for it in range(4):
                for c in range(NC):
                    n=NP[c]
                    for k in range(1,n+1):
                        g=goal[a,c,k]*(1-u)+goal[t,c,k]*u; P[c,k]+=(g-P[c,k])*STF[c,k]*.5
                for c in range(NS):                                  # neighbours in the skirt stay about as far apart as they were
                    d=(c+1)%NS
                    for k in range(1,NP[c]+1):
                        e=P[d,k]-P[c,k]; L=np.sqrt((e**2).sum())+1e-9; lo,hi=nb[c,k]*.75,nb[c,k]*1.25; q=0.
                        if L>hi: q=(L-hi)/L*.30
                        elif L<lo: q=(L-lo)/L*.30
                        P[c,k]+=e*q; P[d,k]-=e*q
                for c in range(NS):                                  # each strip swings in and out, hardly sideways
                    tn=(goal[a,(c+1)%NS,0]-goal[a,(c-1)%NS,0])*(1-u)+(goal[t,(c+1)%NS,0]-goal[t,(c-1)%NS,0])*u; tn=tn/np.sqrt((tn**2).sum())
                    for k in range(1,NP[c]+1):
                        g=goal[a,c,k]*(1-u)+goal[t,c,k]*u; ds=((P[c,k]-g)*tn).sum(); fr=.012*k
                        if ds>fr: P[c,k]-=tn*(ds-fr)*.30
                        elif ds<-fr: P[c,k]-=tn*(ds+fr)*.30
                for q in range(len(SMi)):                            # cloth against the real shape of the legs
                    c,d,k=SMi[q,0],SMi[q,1],SMi[q,2]; w0,w1,w2,w3=SMw[q,0],SMw[q,1],SMw[q,2],SMw[q,3]
                    for j in range(len(LL)):
                        for m in range(3): xx[m]=P[c,k,m]*w0+P[d,k,m]*w1+P[c,k-1,m]*w2+P[d,k-1,m]*w3
                        if legpush(xx,M_[j],O_[j],LL[j],LR[j],cloth[q],f_)>0:
                            g_=1./(w0*w0+w1*w1+(w2*w2+w3*w3 if k>1 else 0.))
                            if g_>2.2: g_=2.2
                            for m in range(3):
                                P[c,k,m]+=f_[m]*w0*g_; P[d,k,m]+=f_[m]*w1*g_
                                if k>1: P[c,k-1,m]+=f_[m]*w2*g_; P[d,k-1,m]+=f_[m]*w3*g_
                for q in range(len(FGi)):                            # fangs and bag lie on top of the cloth
                    c,c1_,c2_=FGi[q,0],FGi[q,1],FGi[q,2]; h,fu,fk_,dl=FGw[q,0],FGw[q,1],FGw[q,2],FGw[q,3]
                    A=P[c1_,0]*(1-fk_)+P[c1_,1]*fk_; B=P[c2_,0]*(1-fk_)+P[c2_,1]*fk_; T=(P[c1_,1]-P[c1_,0])*(1-fu)+(P[c2_,1]-P[c2_,0])*fu; H_=B-A; N=np.array([T[1]*H_[2]-T[2]*H_[1],T[2]*H_[0]-T[0]*H_[2],T[0]*H_[1]-T[1]*H_[0]]); N=N/(np.sqrt((N**2).sum())+1e-9); x=P[c,0]*(1-h)+P[c,1]*h; ds=((x-A*(1-fu)-B*fu)*N).sum()
                    if ds<dl: P[c,1]+=N*(dl-ds)/h
                for c in range(NC):
                    n=NP[c]
                    for j in range(len(CR)):
                        if not CK[j,KIND[c]]: continue
                        A=c0[a,j]*(1-u)+c0[t,j]*u; B=c1[a,j]*(1-u)+c1[t,j]*u; ab=B-A; ll=(ab**2).sum()
                        for k in range(1,n+1):
                            for m in range(2):                       # the point itself, then the middle of the piece above it
                                x=P[c,k] if m==0 else (P[c,k]+P[c,k-1])*.5; h=min(max(((x-A)*ab).sum()/ll,0.),1.); y=A+ab*h; e=x-y; L=np.sqrt((e**2).sum())+1e-9; r=CR[j,0]*(1-h)+CR[j,1]*h+THK[c]
                                if L<r:
                                    f=e/L*(r-L)
                                    if m==0 or k==1: P[c,k]+=f*(1. if m==0 else 1.6)
                                    else: P[c,k]+=f*.9; P[c,k-1]+=f*.6
                    P[c,0]=anchor[a,c]*(1-u)+anchor[t,c]*u
                    for k in range(1,n+1):
                        e=P[c,k]-P[c,k-1]; L=np.sqrt((e**2).sum())+1e-9; e=e/L
                        if KIND[c]==0:                               # a piece of skirt does not fold back on the piece above it
                            if k==1: r_=(goal[a,c,1]-goal[a,c,0])*(1-u)+(goal[t,c,1]-goal[t,c,0])*u; lim=-.25
                            else: r_=P[c,k-1]-P[c,k-2]; lim=.45
                            r_=r_/np.sqrt((r_**2).sum()); cs=(e*r_).sum()
                            if cs<lim: q_=e-r_*cs; q_=q_/(np.sqrt((q_**2).sum())+1e-9); e=r_*lim+q_*np.sqrt(1-lim*lim)
                        P[c,k]=P[c,k-1]+e*LEN[c,k-1]
                    for k in range(1,n+1):
                        if P[c,k,2]<.02: P[c,k,2]=.02
            for c in range(NC):
                for k in range(1,NP[c]+1):
                    V[c,k]=(P[c,k]-O[c,k])/dt; sp=np.sqrt((V[c,k]**2).sum())
                    if sp>9: V[c,k]*=9/sp
                    if KIND[c]!=1:
                        vh=(anchor[t,c]-anchor[a,c])*30.; sp=np.sqrt(((V[c,k]-vh)**2).sum())
                        if sp>3.5: V[c,k]=vh+(V[c,k]-vh)*3.5/sp
        out[t]=P
    return out
def carry(G,P,b,x): return P[:,b]+np.einsum('nij,...j->n...i',G[:,b]@RR[b].T,ar(x)-RP[b]) if ar(x).ndim==1 else P[:,b][:,None]+np.einsum('nij,mj->nmi',G[:,b]@RR[b].T,ar(x)-RP[b])
def simulate(G,P,sub=12,drag=(8.,3.,5.),air=(1.3,1.,.4),fang=.040):
    n=len(G); goal=np.zeros((n,NC,MX,3))
    for c in range(NC): goal[:,c]=carry(G,P,PARB[c],REST[c])
    c0=np.stack([carry(G,P,CB[j],CP[j]) for j in range(len(CAP))],1); c1=np.stack([carry(G,P,CB[j],CQ[j]) for j in range(len(CAP))],1)
    D=np.swapaxes(G[:,LB]@np.swapaxes(RR[LB],-1,-2),-1,-2); LM=np.einsum('jab,njbc->njac',LX,D); LO=P[:,LB]
    out=run(goal[:,:,0].copy(),goal,c0,c1,CR,CK,STF,LEN,NP,THK,KIND,goal[0].copy(),NS,ar(air,float),sub,ar(drag,float),1,LM,LO,LL,LR,SMi,SMw,SMd,fang,FGi,FGw)
    HD=G[:,BI['Hips']]@RR[BI['Hips']].T; hp=P[:,BI['Hips']]; k_=KIND!=1; q=np.einsum('nji,ncmj->ncmi',HD,out[:,k_]-hp[:,None,None]); q=gaussian_filter1d(q,.8,axis=0,mode='nearest'); q=np.einsum('nij,ncmj->ncmi',HD,q)+hp[:,None,None]; q[:,:,0]=out[:,k_][:,:,0]; out[:,k_]=q
    for c in range(NC):                            # turn each bone to follow its points
        for k in range(NP[c]):
            b=IDX[c,k]; p=PARB[c] if k==0 else IDX[c,k-1]; base=G[:,p]@RR[p].T; d0=np.einsum('nij,j->ni',base,RR[b][:,1]); d1=out[:,c,k+1]-out[:,c,k]; G[:,b]=between(d0,d1)@base@RR[b]
    return G,out
