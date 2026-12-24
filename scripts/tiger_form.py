"""The tiger's body for the painting: the old bulk, smoothed, plus a broad head (wide muzzle, spread ears, heavy cheeks) and slung shoulders. Standing pose, cm."""
import numpy as np
from tiger_shape import bulk,lengthen,shifts,weld_normals,MID,ss,nrm,seg
def smooth_field(d,st,tri,keep,n=14):
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); m=w.max()+1; c=np.bincount(w,minlength=m)[:,None]; D=np.zeros((m,3)); np.add.at(D,w,d); D/=c; K=np.zeros(m); np.add.at(K,w,keep); K=(K/c[:,0])[:,None]; D0=D.copy()
    e=np.unique(np.sort(w[np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])],1),axis=0); e=e[e[:,0]!=e[:,1]]; deg=np.maximum(np.bincount(e.ravel(),minlength=m),1)[:,None]
    for _ in range(n): G=np.zeros_like(D); np.add.at(G,e[:,0],D[e[:,1]]); np.add.at(G,e[:,1],D[e[:,0]]); D=.35*D+.65*G/deg
    return (D*(1-K)+D0*K)[w]
def form(d):
    st=d['stand']; tri=d['tri']; W=d['W'].astype(np.float64); W/=W.sum(1,keepdims=True); names=[str(n) for n in d['names']]; bn=[str(b) for b in d['bn']]; bh=dict(zip(bn,d['bh'])); ws=lambda *k:W[:,[any(q in n for q in k) for n in names]].sum(1)
    sn,tone=bulk(st,tri,W,names,bh); hd=ws('Head','Bone0','Ponytail'); keep=np.clip(hd*1.5-.4,0,1); D=smooth_field(sn-st,st,tri,keep); sn=st+D+lengthen(st,W,names,bn,d['bh'],d['par'])
    # broad, level shoulders
    q=np.exp(-((sn[:,0]+8)/22)**2)*ss(88,104,sn[:,2])*(1-hd); u_=sn[:,1]-MID; sn=sn+np.stack([0*q,np.sign(u_)*3.2*ss(3,12,np.abs(u_))*q,-2.6*np.exp(-(u_/6)**2)*q+1.2*np.exp(-((np.abs(u_)-12)/6)**2)*q],1)
    # the painted tail is half as thick again
    sh=d['bh']+shifts(d['bh'],d['par'],bn); T=[sh[next(i for i,b in enumerate(bn) if b.startswith('Bip01 '+k))] for k in ('Tail_','Tail1','Tail2','Tail3')]; T.append(T[-1]+(T[-1]-T[-2])*1.7); best=np.full(len(sn),1e9); c=sn.copy(); al=np.zeros(len(sn)); L0=0.
    for a_,b_ in zip(T[:-1],T[1:]):
        l=np.linalg.norm(b_-a_); t=np.clip((sn-a_)@(b_-a_)/l**2,0,1); q_=a_+t[:,None]*(b_-a_); e=np.linalg.norm(sn-q_,axis=1); m=e<best; best=np.where(m,e,best); c[m]=q_[m]; al=np.where(m,L0+t*l,al); L0+=l
    sn=sn+(sn-c)*((-.10+.56*ss(10,62,al))*ss(.3,.9,ws('Bip01 Tail','TailNub'))*ss(2,8,al))[:,None]
    # full haunches: thigh and hip read as one mass
    th=ws('Thigh')*.9+ws('Pelvis')*.35; hq=np.clip(th,0,1)*np.exp(-((sn[:,2]-80)/20)**2)*np.exp(-((sn[:,0]-78)/20)**2); u_=sn[:,1]-MID; dq=np.zeros_like(sn); dq[:,1]=np.sign(u_)*4.6*ss(3,11,np.abs(u_))*hq; dq[:,2]=1.8*hq; sn=sn+smooth_field(dq,st,tri,np.zeros(len(st)),6)
    # ---- head, in cm from the middle between the eyes (eyes at x=-93.5, z=106) ----
    x,u,z=-(sn[:,0]+93.5),sn[:,1]-MID,sn[:,2]-106; a=np.abs(u); sg=np.sign(u); ear=ws('Ponytail'); H=hd*(1-ear); jaw=ws('Bone01')
    muz=ss(-3,7,x)*ss(1,-7,z); d_=np.zeros_like(sn)
    d_[:,1]+=H*u*.26*muz                                                # broad muzzle and nose
    d_[:,0]-=H*(1.6*ss(3.5,9,a)*ss(14,9,a)*np.exp(-((z+15)/6)**2)*ss(2,9,x))   # full whisker pads
    ck=ss(3,-12,x)*np.exp(-((z+2)/12)**2)*ss(6,15,a); d_[:,1]+=H*sg*3.6*ck; jl=ss(4,-6,x)*np.exp(-((z+25)/9)**2)*ss(7,14,a); d_[:,1]-=H*sg*3.2*jl; d_[:,2]+=H*1.6*jl     # cheeks
    d_[:,1]+=H*sg*1.6*ss(3,13,z)*ss(5,13,a)                             # wide flat skull
    d_[:,2]+=H*1.3*np.exp(-((z-4.5)/3.2)**2)*np.exp(-((a-9)/5)**2)*ss(-6,1,x); d_[:,0]-=H*1.5*np.exp(-((z-4)/3)**2)*np.exp(-((a-8.5)/5)**2)*ss(-8,0,x)      # heavy brow over the eyes
    er=np.hypot(a-10,z); lid=np.exp(-((a-10+0*z)/4.6)**2)*np.exp(-((z-3.2)/2.0)**2)*ss(-8,0,x); d_[:,2]-=H*lid*(1.15-.05*(a-10)); d_[:,0]-=H*lid*.7      # heavy upper lids
    d_[:,2]-=jaw*1.5*ss(0,10,x); d_[:,1]+=jaw*u*.10
    for s in (-1,1):                                                    # ears: further apart, lower, a bit smaller, opened outwards
        q=(sg==s)*ear; c=np.average(sn,axis=0,weights=q*(sn[:,2]<118)+1e-9); r=sn-c; th=np.radians(-s*16); R=np.array([[1,0,0],[0,np.cos(th),-np.sin(th)],[0,np.sin(th),np.cos(th)]]); d_+=(q[:,None])*((r*[1.,1.0,1.02])@R.T-r+[1.5,s*2.6,3.8])
    base=np.exp(-(np.hypot(a-15,(z-11)/1.1)/6)**2)*H; d_[:,1]+=sg*2.6*base*0+0
    ev=np.zeros(len(st)); eyv=((d['uv'][d['triloop']].mean(1)[:,0]>.485)&(d['uv'][d['triloop']].mean(1)[:,0]<.575)&(d['uv'][d['triloop']].mean(1)[:,1]<.085)); ev[np.unique(tri[eyv])]=1; d_[ev>0]=0; keep2=ev; d_=smooth_field(d_,st,tri,keep2,3); sn=sn+d_
    # the dewclaw bump on the inside of the wrist, tucked in; loose slivers of the old model folded away
    dd=np.zeros_like(sn)
    for nm,c0,k in (('L Hand',-5.8,1),('R Hand',18.1,-1)): v=(sn[:,1]-c0)*k; g_=ss(.4,.8,ws(nm))*ss(2.5,4.5,sn[:,2])*ss(18,15,sn[:,2])*ss(-42,-39,sn[:,0])*ss(-24,-27,sn[:,0]); dd[:,1]+=-k*np.clip(v-5.6,0,None)*.88*g_
    sn=sn+smooth_field(dd,st,tri,np.zeros(len(st)),1)
    for q in 'LR':
        J=lambda k:sh[next(i for i,b in enumerate(bn) if f'{q} {k}' in b)]; el_,wr_=J('Forearm'),J('Hand'); w_=ws(f'{q} Hand',f'{q} Finger'); f_=ws(f'{q} Forearm'); t=np.clip((sn-el_)@(wr_-el_)/((wr_-el_)@(wr_-el_)),0,1.1); ax=el_+t[:,None]*(wr_-el_); m=np.array([1.,1,.35]); k_=np.average(sn,axis=0,weights=w_+1e-9); dd=w_[:,None]*(sn-[wr_[0],k_[1],wr_[2]])*[.10,.12,.0]+(.44*ss(.25,1.,t)*f_)[:,None]*(sn-ax)*m+(.34*ws(f'{q} Hand')*ss(4,10,sn[:,2]))[:,None]*(sn-[k_[0]+4,k_[1],0])*[1.,1.,0]; dd[:,2]+=2.2*w_*ss(4,9,sn[:,2])*ss(17,11,sn[:,2]); sn=sn+smooth_field(dd,st,tri,np.zeros(len(st)),3)
        # toes: short, thick and close together
        g_=ws(f'{q} Finger'); c_=np.average(sn,axis=0,weights=g_+1e-9); lx=wr_[0]-sn[:,0]; tp=np.where((g_>.8)&(lx>np.quantile(lx[g_>.8],.72)))[0]; yk=np.quantile(sn[tp,1],[.1,.37,.63,.9])
        for _ in range(12): j_=np.abs(sn[tp,1][:,None]-yk).argmin(1); yk=np.array([sn[tp[j_==k_],1].mean() if (j_==k_).any() else yk[k_] for k_ in range(4)])
        own=yk[np.abs(sn[:,1][:,None]-yk).argmin(1)]; f1=ss(3,11,lx)*g_; e_=np.zeros_like(sn); e_[:,1]=(own-c_[1])*-.36*f1; e_[:,0]=.30*np.clip(lx-6,0,None)*g_; e_[:,2]=.8*g_*ss(4,8,sn[:,2])*ss(5,10,lx); sn=sn+smooth_field(e_,st,tri,np.zeros(len(st)),6)
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); e=w[np.r_[tri[:,[0,1]],tri[:,[1,2]]]]; n=w.max()+1; k,l=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(n,n)),False); L=l[w]
    for i in range(k):
        m=L==i
        if (m.sum()<=7 and sn[m,0].mean()>-80) or (m.sum()==117 and sn[m,0].mean()<-95): sn[m]=[-10,MID,75]      # slivers, and the old blunt teeth
    # claws drawn in, as on a cat that walks softly
    cu=d['uv'][d['triloop']].mean(1); ct=tri[(cu[:,0]>.215)&(cu[:,0]<.305)&(cu[:,1]>.875)&(cu[:,1]<.985)]; wc=w[ct]; k,l=connected_components(coo_matrix((np.ones(2*len(wc)),(wc[:,[0,1]].ravel(),np.c_[wc[:,1],wc[:,2]].ravel())),(n,n)),False); lc=l[w]; iv=np.unique(ct)
    for i in np.unique(lc[iv]): m=iv[lc[iv]==i]; m=np.where(np.isin(w,w[m]))[0]; back=m[sn[m,0]>=np.quantile(sn[m,0],.7)]; sn[m]=sn[back].mean(0)+(sn[m]-sn[m].mean(0))*.12+[.8,0,0]
    return sn,tone

def patches(st,tri,W,names):
    """the old model is open across the knuckles and at the dewclaws: triangles (vertex numbers) that close those holes, smallest area first"""
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); T=w[tri]; e=np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]; u,ix,c=np.unique(np.sort(e,1),axis=0,return_index=True,return_counts=True); b=e[ix[c==1]]; rep=np.zeros(w.max()+1,int); rep[w]=np.arange(len(w)); nx={}
    for a_,b_ in b: nx.setdefault(a_,[]).append(b_)
    paw=W[:,[any(k in g for k in ('Hand','Finger','Foot','Toe')) for g in names]].sum(1); out=[]; loops=[]; path=[]; on={}
    for a0 in list(nx):                                                # follow the rim; whenever the walk meets itself, one hole is complete
        cur=a0; path=[]; on={}; grp=[]
        while True:
            if cur in on: k=on[cur]; grp.append(path[k:]); [on.pop(x) for x in path[k:]]; path=path[:k]
            on[cur]=len(path); path.append(cur)
            if not nx.get(cur): break
            cur=nx[cur].pop()
        tot=sum(map(len,grp)); loops+=[g_ for g_ in grp if len(g_)>6 and (tot>36 or (len(grp)==1 and tot>31))]
    for L in loops:
        v=rep[L]
        if paw[v].mean()<.5: continue
        P=st[v]; n=len(v); C=np.zeros((n,n)); K=np.zeros((n,n),int)       # minimal-area triangulation of the loop
        for g in range(2,n):
            for i in range(n-g):
                j=i+g; k=np.arange(i+1,j); ar=np.linalg.norm(np.cross(P[k]-P[i],P[j]-P[i]),axis=1)+C[i,k]+C[k,j]; m=ar.argmin(); C[i,j]=ar[m]; K[i,j]=k[m]
        S=[(0,n-1)]
        while S:
            i,j=S.pop()
            if j-i<2: continue
            k=K[i,j]; out.append((v[i],v[j],v[k])); S+=[(i,k),(k,j)]
    return np.array(out,int)

def melt(sn,st,TF,PT,n=14):
    """smooths the step where the toes meet the hand"""
    _,w=np.unique(np.round(st,3),axis=0,return_inverse=True); w=w.ravel(); m=w.max()+1; X=np.zeros((m,3)); X[w]=sn; k=np.zeros(m); k[w[np.unique(PT)]]=1; e=np.unique(np.sort(w[np.concatenate([TF[:,[0,1]],TF[:,[1,2]],TF[:,[2,0]]])],1),axis=0); e=e[e[:,0]!=e[:,1]]; deg=np.maximum(np.bincount(e.ravel(),minlength=m),1)
    def av(a): g=np.zeros_like(a); np.add.at(g,e[:,0],a[e[:,1]]); np.add.at(g,e[:,1],a[e[:,0]]); return (g.T/deg).T
    for _ in range(4): k=np.maximum(k,.80*av(k))
    k=np.clip(k*1.3,0,1)[:,None]
    for _ in range(n): X=X+.6*k*(av(X)-X)
    return X[w]
