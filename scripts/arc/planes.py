"""Sculpts a smooth mesh into clear angular planes. groups() decides the planes on the resting shape (so they stay the same in every frame), cut() moves the points of any pose onto them."""
import os,ctypes,subprocess,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); F=np.float32
def _lib():
    so,c=H+'/__pycache__/planes.so',H+'/planes.cpp'
    if not os.path.exists(so) or os.path.getmtime(so)<os.path.getmtime(c): os.makedirs(H+'/__pycache__',exist_ok=True); subprocess.check_call(['c++','-O3','-march=native','-ffast-math','-std=c++17','-shared','-fPIC',c,'-o',so])
    return ctypes.CDLL(so)
LIB=_lib(); p_=lambda a:a.ctypes.data_as(ctypes.c_void_p); c_=lambda a,t:np.ascontiguousarray(a,t)
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def tris(V,T): a,b,c=V[T[:,0]],V[T[:,1]],V[T[:,2]]; n=np.cross(b-a,c-a); l=np.linalg.norm(n,axis=1); return (a+b+c)/3,n/np.maximum(l,1e-12)[:,None],l/2
def neighbours(T):
    n=len(T); e=np.sort(np.stack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1).reshape(-1,2),1); key=e[:,0].astype(np.int64)*(T.max()+1)+e[:,1]; o=np.argsort(key,kind='stable'); k=key[o]; same=np.nonzero(k[1:]==k[:-1])[0]; nb=np.full(n*3,-1,np.int32); a,b=o[same],o[same+1]; nb[a]=b//3; nb[b]=a//3; return nb.reshape(-1,3)
def soften(V,T,n,N=None):
    """averages triangle normals a little, so that pores and folds do not decide the planes"""
    nb=neighbours(T); m=N.copy()
    for _ in range(n): s=m.copy(); [np.add(s,np.where(nb[:,j:j+1]>=0,m[np.maximum(nb[:,j],0)],0),out=s) for j in range(3)]; m=nrm(s)
    return m,nb
def groups(V,T,size,seeds=(),mirror=False,smooth=12,sizeat=None,only=None,rng=None,it=10,near=3.2,most=60000):
    """size = wanted plane width (cm); sizeat(P) scales it locally; seeds = hand-placed planes (x,y,z)"""
    rng=rng or np.random.default_rng(4); c,n,a=tris(V.astype(float),T); n,nb=soften(V,T,smooth,n); s=sizeat(c) if sizeat else np.ones(len(c)); q,m=c.copy(),n.copy()
    if mirror: f=np.where(q[:,0]<0,-1.,1.); q[:,0]*=f; m[:,0]*=f
    w=a/(size*s)**2; X=np.concatenate([m,q/(size*near)],1); r=w*(only(c) if only else 1.); k=int(max(3,r.sum()/(2 if mirror else 1))); pick=rng.choice(len(X),k,p=r/r.sum()); C=X[pick]
    if len(seeds):
        i=np.array([np.argmin(((q-np.array(z))**2).sum(1)) for z in seeds]); C=np.concatenate([X[i],C]); k=len(C)
    X,C,w=c_(X,F),c_(C,F),c_(w,F); L=np.empty(len(X),np.int32); 
    if len(X)>most: z=rng.choice(len(X),most,replace=False); Xs,ws,Ls=c_(X[z],F),c_(w[z],F),np.empty(most,np.int32); LIB.km(most,6,p_(Xs),p_(ws),k,p_(C),it,p_(Ls)); it=0          # big models: settle the planes on a sample
    LIB.km(len(X),6,p_(X),p_(w),k,p_(C),it,p_(L))
    if mirror: mid=np.abs(C[:,0])<.30; L=np.where(mid[L],L*2,L*2+(c[:,0]<0)).astype(np.int32)      # planes on the middle line stay in one piece
    nb=c_(nb,np.int32); L=c_(L,np.int32); LIB.tidy(len(L),p_(nb),p_(L),10); _,L=np.unique(L,return_inverse=True); return c_(L,np.int32),nb
def _frame(V,T):
    """a small coordinate frame on every point"""
    c,n,a=tris(V,T); n=n*a[:,None]; m=len(V); N=nrm(np.stack([np.bincount(T.ravel(),np.repeat(n[:,j],3),minlength=m) for j in range(3)],1)); e=np.zeros_like(V); e[T[:,0]]=V[T[:,1]]-V[T[:,0]]; e[T[:,1]]=V[T[:,2]]-V[T[:,1]]; e[T[:,2]]=V[T[:,0]]-V[T[:,2]]; t=nrm(e-(e*N).sum(1,keepdims=True)*N); return np.stack([t,np.cross(N,t),N],1)
def plan(R,T,L,k=.9,pull=.004,it=260,bevel=2):
    """cuts the planes into the resting shape R once. Returns, in the small frames of the points: how every point moves, where every triangle should face"""
    R=c_(R,F); T=c_(T,np.int32); k=np.broadcast_to(k,(len(R),)).astype(float); K=L.max()+1; c,n,a=tris(R.astype(float),T); P=nrm(np.stack([np.bincount(L,n[:,e]*a,minlength=K) for e in range(3)],1))[L]; kf=k[T].mean(1)[:,None]; Nt=nrm(n*(1-kf)+P*kf)
    if bevel: Nt=soften(R,T,bevel,Nt)[0]
    Nt=c_(Nt,F); Q=c_(R.copy(),F); e=c_(np.where(k<.05,1.,pull),F); LIB.fit(len(Q),p_(R),p_(Q),len(T),p_(T),p_(Nt),p_(e),it); A_=_frame(R.astype(float),T); return np.einsum('nij,nj->ni',A_,Q.astype(float)-R).astype(F),np.einsum('nij,nj->ni',A_[T[:,0]],Nt.astype(float)).astype(F)
def pose(V,T,d,m):
    """carries a plan over to any pose V. d may be None (only the directions change)"""
    B=_frame(V.astype(float),T); V2=V if d is None else (V+np.einsum('nji,nj->ni',B,d)).astype(F); return V2,nrm(np.einsum('nji,nj->ni',B[T[:,0]],m)).astype(F)
def cut(R,V,T,L,k=.9,pull=.004,it=260,bevel=2):
    """both in one go: points of the pose V on the planes of the resting shape R, wanted direction per triangle"""
    d,m=plan(R,T,L,k,pull,it,bevel); return pose(V,T,d,m)
