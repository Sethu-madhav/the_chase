"""numba rasteriser helpers"""
import numpy as np
from numba import njit
@njit(cache=True,fastmath=True)
def zbuf(P,F,W,H,flip):              # P: px,py,depth(larger = nearer) ; returns face id and barycentrics
    fid=np.full((H,W),-1,np.int32); z=np.full((H,W),-1e9,np.float32); bc=np.zeros((H,W,2),np.float32)
    for i in range(len(F)):
        a=P[F[i,0]];b=P[F[i,1]];c=P[F[i,2]]
        D=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if D==0: continue
        x0=max(0,int(np.ceil(min(a[0],b[0],c[0])))); x1=min(W-1,int(np.floor(max(a[0],b[0],c[0])))); y0=max(0,int(np.ceil(min(a[1],b[1],c[1])))); y1=min(H-1,int(np.floor(max(a[1],b[1],c[1]))))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/D; v=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/D
                if u<-1e-6 or v<-1e-6 or u+v>1+1e-6: continue
                d=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
                if d>z[y,x]: z[y,x]=d; fid[y,x]=i; bc[y,x,0]=u; bc[y,x,1]=v
    return fid,bc,z
def vnorm(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N=np.stack([np.bincount(F.ravel(),np.repeat(n[:,k],3),len(V)) for k in range(3)],1); return N/np.maximum(np.linalg.norm(N,axis=1),1e-20)[:,None]
K=1.62/1550
def pix(V,S=1,back=False):           # T-pose picture pixels
    x=750+V[:,0]/K; return np.c_[((1500-x) if back else x)*S,(1837-V[:,1]/K)*S,V[:,2]*(-1 if back else 1)].astype(np.float64)
