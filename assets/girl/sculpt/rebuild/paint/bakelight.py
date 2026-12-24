"""bakelight.py <part> <size> <size of the full picture to read> : copies the paint from the full model to the light one, point by point -> pt/lx_<part>.npz"""
import sys,time,numpy as np,cv2
from scipy.spatial import cKDTree
from ras import *
from uvfix import fix
P,S,R=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); t0=time.time(); BR=['Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side']; OB={'Head':['Girl'],'Body':['Girl'],'Skirt':['Skirt'],'Hair':['Hair_Back'],'Spear':['Spear'],'Braids':BR}[P]
def tex(uv,F,V,S):
    N=vnorm(V,F); p=uv.reshape(-1,2).astype(np.float64)*S-.5; fid,bc,_=zbuf(np.c_[p[:,0],S-1-p[:,1],np.zeros(len(p))],np.arange(len(p)).reshape(-1,3),S,S,0); ys,xs=np.where(fid>=0); f=F[fid[ys,xs]]; w=np.c_[1-bc[ys,xs].sum(1),bc[ys,xs]][...,None]; n=(N[f]*w).sum(1); return ys,xs,(V[f]*w).sum(1).astype(np.float32),(n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)).astype(np.float32)
def grab(q):                                   # painted points of the full model
    A=[];B=[];C=[]
    for i,n in enumerate(BR if q=='Braids' else ['Girl'] if q in('Head','Body') else ['Hair_Back'] if q=='Hair' else [q]):
        u=np.load(f'pt/uv_{n}.npz'); k=u['part']==(q=='Head') if n=='Girl' else np.ones(len(u['F']),bool); uv=u['uv'][k].astype(np.float64); uv=uv*.5+[.5*(i%2),.5*(i//2)] if q=='Braids' else uv; V=np.load(f'pt/bv_{n}.npy'); d=np.load(f'pt/tx_{q}.npz'); r=R//2 if q=='Head' and P=='Body' else R; ys,xs,p,nn=tex(uv,u['F'][k],V,r); im=np.dstack([d['base'],d['gold'],d['rm'],d['full']]); im=cv2.resize(im,(r,r),interpolation=cv2.INTER_AREA) if im.shape[0]!=r else im; A.append(p);B.append(nn);C.append(im.reshape(r,r,-1)[ys,xs])
    return np.vstack(A),np.vstack(B),np.vstack(C)
G=[grab(q) for q in (('Head','Body') if P in('Head','Body') else (P,))]
if P=='Head': g=G[1]; k=(1837-g[0][:,2]/K)<660; G[1]=tuple(a[k] for a in g)
if P=='Body': g=G[0]; k=(1837-g[0][:,2]/K)>500; G[0]=tuple(a[k] for a in g)
A,B,C=(np.vstack(a) for a in zip(*G)); T=cKDTree(A); print(P,'points',len(A),round(time.time()-t0,1)); out=np.zeros((S,S,9),'u1'); mk=np.zeros((S,S),'u1'); U={}
for i,n in enumerate(OB):
    u=np.load(f'pt/luv0_{n}.npz'); V=np.load(f'pt/lbv_{n}.npy'); k=u['part']==(P=='Head') if n=='Girl' else np.ones(len(u['F']),bool); F=u['F'][k]; uv=fix(u['uv'][k],F,V,S//2 if P=='Braids' else S,n); U[n]=uv; uv=uv.astype(np.float64); uv=uv*.5+[.5*(i%2),.5*(i//2)] if P=='Braids' else uv; ys,xs,p,nn=tex(uv,F,V,S)
    for a in range(0,len(p),2000000):
        s=slice(a,a+2000000); d,j=T.query(p[s],k=6,workers=8); w=1/(d+2e-4)**2*np.where((B[j]*nn[s][:,None]).sum(2)>.3,1,1e-4); w/=w.sum(1,keepdims=True); out[ys[s],xs[s]]=np.einsum('ij,ijk->ik',w,C[j].astype(np.float32)).round().clip(0,255)
    mk[ys,xs]=1
_,lb=cv2.distanceTransformWithLabels(1-mk,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); lu=np.zeros(lb.max()+1,np.int64); lu[lb[mk>0]]=np.where(mk.ravel()>0)[0]; out=out.reshape(-1,9)[lu[lb]]
np.savez(f'pt/lx_{P}.npz',base=out[...,:3],gold=out[...,3],rm=out[...,4:6],full=out[...,6:9]); np.savez(f'pt/luv_{P}.npz',**U); print(P,'done',round(time.time()-t0,1))
