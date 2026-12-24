"""sliver triangles that would pick up a far-away colour get the picture position of a good neighbour (picture positions only, never the shape)"""
import sys,numpy as np,cv2
from ras import *
def fix(uv,F,V,S,name):
    """a triangle is bad when the picture spot it reads from shows another place of the model"""
    n=len(F); good=np.ones(n,bool); p=uv.reshape(-1,2).astype(np.float64)*S-.5; fid,bc,_=zbuf(np.c_[p[:,0],S-1-p[:,1],np.zeros(len(p))],np.arange(3*n).reshape(-1,3),S,S,0); occ=(fid>=0).astype('u1'); ys,xs=np.where(occ); f=F[fid[ys,xs]]; b_=bc[ys,xs].astype(np.float32); pos=(V[f[:,0]]*(1-b_.sum(1))[:,None]+V[f[:,1]]*b_[:,:1]+V[f[:,2]]*b_[:,1:]).astype(np.float32); del bc,f,b_
    _,lb=cv2.distanceTransformWithLabels(1-occ,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); lu=np.zeros(lb.max()+1,np.int32); lu[lb[ys,xs]]=np.arange(len(ys)); del fid
    e3=np.linalg.norm(V[F[:,0]]-V[F[:,1]],axis=1); eu=np.linalg.norm(uv[:,0]-uv[:,1],axis=1)*S; px=float(np.median(e3[eu>1]/eu[eu>1])); print(name,'1 pixel = %.2f mm'%(px*1000))
    for w in((1/3,1/3,1/3),(.7,.15,.15),(.15,.7,.15),(.15,.15,.7),(.48,.48,.04),(.48,.04,.48),(.04,.48,.48)):
        w=np.array(w); q=np.einsum('i,nij->nj',w,uv.astype(np.float64)); c=np.einsum('i,nij->nj',w,V[F]); x=np.clip((q[:,0]*S).astype(int),0,S-1); y=np.clip(((1-q[:,1])*S).astype(int),0,S-1); good&=np.linalg.norm(pos[lu[lb[y,x]]]-c,axis=1)<.0004+2.2*px
    ar=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2*1e6; bad=~good; print(name,'bad',bad.sum(),'of',n,' area mm2',ar[bad].sum().round(1),'largest',ar[bad].max().round(2) if bad.any() else 0)
    uv=uv.copy(); b=np.where(bad)[0]
    if len(b):                                                  # every such triangle gets its own small free square of the picture
        B=10 if S>=4096 else 8; m=S//B; free=occ[:m*B,:m*B].reshape(m,B,m,B).max((1,3))==0; fy,fx=np.where(free); assert len(fy)>=len(b),(len(fy),len(b)); print('   free squares',len(fy)); st=np.linspace(0,len(fy)-1,len(b)).astype(int); x0,y0=fx[st]*B+2.,fy[st]*B+2.; L=B-4.
        e=[np.linalg.norm(V[F[b,(i+1)%3]]-V[F[b,(i+2)%3]],axis=1) for i in range(3)]; k=np.argmax(e,0)       # right angle opposite the longest side
        for i,(dx,dy) in enumerate(((0,0),(L,0),(0,L))): uv[b,(k+i)%3]=np.c_[(x0+dx+.5)/S,1-(y0+dy+.5)/S]
    return uv
for a in (sys.argv[1:] if __name__=="__main__" else []):
    n,*S=a.split(':'); u=dict(np.load(f'pt/uv0/uv_{n}.npz')); V=np.load(f'pt/bv_{n}.npy'); 
    for i,q in enumerate((False,True) if n=='Girl' else (False,)): k=u['part']==q; u['uv'][k]=fix(u['uv'][k],u['F'][k],V,int(S[i]),f'{n}{i}')
    np.savez(f'pt/uv_{n}.npz',**u)
