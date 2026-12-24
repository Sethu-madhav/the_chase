"""defacet.py in.glb out.glb [radius_pct=1.0] [lo=0.012] [hi=0.05]
Melts the flat patches on smooth areas; areas whose surface really turns (lids, lips, nose, strands) keep their shape."""
import sys,numpy as np,trimesh,scipy.sparse as sp,time
from scipy.sparse.linalg import cg
a=sys.argv; R=float(a[3]) if len(a)>3 else 1.0; lo=float(a[4]) if len(a)>4 else .012; hi=float(a[5]) if len(a)>5 else .05
t0=time.time(); m=trimesh.load(a[1],force='mesh',process=False); m=trimesh.Trimesh(np.asarray(m.vertices),np.asarray(m.faces),process=False)
m.merge_vertices(merge_tex=True,merge_norm=True); m.update_faces(m.nondegenerate_faces()); m.remove_unreferenced_vertices()
V=m.vertices.astype(np.float64); F=m.faces; H=np.ptp(V,axis=0).max(); n=len(V)
E=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1); E=np.unique(E,axis=0); el=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1).mean()
W=sp.coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); d=np.asarray(W.sum(1)).ravel()
P=sp.diags(1/np.maximum(d,1))@W
def blur(X,rad):          # gaussian-like blur of radius rad (same units as the mesh) along the surface
    k=int(np.clip((rad/el)**2*1.0,1,400)); X=X.copy()
    for _ in range(k): X=.5*X+.5*(P@X)
    return X
def normals(V):
    fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); vn=np.zeros_like(V)
    for i in range(3): np.add.at(vn,F[:,i],fn)
    return vn/np.maximum(np.linalg.norm(vn,axis=1),1e-20)[:,None]
def feature(V,r):
    return 1-np.linalg.norm(blur(normals(V),r),axis=1)
r=R/100*H
f=feature(V,r*.6); t=np.clip((f-lo)/(hi-lo),0,1); keep=t*t*(3-2*t); keep=np.clip(blur(keep[:,None],r*.35)[:,0],0,1)
# smooth, then push back the volume that smoothing removed (HC-style)
S=blur(V,r); D=blur(V-S,r); S=S+D*.9
L=blur(V,max(el*1.2,.0008*H))            # features get only a whisper, removes voxel steps
X=S*(1-keep[:,None])+L*keep[:,None]
o=trimesh.Trimesh(X,F,process=False); o.visual=trimesh.visual.ColorVisuals(o); _=o.vertex_normals; o.export(a[2])
print('verts',n,'edge pct %.3f'%(el/H*100),'feature share %.2f'%(keep>.5).mean(),'max move pct %.2f'%(np.linalg.norm(X-V,axis=1).max()/H*100),round(time.time()-t0,1),'s')
