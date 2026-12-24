"""per point: normal, crease/ridge at three sizes, sky light and close shadow (whole figure assembled)"""
import numpy as np,trimesh,time,scipy.sparse as sp
from ras import *
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
from concurrent.futures import ThreadPoolExecutor
t0=time.time(); g=trimesh.load('out/v2.glb',process=False).geometry; sc=rs.EmbreeScene(); D={}
for n,m in g.items(): V=np.asarray(m.vertices,np.float64);F=np.asarray(m.faces); D[n]=(V,F); TriangleMesh(sc,V.astype(np.float32),F.astype(np.int32))
k=np.arange(48)+.5; u=1-k/48; ph=np.pi*(1+5**.5)*k; r=np.sqrt(k/48); H=np.c_[r*np.cos(ph),r*np.sin(ph),np.sqrt(1-r*r)]      # cosine directions
print('scene',round(time.time()-t0,1))
for n,(V,F) in D.items():
    N=vnorm(V,F); m=len(V); E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0); A=sp.coo_matrix((np.ones(2*len(E),np.float32),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(m,m)).tocsr(); P=sp.diags((1/np.maximum(np.asarray(A.sum(1)).ravel(),1)).astype(np.float32))@A
    cur=[]; X=V.astype(np.float32); last=0
    for it in (3,16,80):
        while last<it: X=P@X; last+=1
        cur.append(((V-X)*N).sum(1)*1000)                       # mm above (+ridge) or below (-crease) the smoothed surface
    a=np.where(np.abs(N[:,0:1])>.9,[[0,1,0]],[[1,0,0]]); T=np.cross(N,a); T/=np.linalg.norm(T,axis=1)[:,None]; B=np.cross(N,T); O=(V+N*.0006).astype(np.float32); ao=np.zeros(m,np.float32); near=ao.copy(); sky=ao.copy(); sw=ao.copy()
    for d in H:
        w=(T*d[0]+B*d[1]+N*d[2]).astype(np.float32); q=sc.run(O,w,query='DISTANCE'); q=np.minimum(q,9); ao+=np.clip(q/.25,0,1)**.5; near+=np.clip(q/.03,0,1); s=np.clip(w[:,1]*.6+.4,0,1); sky+=(q>1)*s; sw+=s*0+1
    np.savez(f'pt/vd_{n}.npz',V=V,F=F,N=N.astype(np.float32),cur=np.float32(cur).T,ao=ao/48,near=near/48,sky=sky/48); print(n,m,round(time.time()-t0,1),'cur std',np.std(cur,axis=1).round(3))
