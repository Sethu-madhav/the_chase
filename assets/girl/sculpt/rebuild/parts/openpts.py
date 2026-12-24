# points of the finished head/neck that belong to the skull, neck or face and not to the hair pieces: these may not move
import numpy as np,trimesh
from scipy.spatial import cKDTree
m=trimesh.load('out/final5.glb',force='mesh',process=False); V=np.asarray(m.vertices); s=(V[:,1]>1.27)&(V[:,1]<1.45)&(V[:,2]<.0)&(np.abs(V[:,0])<.1); V=V[s]
h=np.vstack([np.load(f'out/pc_{n}.npz')['V'] for n in('Hair_Back',)]); d=cKDTree(h).query(V)[0]; o=V[d>1e-5]
o=o[~((o[:,1]>1.292)&(o[:,1]<1.384)&(o[:,2]<-.031)&(np.abs(o[:,0])<.055))]; np.save('out/orig_open.npy',o); print(len(V),len(o))
