"""the .glb files : every triangle of the painted one must exist in the parts one, at the same place. SCULPT=<repo>/assets/girl/sculpt must be set"""
import os,sys,numpy as np,trimesh
v=sys.argv[1]; D=os.path.join(os.environ['SCULPT'],'')
def tri(f):
    s=trimesh.load(f,process=False,skip_materials=True); R={}
    for nn in s.graph.nodes_geometry:
        M,g=s.graph[nn]; m=s.geometry[g]; k=next(x for x in ('Girl','Skirt','Hair_Back','Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side','Eye_L','Eye_R','Spear') if nn.startswith(x) or g.startswith(x)); R.setdefault(k,[]).append((m.vertices@M[:3,:3].T+M[:3,3])[m.faces].reshape(-1,9))
    return {k:np.vstack(x) for k,x in R.items()}
a,b=tri(D+f'girl_parts_{v}.glb'),tri(D+f'girl_painted_{v}.glb')
for k in sorted(a):
    s=lambda x:x[np.lexsort(np.round(x,7).T)]; same=len(a[k])==len(b[k]); print(v,k,len(a[k]),len(b[k]),'largest difference mm',round(float(np.abs(s(a[k])-s(b[k])).max()*1000),6) if same else 'COUNT DIFFERS')
