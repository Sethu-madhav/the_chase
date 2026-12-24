import sys,numpy as np,trimesh
s=trimesh.Scene()
for a in sys.argv[2:]:
    n,f=a.split('='); d=np.load(f); m=trimesh.Trimesh(d['V'],d['F'],process=False); s.add_geometry(m,node_name=n,geom_name=n); print(n,len(m.faces),'sealed',m.is_watertight)
s.export(sys.argv[1])
