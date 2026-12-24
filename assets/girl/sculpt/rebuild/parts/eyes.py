import numpy as np,trimesh,manifold3d as M
from scipy.interpolate import splprep,splev
d=np.load('out/girl_noskirt.npz'); G=M.Manifold(M.Mesh(np.float32(d['V']),np.uint32(d['F']))); e=np.load('out/eyefit.npz')
px={'L':[(270,322),(300,290),(330,262),(370,232),(400,217),(440,206),(500,200),(560,200),(610,206),(650,218),(690,236),(722,262),(750,281),(770,302),(740,325),(700,341),(672,352),(640,364),(600,371),(540,374),(480,368),(430,357),(380,344),(330,334),(295,330)],
    'R':[(264,318),(290,290),(330,258),(370,228),(410,214),(450,207),(520,205),(580,207),(630,216),(680,234),(720,260),(750,283),(766,298),(750,311),(720,325),(680,345),(640,360),(600,369),(540,371),(480,369),(420,357),(360,340),(305,328)]}
for nm,sg in(('L',1),('R',-1)):
    c=e['p'+nm]; P=np.array(px[nm],float)/2*1e-4; P=np.c_[.008+P[:,0],1.408+.034-P[:,1]]; co=[0,[i for i,q in enumerate(px[nm]) if q[0]==max(a[0] for a in px[nm])][0]]
    seg=[]                                                      # two smooth arcs that meet in the eye corners
    for a,b in((co[0],co[1]),(co[1],len(P))):
        q=np.vstack([P[a:b+1]] if b<len(P) else [P[a:],P[:1]]); t,_=splprep(q.T,s=len(q)*(4e-5)**2); seg.append(np.array(splev(np.linspace(0,1,90)[:-1],t)).T)
    O=np.vstack(seg); O[:,0]*=sg; O=O if sg>0 else O[::-1]
    if np.sum(O[:,0]*np.roll(O[:,1],-1)-np.roll(O[:,0],-1)*O[:,1])<0: O=O[::-1]
    cut=M.Manifold.extrude(M.CrossSection([O]),.095-c[2]).translate((0,0,c[2])); C=np.array([c[0]*sg,c[1],c[2]]); R=c[3]
    ball=lambda r:M.Manifold.sphere(r,160).translate(tuple(C)); G=G-cut-ball(R+.0001)
    nu,nv=128,64; th=np.linspace(0,np.pi,nv+1)[1:-1]; ph=np.arange(nu)*2*np.pi/nu     # closed ball, poles along z = looking direction (handy for painting an iris)
    vv=np.vstack([[[0,0,R]]]+[np.c_[R*np.sin(t)*np.cos(ph),R*np.sin(t)*np.sin(ph),np.full(nu,R*np.cos(t))] for t in th]+[[[0,0,-R]]]); I=1+np.arange((nv-1)*nu).reshape(nv-1,nu); J=np.roll(I,-1,1); last=len(vv)-1
    ff=np.vstack([np.c_[0*I[0],I[0],J[0]]]+[np.r_[np.c_[I[i],I[i+1],J[i+1]],np.c_[I[i],J[i+1],J[i]]] for i in range(nv-2)]+[np.c_[I[-1],0*I[0]+last,J[-1]]]); m=trimesh.Trimesh(vv+C,ff,process=False); assert m.volume>0
    np.savez(f'out/pc_Eye_{nm}.npz',V=m.vertices,F=m.faces,C=C); print(nm,m.is_watertight,C.round(4),R)
ps=sorted(G.decompose(),key=lambda q:-q.volume()); print('parts',[round(q.volume()*1e6,4) for q in ps[:9]]); G=M.Manifold.batch_boolean([q for q in ps if q.volume()>1e-6],M.OpType.Add)
m=G.to_mesh(); np.savez('out/pc_Girl.npz',V=np.array(m.vert_properties)[:,:3].astype(float),F=np.array(m.tri_verts))
