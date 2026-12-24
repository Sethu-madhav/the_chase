import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
d=np.load('rig/light.npz'); V,F=d['V_Girl'],d['F_Girl']; l=np.load('rig/lab.npz'); L,names=l['L'],[str(x) for x in l['names']]; I={n:i for i,n in enumerate(names)}
def loops(ax,p,sel=None,smin=.006,V=V,F=F):            # outlines where a plane cuts the mesh, followed along the mesh edges
    a=V[:,ax]-p; a[a==0]=1e-9; t=a[F]; k=(t.min(1)<0)&(t.max(1)>0)
    if sel is not None: k&=sel[F].all(1)
    f=F[k]; N=len(V); ks=[];ps=[]
    for i,j in((0,1),(1,2),(2,0)):
        A,B=np.minimum(f[:,i],f[:,j]),np.maximum(f[:,i],f[:,j]); q=(a[A]<0)!=(a[B]<0); u=a[A]/(a[A]-a[B]+1e-15); ks.append(np.where(q,A*N+B,-1)); ps.append(V[A]*(1-u)[:,None]+V[B]*u[:,None])
    K,Q=np.stack(ks,1),np.stack(ps,1); m=K>=0; two=m.sum(1)==2; K,Q,m=K[two],Q[two],m[two]
    if not len(K): return []
    key=K[m].reshape(-1,2); q=Q[m].reshape(-1,2,3); u,inv=np.unique(key,return_inverse=True); inv=inv.reshape(-1,2); n,c=connected_components(coo_matrix((np.ones(len(inv)),(inv[:,0],inv[:,1])),shape=(len(u),)*2),directed=False); s=c[inv[:,0]]; out=[]; b=[(ax+1)%3,(ax+2)%3]
    for i in range(n):
        g=q[s==i]; r=np.ptp(g.reshape(-1,3),axis=0)
        if r.max()<smin: continue
        cr=g[:,0,b[0]]*g[:,1,b[1]]-g[:,1,b[0]]*g[:,0,b[1]]; ln=np.linalg.norm(g[:,0]-g[:,1],axis=1); out.append(dict(c=(g.reshape(-1,3).min(0)+g.reshape(-1,3).max(0))/2,m=(g.mean(1)*ln[:,None]).sum(0)/ln.sum(),s=r,len=ln.sum(),pts=g.reshape(-1,3)))
    return sorted(out,key=lambda o:-o['len'])
f3=lambda a:' '.join(f'{x:+.3f}' for x in a)
if __name__=='__main__':
    print('ARM centre | size')
    for x in list(np.arange(.12,.6,.03))+list(np.arange(.58,.75,.01)):
        print(f'{x:.2f}', '   '.join(' '.join('['+f3(o['m'][1:])+' s '+f3(o['s'][1:])+']' for o in loops(0,sg*x,(V[:,2]>1.05)&(V[:,2]<1.33))[:6 if x>.63 else 1]) for sg in(1,-1)))
    print('LEG'); 
    for z in list(np.arange(.02,.2,.03))+list(np.arange(.2,.94,.04)): print(f'{z:.2f}',' '.join('['+f3(o['m'][:2])+' s '+f3(o['s'][:2])+']' for o in loops(2,z)[:5]))
    print('TORSO')
    for z in np.arange(.94,1.58,.03): print(f'{z:.2f}',' '.join('['+f3(o['m'][:2])+' s '+f3(o['s'][:2])+']' for o in loops(2,z)[:3]))
