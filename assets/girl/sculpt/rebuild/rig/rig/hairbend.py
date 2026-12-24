"""hair and braids slide down with the head; the loose ends lean out just enough to lie on her, not in her.   python hairbend.py <work> -> <work>/hair.json"""
import sys,json,numpy as np
from scipy.spatial import cKDTree
W=sys.argv[1]; d=np.load(f'{W}/full/shape.npz'); n=np.load(f'{W}/full/new.npz'); D=n['D']
def body(V,F):                                     # points of her upper body with their outward direction
    F=F[((V[F][:,:,2]>1.12)&(V[F][:,:,2]<1.42)&(np.abs(V[F][:,:,0])<.24)).all(1)]; a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; N=np.cross(b-a,c-a); C=(a+b+c)/3; return cKDTree(C),C,N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-15)
def sd(m,p): e,i=m[0].query(p,workers=8); return ((p-m[1][i])*m[2][i]).sum(1)*(e<.03)+.03*(e>=.03)
A,B=body(d['V_Girl'],d['F_Girl']),body(n['V'],n['F']); out={}
for o,dr in(('Hair_Back',(0,1,0)),('Braid_L_Front',(0,-1,0)),('Braid_R_Front',(0,-1,0)),('Braid_L_Side',(.6,.8,0)),('Braid_R_Side',(.5,-.85,0))):
    v=d['V_'+o]; z1,z0=v[:,2].max(),v[:,2].min(); s=(z1-v[:,2])/(z1-z0); low=s>.25; a=sd(A,v[low]); r=[]
    for p in np.arange(0,.031,.002): b=sd(B,v[low]+D+np.outer(p*s[low]**2,dr)); r.append(((b<-.001).mean()*100,np.percentile(b,.5)*1000))
    base=((a<-.001).mean()*100,np.percentile(a,.5)*1000); k=next((i for i,x in enumerate(r) if x[0]<=base[0]+.3 and x[1]>=min(base[1],0)-1.),int(np.argmin([x[0]+max(0,min(base[1],0)-x[1]) for x in r]))); out[o]=dict(p=float(k*.002),dir=dr,z1=float(z1),z0=float(z0)); print(o,'before: %.1f%% inside, deepest %.1f mm'%base,'| only shifted %.1f%% %.1f'%r[0],'| lean %d mm: %.1f%% %.1f'%(k*2,*r[k]))
json.dump(out,open(f'{W}/hair.json','w'))
