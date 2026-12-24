"""The portrait only shows the roll of the scarf; in full figure its lower edge has to lie on her chest and back.  python scarfdrape.py <scarf.npz> <torso.npz> <out.npz>"""
import sys,numpy as np
Z=dict(np.load(sys.argv[1])); t=np.load(sys.argv[2]); B=np.concatenate([t['body'],t['top']]).astype(float); B=B[(B[:,1]>112)&(B[:,1]<166)&(np.abs(B[:,0])<23)]; nu,nv=150,64; V=Z['V'].astype(float).reshape(nu,nv,3); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); CZ=-2.
A=np.arctan2(B[:,2]-CZ,B[:,0]); rB=np.hypot(B[:,0],B[:,2]-CZ); NA,Y0,NY=72,112,54; ia=np.floor((A+np.pi)/(2*np.pi)*NA).astype(int)%NA; iy=np.clip((B[:,1]-Y0).astype(int),0,NY-1); G=np.zeros((NA,NY)); np.maximum.at(G,(ia,iy),rB)
for _ in range(40): n=np.stack([np.roll(G,1,0),np.roll(G,-1,0),np.pad(G,((0,0),(1,0)))[:,:-1],np.pad(G,((0,0),(0,1)))[:,1:]]); w=(n>0); G=np.where(G>0,G,(n*w).sum(0)/np.maximum(w.sum(0),1))
for _ in range(3): G=.5*G+.25*(np.roll(G,1,0)+np.roll(G,-1,0))
def rb(a,y): f=(a+np.pi)/(2*np.pi)*NA-.5; i=np.floor(f).astype(int); u=f-i; h=np.clip(y-Y0-.5,0,NY-1.001); j=h.astype(int); v=h-j; g=lambda p,q:G[p%NA,q]; return (g(i,j)*(1-v)+g(i,j+1)*v)*(1-u)+(g(i+1,j)*(1-v)+g(i+1,j+1)*v)*u
j0=50; p=V[:,j0]; a=np.arctan2(p[:,2]-CZ,p[:,0]); q=np.unwrap(a); a=np.convolve(np.r_[q[-8:]-np.sign(q[-1]-q[0])*2*np.pi,q,q[:8]+np.sign(q[-1]-q[0])*2*np.pi],np.ones(17)/17,'valid'); front=np.exp(-((np.degrees((a-np.pi/2+np.pi)%(2*np.pi)-np.pi))/38.)**2); back=np.exp(-((np.degrees((a+np.pi/2+np.pi)%(2*np.pi)-np.pi))/45.)**2); L=6.5+10.*front+4.*back+.8*np.sin(5*a+1.)+.6*np.sin(11*a); W=np.ones(nu); N=V.copy()
for j in range(j0+1,nv):
    s=(j-j0)/(nv-1-j0); y=p[:,1]-L*s**.9; fold=.85*np.sin(9*a+2.5*s)+.5*np.sin(17*a-1.5*s+2.); r=np.maximum(rb(a,y),rb(a,y+2))+1.5+(.9+fold)*(.5+.8*s*(1-.35*s)); r0=np.hypot(p[:,0],p[:,2]-CZ); r=r0+(np.maximum(r,.0)-r0)*ss(0,.35,s); g=np.c_[r*np.cos(a),y,r*np.sin(a)+CZ]; N[:,j]=V[:,j]+(g-V[:,j])*W[:,None]
for _ in range(22):
    M=N.copy(); M[:,1:-1]=.5*N[:,1:-1]+.125*(N[:,2:]+N[:,:-2]+np.roll(N,1,0)[:,1:-1]+np.roll(N,-1,0)[:,1:-1]); k=ss(44,52,np.arange(nv))[None,:,None]*np.maximum(W,1.2*np.exp(-((np.abs(np.sin(a))-.30)/.26)**2)).clip(0,1)[:,None,None]; N=N+(M-N)*k
V2=N.reshape(-1,3); Q=Z['W'].astype(float).reshape(nu,nv,-1); Z['V']=V2.astype(np.float32); np.savez(sys.argv[3],**Z); print('DRAPE lowest front',N[:,-1,1].min().round(1),'largest step',np.abs(np.diff(N,axis=1)).max().round(2),np.abs(N-np.roll(N,1,0)).max().round(2))
