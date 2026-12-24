import numpy as np,cv2,trimesh
from scipy.ndimage import label,binary_opening,binary_fill_holes,gaussian_filter,binary_closing
from scipy.optimize import least_squares
d=np.load('out/nohair2.npz'); V,F=d['V'],d['F']; T=V[F]; out={}; ims=[]
h=.0001
for sg,nm in((1,'L'),(-1,'R')):
    s=(T[:,:,0]*sg>.008).all(1)&(T[:,:,0]*sg<.058).all(1)&(T[:,:,1]>1.408).all(1)&(T[:,:,1]<1.442).all(1)&(T[:,:,2].min(1)>.05); t=T[s]
    rng=np.random.default_rng(0); b=rng.dirichlet((1,1,1),700); P=np.einsum('kj,njd->nkd',b,t).reshape(-1,3); nx,ny=500,340; ix=((P[:,0]*sg-.008)/h).astype(int); iy=((P[:,1]-1.408)/h).astype(int); Z=np.full((ny,nx),-1.); np.maximum.at(Z,(iy.clip(0,ny-1),ix.clip(0,nx-1)),P[:,2])
    X,Y=np.meshgrid(.008+(np.arange(nx)+.5)*h,1.408+(np.arange(ny)+.5)*h); Zs=gaussian_filter(Z,1.2); reg=((X-.0325)/.006)**2+((Y-1.4277)/.0025)**2<1
    p=np.array([.033,1.4275,.066,.0135])
    for it in range(12):
        q=np.c_[X[reg],Y[reg],Zs[reg]][::7]; f=lambda p:np.linalg.norm(q-p[:3],axis=1)-p[3]
        p=least_squares(f,p,loss='soft_l1',f_scale=.0002,bounds=([.028,1.4235,.05,.0125],[.038,1.4315,.075,.0150])).x
        zs=p[2]+np.sqrt(np.maximum(p[3]**2-(X-p[0])**2-(Y-p[1])**2,0)); gy,gx=np.gradient(Zs,h); flat=(np.abs(Zs-zs)<(.0006+.00012*it))&(np.hypot(gx,gy)<1.1); flat=binary_opening(flat,iterations=2); lb,_=label(flat); l=lb[int((1.4277-1.408)/h),int((.0325-.008)/h)]; reg=binary_fill_holes(lb==l) if l else reg
    print(nm,'centre',(p[:3]*1000).round(2),'radius mm',round(p[3]*1000,2),'fit err mm',round(np.abs(f(p)).mean()*1000,3),'area mm2',round(reg.sum()*h*h*1e6,1),'x',X[reg].min().round(4),X[reg].max().round(4),'y',Y[reg].min().round(4),Y[reg].max().round(4))
    out[nm]=(p,reg); im=cv2.normalize(np.clip(Zs,.068,.092),None,0,255,cv2.NORM_MINMAX).astype('u1'); gg=np.clip(np.hypot(*np.gradient(Zs,h))*110,0,255).astype('u1'); res=np.clip(128+(Zs-zs)*60000,0,255).astype('u1')
    for a in(gg,res):
        a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR); c,_=cv2.findContours(reg.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(a,c,-1,(0,0,255),1); ims.append(cv2.resize(a[::-1],None,fx=2,fy=2))
np.savez('out/eyefit.npz',pL=out['L'][0],rL=out['L'][1],pR=out['R'][0],rR=out['R'][1]); cv2.imwrite('look/eyefit.png',np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))
