"""python swamp_3_paint.py <indir> <outdir> <glob> : brush-stroke (8-sector Kuwahara) filter + painting colour grade"""
import cv2,sys,glob,os,numpy as np
i_,o_,g=sys.argv[1:4]; os.makedirs(o_,exist_ok=True); cv2.setNumThreads(3)
def kernels(r):
    y,x=np.mgrid[-r:r+1,-r:r+1]; a=np.arctan2(y,x); d=np.hypot(x,y); K=[]
    for k in range(8):
        da=np.abs((a-k*np.pi/4+np.pi)%(2*np.pi)-np.pi); w=np.exp(-(da/.42)**2)*np.exp(-(d/(r*.62))**2)*(d<=r+.3); w[r,r]=.6; K.append((w/w.sum()).astype(np.float32))
    return K
def paint(im,r,q=5.):
    N=W=0; e=im*im
    for k in kernels(r):
        m=cv2.filter2D(im,-1,k,borderType=cv2.BORDER_REFLECT); v=np.maximum(cv2.filter2D(e,-1,k,borderType=cv2.BORDER_REFLECT)-m*m,0).sum(2); w=1/(1+(255*np.sqrt(v)/2.2)**q); N=N+m*w[...,None]; W=W+w
    return N/np.maximum(W,1e-12)[...,None]
rng=np.random.default_rng(3); cv=None
for f in sorted(glob.glob(os.path.join(i_,g))):
    im=cv2.imread(f).astype(np.float32)/255; h,w=im.shape[:2]; p=paint(im,max(2,round(h/200))); p=.88*p+.12*im
    if cv is None: cv=cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(0,0),1.1,sigmaY=.6); cv/=cv.std(); y,x=np.mgrid[0:h,0:w]; vg=1-.13*np.clip(np.hypot((x/w-.5)*1.25,(y/h-.48)*1.1)-.33,0,1)[...,None]/.4
    s_=cv2.resize(np.maximum(p-.80,0),(w//4,h//4),interpolation=cv2.INTER_AREA); p=p+.55*cv2.resize(cv2.GaussianBlur(s_,(0,0),h/90),(w,h))      # soft bloom
    p=np.clip(p+cv[...,None]*.009,0,1); l=p.mean(2,keepdims=True); p=l+(p-l)*1.10; p=np.clip(p,0,1)**.90; p=p+(p-.5)*.06; p=p*np.array([.99,1.,1.015])+np.array([.012,.008,0])*(1-l); cv2.imwrite(os.path.join(o_,os.path.basename(f)),(np.clip(p*vg,0,1)*255).astype(np.uint8))
