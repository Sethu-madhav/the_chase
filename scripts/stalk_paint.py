"""python stalk_paint.py <out dir> <frame.png> [more frames] : brush strokes (8-sector Kuwahara, finer where the eye should land) + the painting's colour grade. Same result for the same frame, so nothing flickers."""
import cv2,sys,os,numpy as np
cv2.setNumThreads(4)
def kernels(r):
    y,x=np.mgrid[-r:r+1,-r:r+1]; a=np.arctan2(y,x); d=np.hypot(x,y); K=[]
    for k in range(8): da=np.abs((a-k*np.pi/4+np.pi)%(2*np.pi)-np.pi); w=np.exp(-(da/.42)**2)*np.exp(-(d/(r*.62))**2)*(d<=r+.3); w[r,r]=.6; K.append((w/w.sum()).astype(np.float32))
    return K
def strokes(im,r,q=5.):
    N=W=0; e=im*im
    for k in kernels(r): m=cv2.filter2D(im,-1,k,borderType=cv2.BORDER_REFLECT); v=np.maximum(cv2.filter2D(e,-1,k,borderType=cv2.BORDER_REFLECT)-m*m,0).sum(2); w=1/(1+(255*np.sqrt(v)/2.2)**q); N=N+m*w[...,None]; W=W+w
    return N/np.maximum(W,1e-12)[...,None]
def grade(p,h,w):
    l=p.mean(2,keepdims=True); s=cv2.resize(np.maximum(p-.74,0),(w//4,h//4),interpolation=cv2.INTER_AREA); p=p+.45*cv2.resize(cv2.GaussianBlur(s,(0,0),h/110),(w,h)); p=np.clip(p,0,1)**.93; l=p.mean(2,keepdims=True); p=l+(p-l)*1.14; p=p+(p-.5)*.16*(1-np.abs(2*p-1)); shade=(1-l)**2; return p*np.array([.985,1.012,1.0])+np.array([.014,.010,-.004])*shade      # bgr: cool green light, soft contrast
SHADE=((516,550,72,34,.60),(395,596,95,22,.22),(600,614,120,20,.28),(785,615,125,60,.36),(65,655,125,20,.26),(250,642,120,16,.24),      # under the tiger, along the foot of the bank
       (790,700,130,45,.14),(735,830,165,105,.50),(790,925,90,60,.18),(478,965,80,55,.42),(800,1078,88,26,.42),(470,1165,140,45,.20),(210,930,60,26,.22))      # the right-hand water, round her feet, below the near tuft
def darks(p,h,w,sh=1.):
    """the painting's deep darks: pools of shadow at fixed places (the camera stands still) that sink water, grass and gaps but spare orange fur, her red and the lily pads; then a deeper black end for the whole picture"""
    S=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); y,x=np.mgrid[0:h,0:w].astype(np.float32); x=x/w*858; y=y/h*1184; m=np.ones((h,w),np.float32)
    for cx,cy,rx,ry,a in SHADE: m*=1-a*np.exp(-(((x-cx)/rx)**2+((y-cy)/ry)**2)**1.35)
    m=1-m; bank=S(470,520,y)*S(715,660,y); bl=cv2.resize(cv2.GaussianBlur(cv2.resize(p,(w//4,h//4),interpolation=cv2.INTER_AREA),(0,0),h/1184*11/4),(w,h)); sm=cv2.GaussianBlur(p,(0,0),1.6*h/1184); green=S(-.02,.05,sm[...,1]-sm[...,2])*S(.02,.09,sm[...,1]-sm[...,0]); tuft=np.exp(-(((x-800)/95)**2+((y-985)/85)**2)**1.5); p=np.clip(p+(green*bank)[...,None]*(.60*(p-bl)+.035*np.array([.5,1.05,1.])),0,1)*(1+.42*green*tuft)[...,None]      # sun on the blades, grass only
    b_,g_,r_=p[...,0],p[...,1],p[...,2]; l=.114*b_+.587*g_+.299*r_; warm=S(.10,.24,r_-b_)*S(.0,.07,r_-g_); pad=S(.05,.16,g_-np.maximum(r_,b_))*S(655,690,y); keep=(1-.88*warm)*(1-.62*pad)*(1-.55*S(.50,.80,l))
    d=np.exp(-1.15*sh*m*keep)[...,None]; p=p*d*(1-(1-d)*np.array([.22,-.02,0.])); l=(p*np.array([.114,.587,.299])).sum(2,keepdims=True); return p*(1-.36*sh*np.exp(-(l/.17)**2))
def paint(im,focus):
    h,w=im.shape[:2]; k=h/1184.; b=strokes(im,max(2,round(5.0*k))); m=strokes(im,max(2,round(2.6*k))); f=strokes(im,max(1,round(1.3*k))); a=np.clip(focus,0,1)[...,None]; p=b*np.clip(1-2*a,0,1)+m*(1-np.abs(2*a-1))+f*np.clip(2*a-1,0,1); q_=cv2.GaussianBlur(p,(0,0),max(.55*k,.4)); p=p*a+q_*(1-a); p=p+.35*a*(im-cv2.GaussianBlur(im,(0,0),1.2*k)); g=grade(p,h,w)
    rng=np.random.default_rng(3); c=cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(0,0),1.1*k,sigmaY=.6*k); c/=c.std(); y,x=np.mgrid[0:h,0:w]; vg=1-.16*np.clip(np.hypot((x/w-.52)*1.2,(y/h-.42)*.95)-.36,0,1)[...,None]/.4; return np.clip((darks(g,h,w)+c[...,None]*.0035)*vg,0,1)
def focus_map(h,w,spots=((505,385,95,105,1.),(470,430,230,170,.62),(440,720,75,170,.75))):
    y,x=np.mgrid[0:h,0:w].astype(np.float32); x=x/w*858; y=y/h*1184; f=np.full((h,w),.12,np.float32)
    for cx,cy,rx,ry,a in spots: d=np.hypot((x-cx)/rx,(y-cy)/ry); f=np.maximum(f,a*np.clip(1.5-d*.75,0,1)**1.2)
    return f
def steady(prev,cur,nxt):
    """averages a frame with its neighbours after moving them onto it (optical flow), but only where they agree: fur stops shimmering, motion stays crisp"""
    g=lambda a:cv2.GaussianBlur(cv2.cvtColor((a*255).astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),1.6); h,w=cur.shape[:2]; y,x=np.mgrid[0:h,0:w].astype(np.float32); o=cur*1.; W=np.ones((h,w,1),np.float32)
    for n in (prev,nxt):
        if n is None: continue
        f=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(cur),g(n),None); q=cv2.remap(n,x+f[...,0],y+f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); e=cv2.GaussianBlur(np.abs(q-cur).mean(2),(0,0),2.5); a=(.8*np.clip(1-(e-.035)/.05,0,1))[...,None].astype(np.float32); o+=q*a; W+=a
    return np.clip(o/W,0,1)
def job(a):
    f,p,n,o=a; rd=lambda q:None if q is None else cv2.imread(q).astype(np.float32)/255; cur=rd(f); h,w=cur.shape[:2]; cur=steady(rd(p),cur,rd(n)) if p or n else cur; cv2.imwrite(os.path.join(o,os.path.basename(f)),(paint(cur,focus_map(h,w))*255+.5).astype(np.uint8))
if __name__=='__main__':
    o=sys.argv[1]; F=sys.argv[2:]; os.makedirs(o,exist_ok=True)
    if len(F)<3: [job((f,None,None,o)) for f in F]
    else:
        from multiprocessing import Pool
        with Pool(4) as P: P.map(job,[(f,F[i-1] if i else None,F[i+1] if i+1<len(F) else None,o) for i,f in enumerate(F)],chunksize=1)
