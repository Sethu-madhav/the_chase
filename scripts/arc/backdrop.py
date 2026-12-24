"""The swamp as a loose painting: few tones, mist by distance, big brush strokes; detail only where the light falls."""
import numpy as np,cv2,ctypes
from figure import LIB,_p,F,ss,lerp,rgb,nrm
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s); WATER,PAD,GRASS,LEAF,WOOD,ROCK=range(1,7)
def lay(img,x,y,an,L,W,col,dry=.5,opa=.95,rng=None):
    s=np.stack([x,y,an,L,W,rng.random(len(x))*999],1).astype(F); s=np.ascontiguousarray(s); c=np.ascontiguousarray(col,F); LIB.lay(img.shape[0],img.shape[1],_p(img),len(x),_p(s),_p(c),ctypes.c_float(dry),ctypes.c_float(opa))
def flow(T,s):
    g=G(T.mean(2),s*.4); gx,gy=cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1); a,b,c=G(gx*gx,s),G(gy*gy,s),G(gx*gy,s); return .5*np.arctan2(2*c,a-b)+np.pi/2
def paint(T,imp,rng,calm=None,layers=((60,150),(30,80),(14,40),(6.5,20),(3.2,11)),thr=(.0,.030,.034,.040,.040)):
    """T = picture in paint space (0..1); imp = how much detail a place deserves"""
    h,w=T.shape[:2]; O=np.ascontiguousarray(G(T,24)).astype(F)
    for i,((W,L),th) in enumerate(zip(layers,thr)):
        R=G(T,W*.26); sp=W*.46; yy,xx=np.mgrid[0:h+sp:sp,0:w+sp:sp]; x=(xx+rng.uniform(-.5,.5,xx.shape)*sp).ravel(); y=(yy+rng.uniform(-.5,.5,yy.shape)*sp).ravel(); xi,yi=np.clip(x,0,w-1).astype(int),np.clip(y,0,h-1).astype(int)
        if i: er=G(np.abs(R-G(O,W*.15)).sum(2),W*.3)[yi,xi]; k=er*(.35+1.3*imp[yi,xi])>th*rng.uniform(.6,1.5,len(x)); k&=imp[yi,xi]>(0,.0,.10,.34,.60)[i]*rng.uniform(.6,1.2,len(x)); x,y,xi,yi=x[k],y[k],xi[k],yi[k]
        o=rng.permutation(len(x)); x,y,xi,yi=x[o],y[o],xi[o],yi[o]; an=flow(T,W*.8)[yi,xi]+rng.normal(0,.35,len(x)); cm=np.ones(len(x)) if calm is None else calm[yi,xi]; c=R[yi,xi]*(1+rng.normal(0,.040,(len(x),1))*cm[:,None])+rng.normal(0,.008,(len(x),3))*cm[:,None]; lay(O,x,y,an,L*rng.uniform(.6,1.2,len(x)),W*rng.uniform(.65,1.15,len(x)),np.clip(c,0,1),(.25,.5,.6,.5,.4)[i],.94,rng)
    if calm is not None: k=G(calm.astype(F),6)[...,None]; O=lerp(lerp(G(T,5),O,.35),O,k)       # mist is wiped soft
    return O
enc=lambda x:np.clip(x,0,None)**(1/2.2); dec=lambda x:np.clip(x,0,None)**2.2
def backdrop(path,seed=5,focus=(.40,.30),tiger=None):
    Z=np.load(path); I=Z['I']; h,w=I.shape; P=Z['P']; d=np.linalg.norm(P-Z['cam'][:3,3],axis=2); d[I==0]=1e5; b,s,k=[Z['L_'+q].astype(F) for q in('back','side','sky')]; RN,RI=Z['RN'].astype(F),Z['RI'].astype(F); rng=np.random.default_rng(seed); yy,xx=np.mgrid[0:h,0:w].astype(F); X,Y=xx/w,yy/h
    # the mist: brightest behind her head, dark towards the corners
    r=np.hypot((X-focus[0])*1.25,(Y-focus[1])*.95); mist=lerp(rgb(232,236,190),rgb(118,166,146),ss(.0,.34,r)[...,None]); mist=lerp(mist,rgb(44,92,92),ss(.22,.66,r)[...,None]); mist=lerp(mist,rgb(18,42,48),ss(.55,1.0,r)[...,None])
    if tiger and 'eyes' in np.load(tiger).files:                    # every leaf one flat tone, cut like the figures
        lf=np.isin(I,[LEAF,PAD,GRASS]); q=(Z['RN'].view(np.uint16).astype(np.int64)<<16|Z['RI'].view(np.uint16))[lf]; _,q=np.unique(q,return_inverse=True); cnt=np.maximum(np.bincount(q),1)
        for v in (b,s,k): v[lf]=(np.bincount(q,v[lf])/cnt)[q]
    near=np.where(d<9e4,.16+.84*np.exp(-np.maximum(d-260,0)/1150.),0).astype(F)[...,None]
    def tones(x,a=.10,b_=.34): return (ss(a,a+.10,x)*.55+ss(b_,b_+.14,x)*.45)
    near=np.where(((I==WOOD)&(d<9e4))[...,None],np.maximum(near,.40),near)                     # trunks stay readable in the mist
    kb,ks=tones(b,.05,.28),tones(s,.10,.42); ao=np.clip(k,0,1)**1.4
    pal={LEAF:(rgb(9,30,32),rgb(34,82,58),rgb(170,196,86)),GRASS:(rgb(12,34,32),rgb(52,92,54),rgb(196,204,104)),WOOD:(rgb(12,26,30),rgb(44,60,58),rgb(196,178,122)),PAD:(rgb(12,36,34),rgb(50,96,58),rgb(170,200,96)),WATER:(rgb(14,32,38),rgb(60,96,100),rgb(200,220,200)),ROCK:(rgb(16,24,28),rgb(66,72,66),rgb(204,190,150))}
    C=np.zeros((h,w,3),F)
    for c,(sh,mi,li) in pal.items():
        m=I==c
        if m.any(): v=(.86+.28*RI[m])[:,None]; C[m]=(sh*(.60+1.1*ao[m][:,None])+mi*(.55*ao[m]+.55*ks[m])[:,None]*v+li*(kb[m]*.85)[:,None]*v)
    C=lerp(mist,C,near); C[I==0]=mist[I==0]; C*=lerp(1.,.52,ss(.20,.80,np.hypot((X-focus[0])*1.0,(Y-focus[1])*.95)))[...,None]; C*=lerp(1.,.80,ss(.55,1.,Y))[...,None]
    eyes=np.zeros((h,w),F); ti=np.zeros((h,w),F)
    if tiger:                                                      # the hunter: a face made of a few dark tones behind the leaves
        t=np.load(tiger); A=t['A'].astype(F); dt=np.linalg.norm(t['P']/np.maximum(A,1e-3)[...,None]-Z['cam'][:3,3],axis=2); vis=((dt<d+6)*A).astype(F); med=lambda q:cv2.medianBlur(np.ascontiguousarray(q.astype(F)),5); a_=np.maximum(G(A,3.),.05); f=lambda q:G(q.astype(F),1.)/np.maximum(G(A,1.),.05); tb,ts,tk=f(t['L_back']),f(t['L_side']),f(t['L_sky']); c=np.stack([G(med(t['C'][...,i]),1.1)/np.maximum(G(A,1.1),.05) for i in range(3)],-1); g_=c.mean(2,keepdims=True); c=np.clip(g_+(c-g_)*1.05,0,1)
        dn=np.exp(-np.maximum(dt-600,0)/60.)[...,None]; o=c*(rgb(58,128,138)*.34*ss(.05,.9,tk)[...,None]+rgb(255,232,206)*.56*(ss(.06,.16,ts)*.35+ts*.95)[...,None]*ss(1.0,.74,X)[...,None]+rgb(170,240,222)*.62*ss(.10,.30,tb)[...,None])+rgb(12,40,46)*.8; o=lerp(rgb(6,20,24),o,.25+.75*dn); ti=G(vis,1.2); C=lerp(C,o,ti[...,None])
        u=t['U']; e=((u[...,0]>.485)&(u[...,0]<.575)&(np.minimum(u[...,1],1-u[...,1])<.085)&(u[...,1]>=0)&(A>.9)).astype(F); eyes=G(e*vis,.8)
    T=enc(C); T=cv2.medianBlur((np.clip(T,0,1)*255).astype(np.uint8),5).astype(F)/255; T=lerp(T,np.clip(enc(C),0,1).astype(F),ti[...,None]); e_=np.abs(T.mean(2)-G(T.mean(2),7)); imp=G((kb*near[...,0]*.55+.10*near[...,0]+np.clip(e_*5,0,.7)*near[...,0]**.5+.04+.30*np.isin(I,[LEAF,WOOD])*near[...,0]+ti*.80).astype(F),7)
    O=dec(paint(T,np.clip(imp,0,1),rng,np.clip(ss(.12,.55,near[...,0])*.9+.12+ti,0,1))); O=lerp(O,dec(T),(.50*ss(.16,.6,near[...,0])*(1-.5*ti))[...,None])      # edges of near leaves stay cut
    if tiger: k=eyes[...,None]; q=t['C']*np.array([3.0,2.3,1.2],F); O=lerp(O,q,k)
    return O,dict(mist=mist,dist=d,near=near[...,0],I=I,eyes=eyes,tiger=ti,cam=Z['cam'],lens=float(Z['lens']))
