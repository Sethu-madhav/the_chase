"""python painter.py <in dir> <out dir> <shot> [first last] : turns the rendered pictures of one shot into a painting, stroke by stroke.
Every stroke belongs to a place on an object: it moves with it (motion layer from Cycles), so strokes do not swim or flicker. Big strokes for mist, water and leaves, small ones for her, the finest for face and lily."""
import cv2,sys,os,glob,ctypes,subprocess,time,numpy as np
import numpy as _n; _n.seterr(all='ignore')          # false alarms of the Mac's matrix unit
HERE=os.path.dirname(os.path.abspath(__file__)); cv2.setNumThreads(3); F=np.float32
def lib():
    so=os.path.join(HERE,'__pycache__','strokes.so'); src=os.path.join(HERE,'strokes.cpp')
    if not os.path.exists(so) or os.path.getmtime(so)<os.path.getmtime(src): os.makedirs(os.path.dirname(so),exist_ok=True); t=so+str(os.getpid()); subprocess.check_call(['c++','-O3','-ffast-math','-shared','-fPIC','-std=c++17',src,'-o',t]); os.replace(t,so)
    return ctypes.CDLL(so)
LIB=lib(); ptr=lambda a:a.ctypes.data_as(ctypes.c_void_p); G=lambda im,s:cv2.GaussianBlur(im,(0,0),s) if s>.2 else im; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
WATER,PAD,GRASS,LEAF,WOOD,ROCK,SKIN,FACE,HAIR,CLOTH,LILY,SPLASH,SPEAR=range(1,14)
def brushes(n=14,h=48,w=192,seed=3):
    """bristle marks: cover and relief; ragged ends, a few dry streaks"""
    r=np.random.default_rng(seed); out=np.zeros((n,h,w,2),F); v=np.linspace(-1,1,h)[:,None]; u=np.linspace(0,1,w)[None]
    for i in range(n):
        st=G(r.normal(0,1,(h,1)).astype(F).repeat(w,1),0); b=cv2.GaussianBlur(r.normal(0,1,(h,1)).astype(F),(1,0),0,sigmaY=.9) if 0 else np.convolve(r.normal(0,1,h+4),[.25,.5,.25],'same')[2:-2,None]; b2=np.convolve(r.normal(0,1,h+16),np.hanning(9)/4,'same')[8:-8,None]; b=(b-b.mean())/b.std(); b2=(b2-b2.mean())/b2.std(); wv=cv2.GaussianBlur(r.normal(0,1,(h,w)).astype(F),(0,0),sigmaX=26,sigmaY=1.); wv/=wv.std(); rel=.55*b+.35*b2+.45*wv
        e0=.055+.05*(.5+.5*np.tanh(b2+.5*b)); e1=.10+.16*(.5+.5*np.tanh(b+.7*b2)); body=ss(0,1,u/e0)*ss(0,1,(1-u)/e1); edge=ss(1.0,.72,np.abs(v+.05*np.sin(u*5+i)+.04*wv)); dry=ss(-2.1,-.9,rel-1.3*u**2*r.uniform(.2,1.)); out[i,...,0]=body*edge*(.25+.75*dry); out[i,...,1]=np.clip(rel*.42,-1,1)
    return out
TEX=brushes()
def soft(im,r,q=5.):
    """flat colour areas with crisp borders (Kuwahara, 8 sectors): the under-painting"""
    y,x=np.mgrid[-r:r+1,-r:r+1]; an=np.arctan2(y,x); d=np.hypot(x,y); N=W=0; e=im*im
    for k in range(8): da=np.abs((an-k*np.pi/4+np.pi)%(2*np.pi)-np.pi); w=np.exp(-(da/.42)**2)*np.exp(-(d/(r*.62))**2)*(d<=r+.3); w[r,r]=.6; w=(w/w.sum()).astype(F); m=cv2.filter2D(im,-1,w,borderType=cv2.BORDER_REFLECT); v=np.maximum(cv2.filter2D(e,-1,w,borderType=cv2.BORDER_REFLECT)-m*m,0).sum(2); g=1/(1+(255*np.sqrt(v)/2.2)**q); N=N+m*g[...,None]; W=W+g
    return (N/np.maximum(W,1e-12)[...,None]).astype(F)
REF=dict(q=[1,10,25,50,75,90,99],l=[13,48,75,109,154,186,251],s75=103.)          # light and colour strength of the painting (assets/reference/reference.png)
TONE=dict(x=None,sat=1.)
def tone_for(files,w=np.array([.46,.46,.42,.34,.16,.03,.0])):          # deep darks like the painting, but the bright mist stays bright
    """one curve for the whole shot (so it never flickers): brings its light and colour part of the way to those of the painting"""
    from scipy.interpolate import PchipInterpolator
    a=np.concatenate([cv2.imread(q)[::4,::4].reshape(-1,1,3) for q in files]); own=np.percentile(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),REF['q']); to=own+(np.array(REF['l'])-own)*w; to[-1]=max(to[-1],own[-1]); to=np.maximum.accumulate(to+np.arange(7)*.01)
    x=np.r_[-1e-3,own,255.]; y=np.r_[0,to,255.]; k=np.r_[True,np.diff(x)>.5]; TONE['x']=(PchipInterpolator(x[k],y[k])(np.linspace(0,255,1024))/255).astype(F); s75=np.percentile(cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[...,1],75); TONE['sat']=float(np.clip(1-.55*(1-REF['s75']/s75),.7,1.06)); return own.round(),to.round(),round(TONE['sat'],2)
def tone(im,ix):
    if TONE['x'] is None: return im
    she=cv2.GaussianBlur(((ix>=SKIN)&(ix<=LILY)).astype(F),(0,0),2.)[...,None]; l=(im@np.array([.114,.587,.299],F)); t=TONE['x'][np.clip(l*1023,0,1023).astype(np.int32)][...,None]; l=l[...,None]; t=l+(t-l)*(1-.45*she); p=im*(t/np.maximum(l,.02)); return np.clip(t+(p-t)*(TONE['sat']*(1-she)+she),0,1).astype(F)
def horizon(im,z,ix):
    """melts the line where far water meets the sky into mist"""
    h,w=ix.shape; far=((ix==0)|((ix==WATER)&(z>700))).astype(F); a=(ix[1:]==WATER)&(ix[:-1]==0); c=np.nonzero(a.any(0))[0]
    if len(c)<w*.12: return im
    y=np.median(a.argmax(0)[c]); s=h*.055; q=cv2.resize(np.dstack([im*far[...,None],far]),(w//4,h//4),interpolation=cv2.INTER_AREA); q=cv2.resize(cv2.GaussianBlur(q,(0,0),s/4*1.25),(w,h)); g=np.exp(-((np.arange(h)-y)/(s*1.5))**2*1.2).astype(F)[:,None,None]*far[...,None]*cv2.GaussianBlur(far,(0,0),2.)[...,None]
    return im*(1-g)+g*q[...,:3]/np.maximum(q[...,3:],.02)
def grade(im,z,ix):
    """the painting's colours: cool green light, deep but soft shadows, a little richer in front"""
    im=tone(horizon(im,z,ix),ix); near=np.clip(1-(z-300)/900,0,1)[...,None]; near=np.where(ix[...,None]==0,0,near); p=im.copy(); p=p+(p-.5)*(.10+.16*near)*(1-np.abs(2*p-1)); ll=(p@np.array([.114,.587,.299],F))[...,None]; p=ll+(p-ll)*(1.0+.10*near); wt=(ix==WATER)[...,None]*.5; p=p*(1-wt)+wt*(p*np.array([1.03,.985,.955],F)-.015); dk=(1-ll)**2; return np.clip(p*np.array([.985,1.006,.99],F)+np.array([.010,.008,-.002],F)*dk,0,1).astype(F)
#              spacing length width  colour noise, how finely the colour is read, edge tolerance
LAYERS=[dict(sp=13,L=84,W=21,jit=.040,sig=5.0,tau=.16),dict(sp=8.2,L=46,W=10.5,jit=.034,sig=2.6,tau=.11),dict(sp=5.0,L=25,W=5.4,jit=.026,sig=1.3,tau=.075),dict(sp=3.1,L=14,W=3.0,jit=.016,sig=.7,tau=.05)]
IMP=np.zeros(16,F); IMP[[WATER,PAD,GRASS,LEAF,WOOD,ROCK,SKIN,FACE,HAIR,CLOTH,LILY,SPLASH,SPEAR]]=[.22,.52,.42,.34,.36,.46,.86,1.,.80,.72,.95,.72,.74]
HOLD=np.full(16,.34,F); HOLD[[SKIN,FACE,LILY]]=.02; HOLD[[HAIR,CLOTH,SPEAR]]=.10; HOLD[SPLASH]=.3
class Layer:
    def __init__(s,p,h,w,seed): s.p=p; s.h,s.w=h,w; s.r=np.random.default_rng(seed); s.X=np.zeros((0,2),F); s.cl=np.zeros(0,np.uint8); s.op=np.zeros(0,F); s.rn=np.zeros((0,4),F); s.dir=np.zeros((0,2),F); s.col=np.zeros((0,3),F); s.key=np.zeros(0,F); s.z=np.zeros(0,F); s.new=np.zeros(0,bool)
    def keep(s,m):
        for k in('X','cl','op','rn','dir','col','key','z','new'): setattr(s,k,getattr(s,k)[m])
    def step(s,flow,ix,z,first):
        h,w,p=s.h,s.w,s.p
        if len(s.X):
            i=np.clip(s.X.round().astype(int),0,[w-1,h-1]); s.X=s.X+flow[i[:,1],i[:,0]]; m=(s.X[:,0]>-6)&(s.X[:,1]>-6)&(s.X[:,0]<w+6)&(s.X[:,1]<h+6)&(s.op>.03); s.keep(m)
        i=np.clip(s.X.round().astype(int),0,[w-1,h-1]); zz=z[i[:,1],i[:,0]]; s.ok=(ix[i[:,1],i[:,0]]==s.cl)&((np.abs(zz-s.z)<.12*np.maximum(zz,1))|(s.cl==0)); s.z=np.where(s.ok,zz,s.z); gw,gh=int(w/p['sp'])+1,int(h/p['sp'])+1
        c=(np.clip(s.X[:,1]/p['sp'],0,gh-1).astype(int)*gw+np.clip(s.X[:,0]/p['sp'],0,gw-1).astype(int)); cnt=np.bincount(c[s.ok],minlength=gw*gh); o=np.argsort(s.key); seen=np.zeros(gw*gh,int); co=c[o]; rank=np.zeros(len(c),int)
        if len(c): q=np.argsort(co,kind='stable'); cs=co[q]; st=np.r_[True,cs[1:]!=cs[:-1]]; run=np.arange(len(cs))-np.maximum.accumulate(np.where(st,np.arange(len(cs)),0)); rr=np.empty(len(cs),int); rr[q]=run; rank[o]=rr
        s.ok&=rank<3; e=np.where(cnt==0)[0]; n=len(e); X=np.stack([(e%gw+s.r.random(n))*p['sp'],(e//gw+s.r.random(n))*p['sp']],1).astype(F); X=np.clip(X,0,[w-1,h-1]).astype(F); j=X.round().astype(int); j=np.clip(j,0,[w-1,h-1])
        s.X=np.r_[s.X,X]; s.cl=np.r_[s.cl,ix[j[:,1],j[:,0]]]; s.op=np.r_[s.op,np.full(n,1. if first else .031,F)]; s.rn=np.r_[s.rn,s.r.random((n,4)).astype(F)]; s.dir=np.r_[s.dir,np.zeros((n,2),F)]; s.col=np.r_[s.col,np.zeros((n,3),F)]; s.key=np.r_[s.key,s.r.random(n).astype(F)]; s.z=np.r_[s.z,z[j[:,1],j[:,0]]]; s.ok=np.r_[s.ok,np.ones(n,bool)]; s.new=np.r_[np.zeros(len(s.new),bool),np.ones(n,bool)]
def field(T,ix,sig,yy):
    """which way the brush goes: along leaves, folds and hair; level on the water; slanting in the mist"""
    g=G(T,max(.8,sig*.35))@np.array([.114,.587,.299],F); gx,gy=cv2.Sobel(g,-1,1,0,ksize=3),cv2.Sobel(g,-1,0,1,ksize=3); a,b,c=G(gx*gx,sig),G(gy*gy,sig),G(gx*gy,sig); q=3.5*sig; a2,b2,c2=[cv2.resize(G(cv2.resize(v,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),q/4),(T.shape[1],T.shape[0])) for v in(a,b,c)]; a,b,c=a+.25*a2,b+.25*b2,c+.25*c2
    X,Y=a-b,2*c; pr=np.zeros((16,2),F); d2=lambda deg:(-np.cos(np.radians(2*deg)),-np.sin(np.radians(2*deg)))      # gradient direction whose strokes run along deg
    for k,(deg,w) in {0:(-24,2.5e-5),WATER:(1.,1.6e-3),PAD:(4.,2e-5),GRASS:(-84,5e-5),LEAF:(-52,3e-5),WOOD:(-82,5e-5),ROCK:(10,2e-5),SKIN:(-70,1e-5),HAIR:(-80,1e-5),CLOTH:(-80,1e-5)}.items(): pr[k]=np.array(d2(deg))*w
    P=pr[ix]; th=.5*np.arctan2(Y+P[...,1],X+P[...,0])+np.pi/2; return np.cos(2*th).astype(F),np.sin(2*th).astype(F)
CANVAS=None
def canvas(h,w):
    """weave of the cloth and a slow unevenness of the ground"""
    global CANVAS
    if CANVAS is None: r=np.random.default_rng(9); a=cv2.GaussianBlur(r.normal(0,1,(h,w)).astype(F),(0,0),sigmaX=2.6,sigmaY=.55); b=cv2.GaussianBlur(r.normal(0,1,(h,w)).astype(F),(0,0),sigmaX=.55,sigmaY=2.6); CANVAS=a/a.std()*.5+b/b.std()*.5
    return CANVAS
class Painter:
    def __init__(s,h,w): s.h,s.w=h,w; s.k=h/1080.; s.L=[Layer({**p,**{q:p[q]*s.k for q in('sp','L','W','sig')}},h,w,11+i) for i,p in enumerate(LAYERS)]; s.imp=None; s.first=True
    def frame(s,im,ix,z,flow,glow):
        h,w,k=s.h,s.w,s.k; T=grade(im,z,ix); fl=cv2.resize(flow,(w,h),interpolation=cv2.INTER_NEAREST) if flow.shape[0]!=h else flow; near=np.clip(1.25-(z-250)/1500,.45,1.); imp=IMP[ix]*np.where((ix>=SKIN)&(ix<=SPEAR),1,near); g_=T@np.array([.114,.587,.299],F); det=np.abs(g_-G(g_,3.2*k)); det=G(det,3*k); imp=np.clip(imp+np.clip(det*4.2,0,.30),0,1); imp=G(imp.astype(F),2.5*k); e=cv2.morphologyEx((np.isin(ix,[FACE])).astype(np.uint8),cv2.MORPH_DILATE,np.ones((3,3),np.uint8)); fc=G(cv2.dilate(e.astype(F),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(9*k)|1,)*2)),4*k)
        can=soft(T,max(2,round(5*k))); can=can*(1-.10)+.10*G(can,8*k); hg=np.full((h,w),.5,F); tex=TEX
        gate=((-.1,1.,.62,.90),(.24,.40,2.,3.),(.44,.60,2.,3.),(.74,.86,2.,3.))
        for n,l in enumerate(s.L):
            p=l.p; l.step(fl,ix,z,s.first); C=G(T,p['sig']); c2,s2=field(T,ix,max(1.6*k,p['W']*.55),None); i=np.clip(l.X.round().astype(int),0,[w-1,h-1]); at=lambda a:a[i[:,1],i[:,0]]; d=np.stack([at(c2),at(s2)],1); fresh=l.new|s.first; e_=np.where(fresh,1.,.30)[:,None].astype(F); l.dir=l.dir*(1-e_)+d*e_; cc=at(C); ec=np.where(fresh,1.,.55)[:,None].astype(F); same=(at(ix)==l.cl)[:,None]; l.col=np.where(same,l.col*(1-ec)+cc*ec,l.col).astype(F)
            m=at(imp); a,b,c,q=gate[n]; want=ss(a,b,m)*(1-ss(c,q,m))*l.ok; l.op=l.op+(want.astype(F)-l.op)*(1. if s.first else .36); th=.5*np.arctan2(l.dir[:,1],l.dir[:,0])+(l.rn[:,0]-.5)*np.where(np.isin(l.cl,[SKIN,FACE,LILY]),.10,np.where(l.cl==WATER,.07,.34)); D=np.stack([np.cos(th),np.sin(th)],1).astype(F); D*=np.where(l.rn[:,1:2]<.5,-1,1).astype(F); wat=l.cl==WATER; fol=np.isin(l.cl,[LEAF]); LL=(p['L']*(.65+.7*l.rn[:,2])*np.where(wat,1.7,np.where(fol,.62,1.))).astype(F); WW=(p['W']*(.70+.6*l.rn[:,3])*np.where(wat,.8,1.)).astype(F); out=np.zeros((len(LL),3),F)
            LIB.reach(len(LL),ptr(l.X),ptr(D),ptr(l.cl),ptr(LL),ptr(WW),ptr(C),ptr(ix),w,h,ctypes.c_float(p['tau']),ptr(out)); jt=p['jit']*np.where(np.isin(l.cl,[SKIN,FACE]),.35,np.where(fol|(l.cl==GRASS),1.5,1.)); lum=1+jt*2*(l.rn[:,0]-.5)*1.6; hue=(l.rn[:,1]-.5)*jt*1.4; col=l.col*lum[:,None]*np.stack([1-hue,1+0*hue,1+hue],1); cv=(l.rn[:,2]-.5)*.010/np.maximum(p['W'],1)*np.where(wat,.15,1.)
            P=np.concatenate([l.X,D,out[:,:2],out[:,2:3],col,(l.op*(.80+.2*l.rn[:,3]))[:,None],cv[:,None]],1).astype(F); Q=np.stack([(l.rn[:,3]*997).astype(int)%len(tex),l.cl],1).astype(np.int32); o=np.argsort(l.key,kind='stable'); P,Q=np.ascontiguousarray(P[o]),np.ascontiguousarray(Q[o]); LIB.lay(len(P),ptr(P),ptr(Q),ptr(can),ptr(hg),ptr(ix),w,h,ptr(tex),tex.shape[0],tex.shape[1],tex.shape[2],ptr(HOLD),3)
            keep=np.zeros((h,w),F)
        # her eyes, mouth and the flower's heart keep the finest drawing
        fine=soft(T,max(1,round(1.6*k))); kf=np.clip(.62*np.isin(ix,[FACE,LILY]).astype(F)+.40*(ix==SKIN)+.22*np.isin(ix,[HAIR,CLOTH,SPEAR,SPLASH]),0,1); kf=np.maximum(G(kf.astype(F),1.2*k),.72*fc)[...,None]; can=can*(1-kf)+fine*kf
        # light catches the ridges of the paint
        q=hg+.05*canvas(h,w); q=G(q,.7*k); rx,ry=cv2.Sobel(q,-1,1,0,ksize=3),cv2.Sobel(q,-1,0,1,ksize=3); im_=(rx*.7+ry*.7)*(1-.75*np.minimum(kf[...,0]*1.4,1)); can=can*(1+np.clip(im_*.055,-.09,.09))[...,None]
        # glow round the lily and the brightest light
        lm=G(((ix==LILY).astype(F)),1.) ; hs=[cv2.resize(G(cv2.resize((T*lm[...,None]),(w//4,h//4),interpolation=cv2.INTER_AREA),r*k/4),(w,h)) for r in(14,46,110)]; can=can+(1-can)*np.clip(hs[0]*.30+hs[1]*.55+hs[2]*.85,0,.6)*np.array([.80,.80,1.05],F)*s.halo; b=np.maximum(can-.80,0); can=can+.35*cv2.resize(G(cv2.resize(b,(w//4,h//4),interpolation=cv2.INTER_AREA),20*k/4),(w,h))
        y,x=np.mgrid[0:h,0:w].astype(F); vg=1-.17*ss(.42,1.05,np.hypot((x/w-.5)*1.25,(y/h-.48)*1.1)*1.4)[...,None]; s.first=False; return np.clip(can*vg*(1+.012*canvas(h,w))[...,None],0,1)
def load(d,n,f):
    im=cv2.imread(f'{d}/{n}_{f:03d}.png').astype(F)/255; q=np.load(f'{d}/{n}_{f:03d}.npz'); h,w=im.shape[:2]; return im,np.ascontiguousarray(q['ix']),cv2.resize(np.exp2(q['z'].astype(F)/2000),(w,h),interpolation=cv2.INTER_NEAREST),q['vec'].astype(F)/8,q['glow']
def main():
    d,o,n=sys.argv[1:4]; os.makedirs(o,exist_ok=True); F_=sorted(int(os.path.basename(q)[4:7]) for q in glob.glob(f'{d}/{n}_*.png')); a,b=(int(sys.argv[4]),int(sys.argv[5])) if len(sys.argv)>5 else (0,999); P=None; t=time.time(); prev=None; g=sorted(glob.glob(f'{d}/{n}_*.png')); print(n,*tone_for([g[0],g[len(g)//2],g[-1]]))
    for f in [q for q in F_ if a<=q<=b]:
        im,ix,z,vec,gl=load(d,n,f)
        if P is None: P=Painter(*im.shape[:2]); P.halo=dict(s11=1.,s12=.4,s13=.4,s14=1.,s15=.75,s16=.42).get(n,.6)
        fl=np.zeros((*vec.shape[:2],2),F) if prev is None else np.stack([-prev[...,2],prev[...,3]],-1); prev=vec
        cv2.imwrite(f'{o}/{n}_{f:03d}.png',(P.frame(im,ix,z,fl,gl)*255+.5).astype(np.uint8))
    print(n,'painted',len(F_),'pictures',round(time.time()-t,1),'s',[len(l.X) for l in P.L])
if __name__=='__main__': main()
