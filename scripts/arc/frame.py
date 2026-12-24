"""Puts one film frame together: painted swamp out of focus behind her, painted girl, light in the mist, glow of the lily, pollen, pencil, grade.
python frame.py <folder> <out folder> <frame names of one shot> [plant=frame,frame]      (plant = the frames that decide where the dabs of the swamp sit)"""
import sys,os,time,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import figure as FG
from figure import F,ss,lerp,rgb
from swamp import Swamp
from looks import LOOK
from still import filmic
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
def project(Z,p,w,h): c=Z['cam'].astype(float); q=(np.atleast_2d(p)-c[:3,3])@c[:3,:3]; f=float(Z['lens'])/36*w; z=np.maximum(-q[:,2],1e-3); return q[:,0]/z*f+w/2,h/2-q[:,1]/z*f,-q[:,2]
def paste(q,Z,w,h):
    """her crop (3840 wide picture) goes back to its place in the frame"""
    b=Z['box']; x0,y1=int(b[0]*3840),int(b[3]*2160); y0=2160-y1; ph,pw=q.shape[:2]; X0,Y0=x0&1,y0&1; q=cv2.copyMakeBorder(q,Y0,(ph+Y0)&1,X0,(pw+X0)&1,cv2.BORDER_CONSTANT); q=cv2.resize(q,(q.shape[1]//2,q.shape[0]//2),interpolation=cv2.INTER_AREA); o=np.zeros((h+2,w+2)+q.shape[2:],F); y,x=y0//2,x0//2; o[y:y+q.shape[0],x:x+q.shape[1]]=q[:h+2-y,:w+2-x]; return o[:h,:w]
def focus(B,d,f0,k,her):
    """soft focus: the further from her distance, the softer; k = strength in picture points"""
    if k<=0: return B
    c=np.clip(np.abs(1-f0/np.maximum(d,1.)),0,1)*np.where(d<f0,.9,1)*k; O=B; last=0.
    for s in(k*.18,k*.4,k*.7,k): w_=G(ss(last,s,c),max(s*.6,.8)); O=lerp(O,G(B,s),w_[...,None]); last=s*.55
    return O
def shafts(Z,look,w,h):
    """soft light bands that come down from the bright place in the sky"""
    az,el=np.radians(look['glow'][0]),np.radians(58); c=Z['cam'][:3,3].astype(float); x,y,z=project(Z,c+1000*np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]),w,h)
    if z[0]<20: return np.zeros((h,w),F)
    yy,xx=np.mgrid[0:h,0:w].astype(F); X,Y=(xx-x[0])/w,(yy-y[0])/w; an=np.arctan2(X,Y); L=np.zeros((h,w),F); g=np.random.default_rng(4)
    for _ in range(34): m,s_=g.uniform(-1.1,1.1),g.uniform(.016,.06); L+=g.uniform(.3,1.)*np.exp(-((an-m)/s_)**2)
    return np.clip(L/2.2,0,1.2)*ss(1.1,.10,yy/h)
def pollen(X,Z,d,look,f,w,h,near=260,n=520):
    """little lights that hang in the air of the swamp; the camera moves through them"""
    g=np.random.default_rng(21); a=np.radians(look['glow'][0]); c0=np.asarray(look['at'],float); p=c0+g.uniform(-1,1,(n,3))*[900,900,170]+[0,0,120]; t=f/24.; ph=g.uniform(0,6.28,(n,3)); p=p+np.sin(ph+t*g.uniform(.25,.7,(n,3)))*[14,14,9]+np.array([5,2,2])*t; x,y,z=project(Z,p,w,h); r=g.uniform(.20,.55,n); br=g.uniform(.25,1.,n); D_=np.zeros_like(X)
    for i in np.flatnonzero((z>30)&(x>-20)&(x<w+20)&(y>-20)&(y<h+20)):
        xi,yi=int(np.clip(x[i],0,w-1)),int(np.clip(y[i],0,h-1))
        if d[yi,xi]<z[i]: continue
        cz=abs(1-near/z[i]); q=np.clip(r[i]*look['lens_px']/z[i],.6,3.2); s=q+min(cz*look['blur']*1.3,11.); am=br[i]*min(1.,(q/s)**1.35)*np.exp(-max(z[i]-300,0)/900.); R=int(s*2+3); y0,y1,x0,x1=max(yi-R,0),min(yi+R+1,h),max(xi-R,0),min(xi+R+1,w); gy,gx=np.mgrid[y0:y1,x0:x1].astype(F); D_[y0:y1,x0:x1]+=ss(s*1.25,s*.6,np.hypot(gx-x[i],gy-y[i]))[...,None]*np.array([1.,.95,.78],F)*(.95*am)
    return X+D_
def sparks(X,lp,sc,f,n=34):
    """pink motes that rise from the flower"""
    h,w=X.shape[:2]; g=np.random.default_rng(6); D_=np.zeros_like(X)
    for _ in range(n):
        ph,sp,ox,r,b=g.random(),g.uniform(.25,.6),g.normal(0,1),g.uniform(.8,2.3),g.uniform(.5,1.6); t=(ph+f/24*sp)%1; x=lp[0]+(ox*(2+7*t)+np.sin(t*5+ph*20)*1.2)*sc; y=lp[1]-(t*30)*sc; s=max(r*(.5+sc*.06)*(1-.4*t),.7); R=int(s*2+2); xi,yi=int(x),int(y); y0,y1,x0,x1=max(yi-R,0),min(yi+R+1,h),max(xi-R,0),min(xi+R+1,w)
        if y0<y1 and x0<x1: gy,gx=np.mgrid[y0:y1,x0:x1].astype(F); D_[y0:y1,x0:x1]+=ss(s*1.3,s*.6,np.hypot(gx-x,gy-y))[...,None]*np.array([1.,.40,.60],F)*(b*np.sin(np.pi*t))
    return X+D_
def ink(Y,f,w,h,mask=None,light=False):
    if not os.path.exists(f): print('missing',f); return Y
    q=cv2.imread(f,-1).astype(F)/255; q=np.dstack([q[...,2::-1]*q[...,3:],q[...,3]]); q=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA) if q.shape[1]!=w else q
    if mask is not None: q=q*(1-mask)[...,None]
    c,a=q[...,:3],q[...,3:]
    if light: c=c*np.clip(G(Y.mean(2).astype(F),10)*2.2+.20,.2,1.)[...,None]
    return Y*(1-a)+c
K_=np.array([.2126,.7152,.0722],F)
def tone(X,e): return (filmic(X*e)/.88)**(1/2.2)
def grade(Y,cool=1.):
    """last colours: plum in the shadows, gold in the lights, a little more colour"""
    l=Y.mean(2,keepdims=True); Y=Y+(1-ss(.0,.42,l))*np.array([.012,-.002,.024],F)+ss(.45,1.,l)*np.array([.026,.008,-.034],F); Y=l+(Y-l)*1.08; Y=np.clip(Y,0,1); Y=Y*Y*(3-2*Y)*.62+Y*.38; Z=Y*np.array([1/cool,1.,cool],F); return Z/(1+np.clip(Z-.95,0,None)*1.2)
def exposure(X,look):
    """how far the lens is opened so that the picture gets the wanted brightness (found once per shot, then fixed)"""
    if look.get('expo'): return look['expo']
    q=cv2.resize(X.astype(F),(X.shape[1]//4,X.shape[0]//4),interpolation=cv2.INTER_AREA); e=1.5
    for _ in range(14): e*=1+1.5*(look['mean']/float((grade(tone(q,e),look['cool'])*K_).sum(2).mean())-1)
    return e
def frame(fo,name,sw,look,out=None,scale=1):
    t0=time.time(); Z={k:v for k,v in np.load(f'{fo}/{name}.npz').items()}; f=int(Z['f']); fg=np.load(f'{fo}/{name}_g.npz'); B,i=sw.paint(Z); h,w=B.shape[:2]; O,A,ex=FG.paint([f'{fo}/{name}_g.npz',f'{fo}/{name[:3]}_mesh.npz'],look=dict(light={**FG.SUN,**look.get('light',{})})); O,A,cl,rim=[paste(np.asarray(q,F),fg,w,h) for q in(O,A,(ex['cls']==FG.LILY),ex['rim'])]; look=dict(look); P=fg['P']; c=Z['cam'][:3,3]; f0=float(np.median(np.linalg.norm(P[fg['I']%100!=FG.LILY]-c,axis=1))); d=np.where(i['her'],f0,i['d']); look['lens_px']=float(Z['lens'])/36*w; look['at']=P[:].mean(0)
    B=focus(B,i['d'],f0,look['blur'],i['her'])*look.get('back',.60); sh=shafts(Z,look,w,h); B+=(sh*(1-np.exp(-np.minimum(i['d'],1e4)/900.)))[...,None]*np.array([1.,.88,.60],F)*.17
    hz=G(B,60); wrap=np.clip(G(1-A,7)*1.25,0,1)*A; O=O*(.80*look.get('girl',1.))+hz*(wrap[...,None]*.42)+hz*A[...,None]*(.05+look.get('air',0.)); X=O+B*(1-A)[...,None]
    x,y,z=project(Z,Z['lily'],w,h); lp=(x[0],y[0]); sc=look['lens_px']/max(z[0],1.); yy,xx=np.mgrid[0:h,0:w].astype(F); dl=np.hypot(xx-lp[0],yy-lp[1])/sc; seen=np.clip(cl.sum()/max((9*sc)**2*1.2,1),0,1); k=look.get('lily_glow',1.)*seen; X+=np.exp(-(dl/9.)**2)[...,None]*np.array([1.,.20,.42],F)*(.10*k)+np.exp(-(dl/26.)**2)[...,None]*np.array([1.,.25,.5],F)*(.045*k)
    X=pollen(X,Z,d,look,f,w,h,f0); X=sparks(X,lp,sc,f) if seen>.2 else X; y_=X.max(2,keepdims=True); hot=X*ss(.62,1.5,y_); X+=G(hot,4)*.12+G(hot,16)*.12+G(hot,52)*.18; X*=(1-look.get('vig',.10)*ss(.45,1.0,np.hypot((xx/w-.5)*1.05,(yy/h-.46)*.95)))[...,None]; e_=exposure(X,look); Y=tone(X,e_)
    Y=ink(Y,f'{fo}/{name}_ib.png',w,h,np.clip(A+ss(1.2,3.2,np.clip(np.abs(1-f0/np.maximum(i['d'],1)),0,1)*look['blur']),0,1),True); Y=ink(Y,f'{fo}/{name}_if.png',w,h); Y=grade(Y,look['cool']); m=((Y*K_).sum(2).mean(),Y[...,0].mean()/Y[...,2].mean()); g_=G(np.random.default_rng(f).normal(0,1,(h,w)).astype(F),.7); l=Y.mean(2,keepdims=True); Y=np.clip(Y+g_[...,None]*.018*(1-.6*l),0,1)
    if out: cv2.imwrite(f'{out}/{name}.png',(Y[...,::-1]*255+.5).astype(np.uint8))
    print(name,'sky on her',round(float(np.percentile(fg['L_sky'].astype(float),90)),2),'focus',round(f0),'exposure',round(float(e_),3),'brightness, red/blue',tuple(round(float(v),3) for v in m),'sec',round(time.time()-t0,1),flush=True); return Y,e_
if __name__=='__main__':
    v=sys.argv; fo,out=v[1:3]; N=[a for a in v[3:] if '=' not in a]; pl=next((a[6:].split(',') for a in v[3:] if a.startswith('plant=')),[N[0]]); os.makedirs(out,exist_ok=True); look=LOOK[N[0][:3]]; sw=Swamp(look); sw.plant([dict(np.load(f'{fo}/{n}.npz')) for n in pl]); [frame(fo,n,sw,look,out) for n in N]
