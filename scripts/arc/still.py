"""Puts the picture together the way a compositor would: painted swamp, painted girl, then light in the air, glow, dust, grade.
python scripts/arc/still.py <figure passes> <set passes> <tiger passes> <out.png> [folder with the pencil pictures] [mean brightness] [red/blue ratio]"""
import sys,os,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import figure as FG, backdrop as BG
from figure import F,ss,lerp,rgb
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
def air(h,w,rng,src=(.60,-.35),n=26):
    """light shafts: soft bands that fan out from a point above the picture"""
    yy,xx=np.mgrid[0:h,0:w].astype(F); X,Y=xx/w-src[0],(yy/h-src[1])*h/w; an=np.arctan2(X,Y); L=np.zeros((h,w),F)
    for _ in range(n): c,s_=rng.uniform(-.75,.62),rng.uniform(.018,.075); L+=rng.uniform(.3,1.)*np.exp(-((an-c)/s_)**2)*(.8+.2*np.sin(an*rng.uniform(60,160)+rng.uniform(0,6)))
    return np.clip(L/2.2,0,1.2)*ss(1.15,.05,yy/h)
def dust(O,rng,cam,lily,n=70):
    """pollen as small hand-placed dabs; pink ones rise from the flower"""
    h,w=O.shape[:2]; D=np.zeros_like(O)
    def dab(x,y,r,c,soft): 
        R=int(r*3+3); xi,yi=int(x),int(y); x0,x1,y0,y1=max(xi-R,0),min(xi+R,w),max(yi-R,0),min(yi+R,h)
        if x0>=x1 or y0>=y1: return
        gy,gx=np.mgrid[y0:y1,x0:x1].astype(F); a=rng.uniform(0,3.1); u=(gx-x)*np.cos(a)+(gy-y)*np.sin(a); v=-(gx-x)*np.sin(a)+(gy-y)*np.cos(a); D[y0:y1,x0:x1]+=(ss(r*(1+soft),r*(1-soft*.7),np.hypot(u,v*rng.uniform(1.,1.7)))[...,None]*c)
    for _ in range(n):
        x,y=rng.uniform(0,w),rng.beta(1.6,1.5)*h; big=rng.random()<.07; r=rng.uniform(5,11) if big else rng.uniform(.7,1.9); dab(x,y,r,np.array([1.,.93,.62],F)*(rng.uniform(.03,.09) if big else rng.uniform(.10,.55)),.8 if big else .35)
    for _ in range(38):
        t=rng.random()**1.4; x=lily[0]+rng.normal(0,18+70*t); y=lily[1]-rng.uniform(-30,1)*0-t*330+rng.normal(0,24); dab(x,y,rng.uniform(.9,2.8)*(1-.4*t),np.array([1.,.42,.62],F)*rng.uniform(.5,1.8)*(1-.6*t),.35)
    return O+D
def filmic(x): a,b,c,d,e=2.51,.03,2.43,.59,.14; x=x*.62; return np.clip(x*(a*x+b)/(x*(c*x+d)+e),0,1)
def pencil(Y,f,A=None,scene=False,clean=0):
    """lays Grease Pencil lines over the painting; lines in the swamp take the light of the place they are in"""
    if not os.path.exists(f): print('missing',f); return Y
    q=cv2.imread(f,-1).astype(F); q/=65535. if q.max()>255 else 255.; q=cv2.resize(np.dstack([q[...,2::-1]*q[...,3:],q[...,3]]),(Y.shape[1],Y.shape[0]),interpolation=cv2.INTER_AREA); c,a=q[...,:3],q[...,3:]
    if clean: _,j,st,_=cv2.connectedComponentsWithStats((q[...,3]>.08).astype(np.uint8),connectivity=8); q=q*(st[:,4]>clean)[j][...,None]      # no crumbs
    if scene: q=G(q,.55); c,a=q[...,:3]*np.clip(G(Y.mean(2).astype(F),10)*3.0+.14,.14,1.)[...,None],q[...,3:]*(1-A)[...,None]; c=c*(1-A)[...,None]
    return Y*(1-a)+c
def match(Y,mean,rb):
    """last grade: lifts the picture to a mean brightness and cools it to a red/blue ratio"""
    k=np.array([.2126,.7152,.0722],F); g,t=1.,1.
    for _ in range(14):
        Z=np.clip(Y,0,1)**g*np.array([1/t,1.,t],F); Z=Z/(1+np.clip(Z-.92,0,None)*1.2); L=(Z@k).mean(); q=Z[...,0].mean()/Z[...,2].mean(); g*=1+.9*(L/mean-1); t*=(q/rb)**.45
    print('mean',round(float(L),4),'red/blue',round(float(q),4),'gamma',round(float(g),3),'cool',round(float(t),3)); return Z
def still(fig,sett,tiger,seed=9,ink=None,goal=None):
    rng=np.random.default_rng(seed); B,e=BG.backdrop(sett,tiger=tiger); h,w=B.shape[:2]; O,A,ex=FG.paint(fig); dn=lambda q:cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); O,A,rim=dn(O),dn(A),dn(ex['rim'])
    B=lerp(B,G(B,2.2),(.55*(1-e['tiger']))[...,None])*.80; B+=air(h,w,rng)[...,None]*np.array([.62,.86,.62],F)*.075                                             # background a touch out of focus, shafts behind her
    hz=G(B,60); wrap=np.clip(G(1-A,7)*1.25,0,1)*A; O=O+hz*(wrap[...,None]*.42)+hz*A[...,None]*.05; O=O*.80; X=O+B*(1-A)[...,None]
    c=ex['cam']; q=c[:3,:3].T@(ex['lily']-c[:3,3]); lp=((q[0]/-q[2]*ex['lens']/36+.5)*w,(.5-q[1]/-q[2]*ex['lens']/36*w/h)*h); yy,xx=np.mgrid[0:h,0:w].astype(F); dl=np.hypot(xx-lp[0],yy-lp[1])/w; X+=np.exp(-(dl/.085)**2)[...,None]*np.array([1.,.20,.42],F)*.060+np.exp(-(dl/.20)**2)[...,None]*np.array([1.,.25,.5],F)*.020
    X=dust(X,rng,c,lp); y_=X.max(2,keepdims=True); hot=X*ss(.62,1.5,y_); X+=G(hot,4)*.14+G(hot,16)*.14+G(hot,52)*.20; k=e['eyes']*(1-A); g=np.array([1.,.52,.10],F); X+=(G(k,6)*.30+G(k,22)*1.1+G(k,60)*2.2)[...,None]*g
    X*=(1-.24*ss(.45,1.0,np.hypot((xx/w-.47)*1.05,(yy/h-.44)*.95)))[...,None]
    Y=filmic(X*1.30)**(1/2.2)
    if ink: Y=pencil(Y,ink+'/ink_back.png',A,True); Y=pencil(Y,ink+'/ink_line.png',clean=70); Y=pencil(Y,ink+'/ink_front.png')
    l=Y.mean(2,keepdims=True); Y=Y+(1-ss(.0,.42,l))*np.array([-.012,.006,.016],F)+ss(.5,1.,l)*np.array([.016,.006,-.016],F); Y=l+(Y-l)*.97; Y=Y*Y*(3-2*Y)*.35+Y*.65; Y=match(np.clip(Y,0,1),*goal) if goal else Y
    M=lambda ch,s:cv2.warpAffine(ch,np.array([[s,0,(1-s)*w/2],[0,s,(1-s)*h/2]],F),(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); Y=np.stack([M(Y[...,0].astype(F),1.0007),Y[...,1],M(Y[...,2].astype(F),.9993)],-1); gr=G(rng.normal(0,1,(h,w)).astype(F),.7); Y=Y+gr[...,None]*.020*(1-.6*l); return np.clip(Y,0,1),dict(B=B,O=O,A=A,ex=ex,e=e)
if __name__=='__main__': v=sys.argv; Y,_=still(*v[1:4],ink=v[5] if len(v)>5 else None,goal=tuple(map(float,v[6:8])) if len(v)>7 else None); cv2.imwrite(sys.argv[4],(Y[...,::-1]*255+.5).astype(np.uint8)); print('saved',sys.argv[4])
