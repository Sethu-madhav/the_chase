"""Bark, roots, moss and leaves shared by the vines set and the close-up trees (units: cm)."""
import math,numpy as np
from env_lib import *
up=np.array([0,0,1.])
def noise3(P,f,seed):
    r=np.random.default_rng(seed); return sum(np.sin(P@(r.normal(size=3)*f*k)+r.random()*6.28)/k for k in (1,1.7,2.9,4.3))/2.1
def smooth(P,k):
    for _ in range(k): P[1:-1]=.5*P[1:-1]+.25*(P[2:]+P[:-2])
    return P
def path(Q,step=1.4,fine=1e9,coarse=2.4,k=None):
    """smooth curve through control points; rows every `step` cm, wider apart after `fine` cm"""
    Q=np.asarray(Q,float); n=240; t=np.linspace(0,1,len(Q)); u=np.linspace(0,1,n); P=np.stack([np.interp(u,t,Q[:,j]) for j in range(3)],1); m=n//len(Q)//2; P=smooth(P,k or m*m//2); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    a=np.arange(0,min(fine,s[-1]),step); b=np.arange(fine,s[-1],step*coarse) if s[-1]>fine else np.zeros(0); q=np.r_[a,b,s[-1]]; return np.stack([np.interp(q,s,P[:,j]) for j in range(3)],1),q
def cells(u,v,nu,seed):
    """cell pattern that wraps round the trunk -> distance to nearest crack, cell id 0..1, distance to centre"""
    r=np.random.default_rng(seed); iu,iv=np.floor(u).astype(int),np.floor(v).astype(int); nv=iv.max()-iv.min()+3; T=r.random((nu,nv,3)); o=iv.min()-1; f1=np.full(u.shape,9.); f2=f1.copy(); idn=np.zeros(u.shape)
    for a in (-1,0,1):
        for b in (-1,0,1):
            cu,cv=iu+a,iv+b; h=T[cu%nu,cv-o]; d=np.hypot(cu+.12+.76*h[...,0]-u,cv+.12+.76*h[...,1]-v); n=d<f1; f2=np.where(n,f1,np.minimum(f2,d)); idn=np.where(n,h[...,2],idn); f1=np.where(n,d,f1)
    return f2-f1,idn,f1
OAK=dict(crack=rgb(44,32,30),lo=rgb(98,82,72),hi=rgb(158,146,128),odd=rgb(126,114,126))
WARM=dict(crack=rgb(48,34,28),lo=rgb(92,74,60),hi=rgb(146,126,102),odd=rgb(118,102,98))
PALE=dict(crack=rgb(84,72,62),lo=rgb(138,136,122),hi=rgb(188,184,166),odd=rgb(172,146,120))
def limb(P,R,s,seed,w=9.,asp=3.4,depth=.34,twist=0.,lobes=(),knots=(),pal=OAK,res=1.1,flat=1.):
    """bark-covered limb along P. w = width of a bark plate, lobes = (world angle, size, height) where roots flow into the trunk. Returns V,quads,normals,colours"""
    R=np.broadcast_to(np.asarray(R,float),(len(P),)); T=nrm(np.gradient(P,axis=0)); ref=np.array([.02,.99,.13]) if abs(T[0,1])<.8 else np.array([.99,.02,.13]); u0=np.zeros_like(P); u0[0]=nrm(np.cross(T[0],ref))
    for i in range(1,len(P)): q=u0[i-1]-T[i]*(u0[i-1]@T[i]); u0[i]=q/np.linalg.norm(q)
    w0=np.cross(T,u0); sides=int(np.clip(2*math.pi*R.max()/res,12,460)); th=np.arange(sides)/sides*2*math.pi; D=u0[:,None]*np.cos(th)[None,:,None]+w0[:,None]*np.sin(th)[None,:,None]; L=s[:,None]; U=np.broadcast_to(th/(2*math.pi),(len(P),sides)); rr=np.broadcast_to(R[:,None],U.shape).copy()
    wa=np.arctan2(D[...,1],D[...,0])
    for a,am,hs in lobes: rr=rr+am*np.exp(-L/hs*2.1)*np.exp((np.cos(wa-a-.25*np.sin(L/60+a))-1)*9)
    rr=rr*(1+.05*np.sin(th*2+L/57+seed)+.035*np.sin(th*3-L/41+2*seed)); kn=0.; warpv=0.
    for a,l0,kr,am in knots: d=np.hypot(np.angle(np.exp(1j*(th-a)))*R[:,None],(L-l0)*.8)/kr; rr=rr+am*kr*(np.exp(-(d-.75)**2*5)*.55-.75*np.exp(-d**2*7)); kn=np.maximum(kn,np.exp(-d**2*5)); warpv=warpv+np.exp(-d**2*.6)*2.2*np.tanh((L-l0)/kr*2.5)*kr/w/asp
    nu=max(4,int(round(2*math.pi*R.max()*.92/w))); Uw=U*nu+twist*L/w+.42*np.sin(L/(w*asp)*1.7+seed+2*np.sin(th*2+seed))+.20*np.sin(L/(w*1.1)+3*np.sin(th*3)); Vw=L/(w*asp)+.35*np.sin(th*3+seed)+.22*np.sin(th*nu*1.7+L/31)+warpv+50
    e,i_,_=cells(Uw,Vw,nu,seed); e2,i2,_=cells(Uw*2+7*0,Vw*2.7+.4*np.sin(Uw*5),nu*2,seed+1); c1,c2=ss(.02,.40,e),ss(.0,.34,e2); fb=.5+.5*np.sin(Uw*2*math.pi*2.0+2.2*np.sin(L/(w*1.6)+Uw*2.1)); fb2=.5+.5*np.sin(Uw*2*math.pi*5+3*np.sin(L/(w*.9)+Uw))
    h=.56*c1+c1*(.24*c2+.13*fb*c2+.08*fb2+.16*(i_-.5)); dep=depth*w*np.minimum(1,R/R.max()*1.15)[:,None]; rr=rr+dep*(h-.6); V=P[:,None]+D*rr[...,None]
    if flat!=1.: V[...,2]=P[:,None,2]+(V[...,2]-P[:,None,2])*flat
    X=V.reshape(-1,3); F=grid(len(P),sides,0,True); fn=np.cross(X[F[:,2]]-X[F[:,0]],X[F[:,3]]-X[F[:,1]]); Nn=np.zeros_like(X)
    for j in range(3): Nn[:,j]=sum(np.bincount(F[:,k],fn[:,j],len(X)) for k in range(4))
    Nn=nrm(Nn); f=np.sign((Nn*D.reshape(-1,3)).sum(1).mean()); Nn*=f; F=F if f>0 else F[:,::-1]
    m=np.clip(.04+.40*i_+.24*fb*c2+.16*fb2+.22*i2+.10*np.sin(L/37+th*2),0,1)[...,None]; c=pal['lo']*(1-m)+pal['hi']*m; o=ss(.72,.9,i_)[...,None]*.65; c=c*(1-o)+pal['odd']*o; k=(c1*(.55+.45*c2))[...,None]; c=pal['crack']*(1-k)+c*k; c=c*(1-.6*np.asarray(kn)[...,None] if len(knots) else 1.); return X,F,Nn,c.reshape(-1,3)
def pale(P,R,s,seed,res=1.1,lobes=()):
    """smooth silver bark with dark sideways dashes"""
    X,F,N,C=limb(P,R,s,seed,w=17,asp=1.6,depth=.02,pal=PALE,res=res,lobes=lobes); n=len(P); sd=len(X)//n; th=np.broadcast_to(np.arange(sd)/sd,(n,sd)); L=s[:,None]; pi2=2*math.pi
    m=np.clip(.55+.22*np.sin(L/29+2*np.sin(th*pi2+seed))+.16*np.sin(th*pi2*2+L/53)+.10*np.sin(L/3.1+2*np.sin(th*pi2*2)),0,1)[...,None]; C=PALE['lo']*(1-m)+PALE['hi']*m; pk=ss(.55,.95,np.sin(L/41+3*np.sin(th*pi2+seed)))[...,None]*.5; C=C*(1-pk)+PALE['odd']*pk
    g=np.random.default_rng(seed+4); a=np.zeros((n,sd)); y=8.                       # thin dark dashes that run round the trunk
    while y<s[-1]:
        c,wd,hh=g.random(),g.uniform(.05,.20),g.uniform(.35,.95); q=np.abs(np.mod(th-c+.5,1)-.5)/wd; a=np.maximum(a,1-ss(.55,1.,np.hypot(q,(L-y-.5*np.sin(th*20+y))/hh))); y+=g.exponential(3.4)+.8
    y=60.
    while y<s[-1]:                                               # dark eye-shaped scars where branches fell off
        c=g.random(); q=(np.mod(th-c+.5,1)-.5)*pi2*R.max(); r0=R.max()*g.uniform(.22,.42); d=np.hypot(q/(r0*1.5),(L-y+np.abs(q)*.45)/r0); a=np.maximum(a,1-ss(.55,1.05,d+.12*np.sin(q*1.3))); y+=g.uniform(45,110)
    k=np.clip(a*.86,0,1).reshape(-1,1); C=C.reshape(-1,3)*(1-k)+rgb(66,56,52)*k; low=np.clip(np.repeat(1.25*np.exp(-s/34),sd)[:,None]*(1.+.35*noise3(X,.12,seed)[:,None]),0,.92); C=C*(1-low)+rgb(94,82,66)*low; return X-N*(.35*k),F,N,C
def root_path(base,ang,Rt,L,hs,r0,seed,step=1.3,ground=height,wig=1.):
    """a root that flows out of the trunk, down, and snakes along the ground"""
    r=np.random.default_rng(seed); t=np.linspace(0,1,260); x=L*t**1.35; lat=wig*L*(.16*np.sin(t*4.2+r.random()*6.28)*t+.045*np.sin(t*11+r.random()*6.28)*t); c,s_=math.cos(ang),math.sin(ang); d=Rt*.70+x; X=base[0]+c*d-s_*lat; Y=base[1]+s_*d+c*lat; R=r0*(.35+.65*ss(0,.16,t))*(1-t)**.62*(1+.10*np.sin(t*17+seed))+1.; Z=ground(X,Y)+hs*np.exp(-x/(hs*.42))+R*.30*(1-t)-R*.55*t+2.2*np.sin(t*13+seed)*t*(1-t)*4*wig-7*ss(.84,1,t); P=np.stack([X,Y,Z],1); q=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; k=np.r_[np.arange(0,q[-1],step),q[-1]]; return np.stack([np.interp(k,q,P[:,j]) for j in range(3)],1),np.interp(k,q,R),k
def join(parts):
    n=0; V,F,N,C=[],[],[],[]
    for v,f,m,c in parts: V.append(v); F.append(f+n); N.append(m); C.append(c); n+=len(v)
    return np.concatenate(V),np.concatenate(F),np.concatenate(N),np.concatenate(C)
MOSS_LO,MOSS_HI=rgb(58,84,32),rgb(142,164,62)
def mossy(V,N,C,mk,lift=1.):
    """swell and tint the bark where moss will grow, so no dark gaps show between the tufts"""
    k=mk[:,None]; return V+N*k*(lift*(.8+.6*noise3(V,.13,8)))[:,None],C*(1-.92*k)+(MOSS_LO*.55+MOSS_HI*.24)*.92*k
def moss_on(name,V,F,N,mask,mat,per_cm2=3.,h=1.5,seed=1):
    """V,F (quads),N normals, mask 0..1 per vertex -> a soft carpet of tiny tufts on any surface"""
    r=np.random.default_rng(seed); T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]); T=T[mask[T].mean(1)>.04]; ar=np.linalg.norm(np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]),axis=1)/2; w=ar*mask[T].mean(1); n=int(w.sum()*per_cm2); i=np.searchsorted(np.cumsum(w)/w.sum(),r.random(n)).clip(0,len(T)-1); b=r.random((n,2)); q=b.sum(1)>1; b[q]=1-b[q]; b=np.c_[1-b.sum(1),b]; I=lambda a:np.einsum('ij,ij...->i...',b,a[T[i]]); P,Nn,mk=I(V),nrm(I(N)),I(mask)
    cl=.5+.5*np.sin(P[:,0]*.42+1.7*np.sin(P[:,1]*.31))*np.sin(P[:,1]*.47+P[:,2]*.38); H=h*(.35+.9*cl*mk)*r.uniform(.55,1.3,n); d=nrm(Nn+r.normal(0,.60,(n,3))+up*.10); s=nrm(np.cross(d,r.normal(size=(n,3)))); wd=((.15+.10*r.random(n))*(h/1.5)*(3./per_cm2)**.5)[:,None]; Q=np.stack([P-s*wd-Nn*.15,P+s*wd-Nn*.15,P+d*H[:,None]],1).reshape(-1,3); t=np.clip(.18+.50*cl+r.normal(0,.20,n),0,1)[:,None]; c=MOSS_LO*(1-t)+MOSS_HI*t; C=np.stack([c*.72,c*.72,c*1.10],1).reshape(-1,3); return mesh(name,Q,np.arange(3*n).reshape(-1,3),C,mat,sway=0.,normals=np.repeat(nrm(Nn+d*.25),3,0)),n
# ---------- ivy leaves: lobed, folded along the midrib ----------
def _ivy():
    K=np.array([[0,0],[-.10,.16],[-.10,.33],[.06,.50],[.24,.60],[.33,.44],[.42,.31],[.60,.27],[.80,.17],[1.02,0]]); o=np.concatenate([K,K[-2:0:-1]*[1,-1]]); z=.10*np.abs(o[:,1]); O=np.c_[o,z]; mid=np.array([[.12,0,-.02],[.40,0,-.03],[.68,0,-.02]]); n=len(O); near=lambda p:n+int(np.argmin(np.abs(mid[:,0]-p))); F=[]
    for i in range(n):
        j=(i+1)%n; a,b=near(O[i,0]),near(O[j,0]); F.append([i,j,a])
        if a!=b: F.append([j,b,a])
    k=.92+.22*np.exp(-(np.abs(O[:,1])*4)**2); return np.r_[O,mid],np.array(F),np.r_[k,[1.30]*3]
IO,IF,IK=_ivy(); IN=len(IO)
def ivy(P,dr,N,L,c,curl=.18):
    n=len(P); dr=nrm(dr); s=nrm(np.cross(dr,N)); N=np.cross(s,dr); L=L[:,None,None]; o=IO[None]; V=P[:,None]+L*(dr[:,None]*o[...,0:1]+s[:,None]*o[...,1:2]+N[:,None]*(o[...,2:3]-curl*o[...,0:1]**2)); return V.reshape(-1,3),(np.arange(n)[:,None,None]*IN+IF).reshape(-1,3),(c[:,None]*IK[None,:,None]).reshape(-1,3)
LO,HI=rgb(38,78,34),rgb(126,162,64)
def leafcol(n,r,a=.5): m=np.clip(r.normal(a,.26,n),0,1)[:,None]; return LO*(1-m)+HI*m
OV=np.array([[0,0,0],[.35,.27,.07],[.70,.22,.06],[1,0,-.05],[.70,-.22,.06],[.35,-.27,.07],[.5,0,0]]); OF=np.array([[0,6,1],[1,6,2],[2,6,3],[3,6,4],[4,6,5],[5,6,0]])
def ovals(P,dr,N,L,c):
    n=len(P); dr=nrm(dr); s=nrm(np.cross(dr,N)); N=np.cross(s,dr); V=P[:,None]+L[:,None,None]*(dr[:,None]*OV[None,:,0:1]+s[:,None]*OV[None,:,1:2]+N[:,None]*OV[None,:,2:3]); return V.reshape(-1,3),(np.arange(n)[:,None,None]*7+OF).reshape(-1,3),np.repeat(c[:,None]*np.array([.9,1,1.05,1.1,1.05,1,1.2])[None,:,None],1,0).reshape(-1,3)
def crown(name,C,R,n,mat,seed,size=(8,15),a=.5):
    r=np.random.default_rng(seed); C=np.asarray(C); k=r.integers(len(C),size=n); d=nrm(r.normal(size=(n,3))); P=C[k]+d*(R*r.random(n)**.45)[:,None]*[1,1,.65]; Nn=nrm(d*.5+up+r.normal(0,.35,(n,3))); V,F,c=ovals(P,d+r.normal(0,.6,(n,3))-up*.35,Nn,r.uniform(*size,n),leafcol(n,r,a)*(.75+.35*np.clip(d[:,2:3]+.4,0,1))); return mesh(name,V,F,c,mat,sway=.5)
