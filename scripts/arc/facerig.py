"""How her face moves. Everything works on the resting head of headfit.py (x = her left, y = up, z = front) and is plain Python, so the same rules shape the eyes (headfit.py) and play them (heroclip.py)."""
import numpy as np
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def crown(P,hair=False):
    """brings the top of her head to the proportions of her design board (hair ends 1.3 x eye-to-chin above the eyes); hair = closer to the skull as well"""
    O=np.array(P,float); x,y,z=np.array(P,float).T; d=np.maximum(y-180.2,0); O[:,1]=y-.18*d*ss(0,3.5,d)-(.09*np.maximum(y-188,0) if hair else 0); k=ss(150,173,y); O[:,2]=np.where(z<4,4+(z-4)*(1-(.26 if hair else .14)*k),z)
    O[:,0]=x*(1-(.07*ss(165,177,y)*ss(10,3,z) if hair else 0)-.09*ss(184,196,y))
    return O
def lay(P,back=9.5,nod=5.5):
    """carries her head back over the shoulders: the neck leans back from its root, then the head nods forward a little so her gaze stays level"""
    O=np.array(P,float); h=O[:,1].copy()
    for y0,z0,a,w in((150.,-2.,-back,ss(143,160,h)),(165.,0.,nod,ss(156,166,h))): t=np.radians(a)*w; c,s=np.cos(t),np.sin(t); y,z=O[:,1]-y0,O[:,2]-z0; O[:,1],O[:,2]=y0+c*y-s*z,z0+s*y+c*z
    return O
def petal(eye,xi=2.80,xo=7.50,n=140):
    """the open eye as a lotus petal lying on its side: two full curves that run out into a fine point at both corners"""
    EX,EY=eye[:2]; x=np.linspace(xi,xo,n); t=np.linspace(-1,1,n); ax=EY-.22+.50*(t+1)/2-.10*(1-t*t); w=lambda k:t+k*(1-t*t); u=np.c_[x,ax+1.24*np.clip(1-w(.16)**2,0,1)**1.30]; l=np.c_[x,ax-.72*np.clip(1-w(-.14)**2,0,1)**1.40]; return u,l
def turn(P,up,lo,upT,loT,eye,root=None,flat=None):
    """slides the lids over the eyeball: rim up -> upT, lo -> loT. root: take the angle of these points instead (lashes turn as a whole). flat: how far the fold above the lid is unrolled when the eye closes"""
    EX,EY,EZ,R=eye; Q=P if root is None else root; a=np.abs(Q[:,0]); x=np.clip(a,max(up[0,0],upT[0,0]),min(up[-1,0],upT[-1,0])); yz=lambda c:np.interp(x,c[:,0],c[:,1])-EY; an=lambda y:np.arctan2(y,np.sqrt(np.maximum(R*R-(x-EX)**2-y*y,.12)))
    pu,pl,qu,ql=an(yz(up)),an(yz(lo)),an(yz(upT)),an(yz(loT)); f=np.arctan2(Q[:,1]-EY,Q[:,2]-EZ); rho=np.hypot(Q[:,1]-EY,Q[:,2]-EZ); side=np.exp(-(np.maximum(a-x,x-a)/.55)**2); k=ss(5.6,3.7,rho)*(Q[:,2]>EZ-1.)*side
    d=np.where(f>.5*(pu+pl),(qu-pu)*ss(pu+.62,pu+.04,f)**np.where(qu<pu,1.5,1.),(ql-pl)*ss(pl-.50,pl-.04,f))*k; c,s=np.cos(d),np.sin(d); y,z=P[:,1]-EY,P[:,2]-EZ; O=P.copy()
    if flat is not None: m_,out,xb,rb=flat; q=np.clip((f-pu)/.62,0,1); r0=R+.12; rl=r0+(np.interp(x,xb,rb)-r0)*q**1.25; u=(a-up[0,0])/(up[-1,0]-up[0,0]); rn=np.where(out,np.minimum(rl,rho+.10),np.minimum(rho,rl-.12)); w=m_*ss(.0,.36,u)*ss(1.,.64,u)*(Q[:,2]>EZ-1.)*ss(0,.10,q)*ss(1.,.60,q); g=1+(rn/np.maximum(rho,.1)-1)*w; y,z=y*g,z*g
    O[:,1]=EY+c*y+s*z; O[:,2]=EZ+c*z-s*y; return O
MY=lambda a:168.08-.019*a*a                                 # line between her lips on the finished face
class Face:
    """neutral face in, any mix of blink, gaze, brows, smile and breath out"""
    def __init__(s,Z):
        s.V=Z['V'].astype(float); s.eye=tuple(float(q) for q in Z['eye']); s.up,s.lo=Z['up'].astype(float),Z['lo'].astype(float); s.H=Z['H'].astype(float); x,y,z=s.V.T; s.a=np.abs(x); s.sg=np.sign(x)
        F=Z['F']; n=np.cross(s.V[F[:,2]]-s.V[F[:,0]],s.V[F[:,3]]-s.V[F[:,1]]); ny=sum(np.bincount(F[:,k],n[:,1],len(s.V)) for k in range(4)); d=y-MY(s.a); EX,EY,EZ,R=s.eye; N=np.stack([sum(np.bincount(F[:,k],n[:,j],len(s.V)) for k in range(4)) for j in range(3)],1); N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9); rho=np.hypot(y-EY,z-EZ); out=(N[:,1]*(y-EY)+N[:,2]*(z-EZ))/np.maximum(rho,.1)>-.15
        f=np.arctan2(y-EY,z-EZ); xb=np.linspace(s.up[0,0],s.up[-1,0],16); rb=[]
        for q in xb: yu=np.interp(q,s.up[:,0],s.up[:,1])-EY; pu=np.arctan2(yu,np.sqrt(max(R*R-(q-EX)**2-yu*yu,.12))); k=out&(np.abs(s.a-q)<.22)&(f>pu+.54)&(f<pu+.70)&(z>EZ-1)&(rho<6); rb.append(np.median(rho[k]))
        s.flat=(out,xb,np.convolve(np.pad(rb,2,'edge'),np.ones(5)/5,'valid')); s.low=np.where(np.abs(d)<.42,(ny>0)*1.,(d<0)*1.)*ss(9,13,z)
        m=s.H.shape[0]//2; s.brow=np.r_[np.arange(560),m+np.arange(560)]; s.lash=np.r_[np.arange(560,m),m+np.arange(560,m)]; r=s.H[s.brow,0]; k=np.flatnonzero((y>177)&(y<184)&(z>8)); o=np.argpartition(((r[:,None]-s.V[k][None])**2).sum(-1),4,1)[:,:4]; s.near=k[o]; w=1/(((r[:,None]-s.V[s.near])**2).sum(-1)+.004); s.nw=w/w.sum(1,keepdims=True)
    def lids(s,blink,wide,squint,pitch):
        up,lo=s.up.copy(),s.lo.copy(); t=np.linspace(-1,1,len(up)); b=np.clip(1-t*t,0,1); o=up[:,1]-lo[:,1]; up[:,1]+=.20*wide*b+1.15*np.sin(pitch)*b*.8; lo[:,1]+=.26*squint*b+.45*np.sin(pitch)*b*.5; up[:,1]-=.10*squint*b; yc=lo[:,1]+.16*o-.10*b*(blink>0); u=up[:,1]+(yc-.05*b-up[:,1])*blink; l=lo[:,1]+(yc-lo[:,1])*blink; return np.c_[up[:,0],np.maximum(u,l-.05*b)],np.c_[lo[:,0],l]
    def pose(s,blink=0.,wide=0.,smile=0.,brow=0.,open=0.,pitch=0.):
        x,y,z=s.V.T; a=s.a; f=ss(7,12,z); g=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y-cy)/ry)**2)*f; P=s.V.copy(); D=np.zeros_like(P)
        def add(m,dx,dy,dz): D[:,0]+=s.sg*dx*m; D[:,1]+=dy*m; D[:,2]+=dz*m
        if smile: k=ss(.0,1.4,a); add(g(3.9,168.0,1.9,1.7)*k*smile,.62,.70,-.34); add(g(6.4,171.6,2.6,2.2)*smile,.12,.52,.32); add(g(0,167.9,2.2,1.5)*smile,0,.05,-.16); add(g(4.9,170.3,.9,1.5)*smile,.0,.05,-.10)
        if brow: add(g(4.6,181.2,4.6,2.0)*ss(177.9,179.8,y)*brow,0,.62,.03); add(g(1.6,180.4,1.9,1.8)*ss(178.0,179.6,y)*brow,.05,.48,0)
        if open: P[:,1]-=open*.30*s.low*np.clip(1-(a/3.0)**2,0,1)**.8*ss(162.5,166.4,y); add(g(0,163.2,4.5,3.0)*(y<167.4)*open,0,-.10,-.04)
        P+=D; U,Lw=s.lids(blink,wide,smile*.8,pitch); P=turn(P,s.up,s.lo,U,Lw,s.eye,None,(.9*ss(.1,1.,blink),)+s.flat); H=s.H.copy(); d=((P-s.V)[s.near]*s.nw[...,None]).sum(1); H[s.brow]+=d[:,None]
        q=H[s.lash]; n,k=q.shape[:2]; H[s.lash]=turn(q.reshape(-1,3),s.up,s.lo,U,Lw,s.eye,np.repeat(q[:,0],k,0)).reshape(n,k,3); return P,H
