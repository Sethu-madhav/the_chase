"""Paints the swamp of a film shot. Every brush dab is planted on a model (or on the sky), so it stays there when the camera moves.
s=Swamp(LOOK['s11']); s.plant([passes of a few frames]); rgb,info = s.paint(passes)"""
import numpy as np,cv2,ctypes
from figure import LIB,_p,F,ss,lerp,rgb,nrm,cover
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s); WATER,PAD,GRASS,LEAF,WOOD,ROCK,PETAL,SPLASH,FLY,SOIL=range(21,31)
PAL={LEAF:(rgb(48,84,108),rgb(74,142,134),rgb(255,230,128)),GRASS:(rgb(50,84,108),rgb(96,150,128),rgb(255,232,136)),WOOD:(rgb(66,62,112),rgb(146,126,146),rgb(255,234,206)),ROCK:(rgb(82,82,138),rgb(170,158,178),rgb(255,240,216)),PAD:(rgb(20,72,126),rgb(44,152,152),rgb(226,240,150)),PETAL:(rgb(140,40,110),rgb(232,104,160),rgb(255,214,214)),SPLASH:(rgb(90,140,190),rgb(180,214,232),rgb(255,252,240)),FLY:(rgb(24,60,110),rgb(60,150,190),rgb(236,246,232)),SOIL:(rgb(78,66,104),rgb(158,132,136),rgb(250,226,190))}
LAY=((52,17,4.6,.80),(26,8.5,3.0,.60),(12,4.0,2.0,.45))          # dab length and width in picture points, cover, strength
class Swamp:
    def __init__(s,look,seed=5): s.k=look; s.rng=np.random.default_rng(seed); s.S=[[] for _ in LAY]
    def rays(s,Z,h,w): f=float(Z['lens'])/36*w; y,x=np.mgrid[0:h,0:w].astype(F); v=np.stack([(x+.5-w/2)/f,-(y+.5-h/2)/f,-np.ones_like(x)],-1); return nrm(v)@Z['cam'][:3,:3].T.astype(F),f
    def mist(s,D,hf):
        """bright air in one direction, darker and bluer away from it"""
        az=np.degrees(np.arctan2(D[...,1],D[...,0])); el=np.degrees(np.arcsin(np.clip(D[...,2],-1,1))); da=(az-s.k['glow'][0]+180)%360-180; r=np.hypot(da/hf*1.15,(el-s.k['glow'][1])/hf*1.7); c=lerp(rgb(255,250,234),rgb(248,234,226),ss(.0,.20,r)[...,None]); c=lerp(c,rgb(190,208,238),ss(.12,.46,r)[...,None]); return lerp(c,rgb(122,164,224),ss(.40,1.1,r)[...,None])
    def sky(s,D,hf):
        """blue morning sky with ivory clouds, brightest where the sun comes from"""
        az=np.arctan2(D[...,1],D[...,0]); el=np.arcsin(np.clip(D[...,2],-1,1)); c=lerp(rgb(214,226,238),rgb(112,168,226),ss(.02,.62,el)[...,None]); n=0.
        for i,(a,b,k) in enumerate(((3.1,7.,1.),(6.7,15.,.55),(14.,30.,.30))): n=n+k*np.sin(az*a+1.7*np.sin(el*b*.6+i*2.1)+i)*np.sin(el*b+1.3*np.sin(az*a*1.4+i*1.3)+i*.7)
        cl=ss(.10,.75,n+.25); c=lerp(c,lerp(rgb(206,204,226),rgb(255,246,226),ss(.3,1.1,n)[...,None]),(cl*.9)[...,None]); r=np.hypot((np.degrees(az)-s.k['glow'][0]+180)%360-180,(np.degrees(el)-s.k['glow'][1])*1.3)/hf; return lerp(rgb(255,251,238),c,ss(.02,.34,r)[...,None])
    def load(s,Z):
        I=Z['I'].astype(np.int32); her=I>100; I=np.where(her,0,I); h,w=I.shape; D,f=s.rays(Z,h,w); P=Z['P']; d=np.linalg.norm(P-Z['cam'][:3,3],axis=2).astype(F); sky=I==0; Q=np.where(sky[...,None],D*1000.+Z['cam'][:3,3].astype(F)*0,P).astype(F); d=np.where(sky,1e5,d); band=np.where(sky,30,np.floor(np.log2(np.maximum(d,40.))).astype(int)); return I,her,D,f,P,d,Q,band
    def plant(s,frames):
        """chooses where the dabs sit, from what the camera sees in these frames"""
        for n,Z in enumerate(frames):
            I,her,D,f,P,d,Q,band=s.load(Z); h,w=I.shape; N=nrm(Z['N'].astype(F)); up=Z['cam'][:3,1].astype(F); right=Z['cam'][:3,0].astype(F); f1=f*1920/w
            for q,(L,W,cov,mx) in enumerate(LAY):
                m=int(1920*1080*cov/(L*W)); yx=np.stack([s.rng.integers(0,h,m),s.rng.integers(0,w,m)],1); y,x=yx.T; k=~her[y,x]; k&=~((q==0)&np.isin(I[y,x],[LEAF,GRASS,PETAL,FLY,SPLASH])&(d[y,x]<1500)); k&=~((q==2)&(d[y,x]>2200))
                if n:                                              # later frames only fill what is still empty
                    j=s.find(q,Q[y,x],band[y,x])[0]; k&=j<0
                y,x=y[k],x[k]; c=I[y,x]; C=Q[y,x]; dd=np.where(c==0,1000.,d[y,x]); cm=dd/f1; nn=np.where((c==0)[:,None],-D[y,x],N[y,x]); nn=np.where((c==WATER)[:,None],np.array([0,0,1.],F),nn)
                t=np.where((c==WATER)[:,None]|(c==0)[:,None],right,0*nn); t=np.where(np.isin(c,[GRASS,WOOD,SPLASH])[:,None],np.array([0,0,1.],F),t); rnd=nrm(s.rng.normal(0,1,nn.shape)).astype(F); t=np.where(np.isin(c,[LEAF,PETAL,PAD,ROCK,FLY,SOIL])[:,None],rnd,t); t=nrm(t-(t*nn).sum(1,keepdims=True)*nn+1e-6); b=np.cross(nn,t); a=np.radians(s.rng.normal(0,np.where(c==WATER,3.,np.where(c==0,24.,14.))))[:,None]; t=t*np.cos(a)+b*np.sin(a)
                l=L*cm*s.rng.uniform(.65,1.25,len(c)); w_=W*cm*s.rng.uniform(.65,1.25,len(c)); g=np.abs((D[y,x]*nn).sum(1)); l=np.where(c==WATER,l*2.1,l); w_=np.where(c==WATER,w_*.8/np.maximum(g,.06),w_); sm=np.isin(c,[LEAF,PETAL,FLY,GRASS]); l,w_=np.where(sm,l*.75,l),np.where(sm,w_*.8,w_); s.S[q].append((C,nn,t,np.stack([l,w_],1),s.rng.random(len(c)),band[y,x]))
        s.S=[[tuple(np.concatenate([a[i] for a in q]) for i in range(6))] for q in s.S]
    def find(s,q,Q,band):
        """topmost dab for every point; near and far places are searched apart because their dabs differ in size"""
        n=len(Q); j=np.full(n,-1,np.int32); a,u,v=[np.zeros(n,F) for _ in range(3)]; sd=[np.concatenate([e[i] for e in s.S[q]]) for i in range(6)] if len(s.S[q]) else None
        if sd is None: return j,a,u,v
        for b in np.unique(band):
            k=np.flatnonzero(band==b); z=np.flatnonzero(np.abs(sd[5]-b)<=1)
            if not len(z): continue
            r=cover(Q[k],[np.ascontiguousarray(sd[i][z],F) for i in range(5)],.55); j[k]=np.where(r[0]>=0,z[np.maximum(r[0],0)],-1); a[k],u[k],v[k]=r[1:]
        return j,a,u,v
    def light(s,Z,I,D,f,d,near):
        """flat lit colours before the brush: shadow, middle, light"""
        h,w=I.shape; hf=np.degrees(2*np.arctan(.5*w/f)); mist=s.mist(D,hf); N=nrm(Z['N'].astype(F)); K,R,B,LI,SK=[Z['L_'+g].astype(F).copy() for g in('key','rim','bounce','lily','sky')]; SU=Z['suns']
        lf=np.isin(I,[LEAF,GRASS,PETAL]); q=(Z['RN'].view(np.uint16).astype(np.int64)<<16|Z['RI'].view(np.uint16))[lf]; RI=Z['RI'].astype(F)
        if len(q): _,q=np.unique(q,return_inverse=True); cnt=np.maximum(np.bincount(q),1); [v.__setitem__(lf,(np.bincount(q,v[lf])/cnt)[q]) for v in(K,R,SK)]
        for ids in((LEAF,),(GRASS,)):                              # sun falls on whole clumps of leaves, as a painter would block it in
            m=np.isin(I,ids)
            if m.any(): mf=m.astype(F); sg=11.*w/1920; q=lambda V:(G(V*mf,sg)/np.maximum(G(mf,sg),.02)); kk,rr=q(K),q(R); K[m]=(.62*ss(.03,.26,kk)*(.45+.75*ss(.0,.3,K))+.42*ss(.06,.3,K))[m]*.62; R[m]=(.55*ss(.03,.24,rr)*(.4+.8*ss(.0,.3,R))+.45*ss(.05,.3,R))[m]*.5
        face=lambda i:np.clip((N*nrm(SU[i].astype(F))).sum(-1),0,1); solid=np.isin(I,[WOOD,ROCK,PAD,SOIL,FLY]); kt=(ss(.05,.16,K)*.5+ss(.30,.48,K)*.5)*np.where(solid,.35+.95*face(0),1); rt=(ss(.05,.15,R)*.55+ss(.28,.42,R)*.45)*np.where(solid,.35+.95*face(1),1); ao=np.clip(SK,0,1)**1.3; C=np.zeros((h,w,3),F); alb=np.clip(Z['C'].astype(F),0,1); pj=np.modf(np.sin((Z['L']+1)*12.9898)*43758.5453)[0].astype(F)
        for c,(sh,mi,li) in PAL.items():
            m=I==c
            if not m.any(): continue
            v=((.84+.32*RI[m]) if c in(LEAF,GRASS) else (1+(.20 if c==WOOD else .12)*(pj[m]-.3)))[:,None]; M,Lt=mi,li
            if c in(PAD,ROCK,SOIL): g=alb[m]; gm=g/np.maximum(g.mean(1,keepdims=True),1e-3); M=mi*lerp(1.,gm,.10)*np.clip(g.mean(1,keepdims=True)/np.maximum(g.mean(),1e-3),.6,1.5); Lt=li*lerp(1.,gm,.08)
            C[m]=sh*(.62+1.0*ao[m][:,None])+M*(.50*ao[m]+.55*kt[m])[:,None]*v+Lt*(.62*rt[m]+.62*kt[m])[:,None]*v
        m=I==SPLASH
        if m.any(): fr=1-np.abs((D[m]*N[m]).sum(-1)); C[m]=lerp(rgb(170,212,236),rgb(255,254,246),(ss(.20,.7,fr)*.8+.35*np.clip(N[m][:,2],0,1))[:,None])*1.35          # water in the air: pale shapes with white edges
        if 'R' in Z: s.veins(Z,I,C,d)
        m=I==PAD; gz=(1-np.clip(-(D*N).sum(-1),0,1))**2.5; C=np.where(m[...,None],lerp(C,mist*.80,(np.clip(.10+.62*gz,0,.6)*np.clip(SK,0,1))[...,None]),C)      # flat pads shine with the colour of the air
        C+=(LI/(1+LI*.6))[...,None]*np.array([1.,.30,.45],F)*.22*(I>0)[...,None]
        m=I==WATER
        if m.any():
            V=D[m]; n=N[m]; n=np.where((n[:,2]>.2)[:,None],n,np.array([0,0,1.],F)); n=nrm(n*[1,1,1.6]); R_=V-2*(V*n).sum(1,keepdims=True)*n; R_[:,2]=np.abs(R_[:,2]); cosv=np.clip(-(V*n).sum(1),0,1); Fr=(.16+.84*(1-cosv)**3.)[:,None]; sky=SK[m][:,None]; ref=Z['REF'][m].astype(F); lu=ref@np.array([.3,.5,.2],F); pk=ss(1.5,2.4,ref[:,0]/np.maximum(ref[:,1],1e-4))[:,None]; ref=lerp(lu[:,None]*np.array([.86,1.0,1.18],F),ref,pk); ref=ref*1.7+np.clip(sky,0,1)*lerp(s.mist(nrm(R_),hf),s.sky(nrm(R_),hf),.65)*1.0; deep=rgb(40,112,164)*(.9+.5*np.clip(sky,0,1)); C[m]=deep*(1-Fr)+ref*Fr
        return np.where((I==0)[...,None],s.sky(D,hf),lerp(mist,C,near)),mist
    def veins(s,Z,I,C,d):
        """ribs of the pads and grain of the bark, drawn in the models' own coordinates"""
        m=I==PAD
        if m.any():
            R=Z['R'][m].astype(F); r=np.hypot(R[:,0],R[:,1]); a=np.arctan2(R[:,1],R[:,0]); o=np.unique(Z['RN'][m],return_inverse=True)[1]; no=o.max()+1; big=np.zeros(no,F); np.maximum.at(big,o,r); cnt=np.maximum(np.bincount(o),1); sp=lambda X:np.sqrt(sum(np.maximum(np.bincount(o,X[:,k]**2)/cnt-(np.bincount(o,X[:,k])/cnt)**2,0) for k in(0,1)))
            big=np.maximum(big,1e-3); px=(sp(R)/np.maximum(sp(Z['P'][m].astype(np.float64)),1e-3))[o]*d[m]/s.f*1.2; sd=np.modf(np.abs(np.sin((o+1)*12.9898)*43758.5453))[0]; big=big[o]; u=r/big; n=11.; w=a*n/(2*np.pi)+sd+.10*np.sin(u*5+sd*20); q=w-np.floor(w)-.5; k=np.floor(w)%n; arc=2*np.pi/n*r; W=np.maximum(.016*big*(1.2-u),px*.6)      # big = size of the pad, u = way out from its middle, q = place between two ribs
            rib=ss(W*1.6,W*.5,np.abs(q)*arc)*ss(1.,.86,u); fork=ss(W*1.2,W*.4,np.abs(np.abs(q)-.27*ss(.45,1.,u))*arc)*ss(.45,.58,u)*ss(1.,.9,u)*.6; hold=np.clip(.022*big/np.maximum(px,1e-6)*1.4-.35,0,1); tone=1+.20*(np.modf(np.abs(np.sin(k*7.13+sd*40)*917.3))[0]-.5)*ss(.1,.4,u)-.16*np.exp(-(np.abs(q)*arc/(.055*big))**2)*hold+.16*(u-.6); C[m]=C[m]*(tone+(rib+fork)*.50*hold)[:,None]+((rib+fork)*hold)[:,None]*np.array([.060,.080,.050],F)
        m=(I==WOOD)
        if m.any(): R=Z['R'][m].astype(F); a=np.arctan2(R[:,1],R[:,0]); z=R[:,2]; g=lambda f,k:np.sin(a*f+np.sin(z*.021*k+f)*1.7+z*.004*k); v=ss(.35,.95,g(23,1.)*.6+g(41,1.7)*.4); l=ss(.45,.95,g(29,1.3)*.6+g(53,.8)*.4); C[m]*=(1-.34*v+.28*l)[:,None]
    def paint(s,Z):
        I,her,D,f,P,d,Q,band=s.load(Z); h,w=I.shape; near=np.where(d<9e4,np.where(I==WOOD,.10,.05)+(1-.10)*np.exp(-np.maximum(d-s.k.get('clear',320.),0)/s.k['fog']),0).astype(F)[...,None]; s.f=f; near=np.where((I==WATER)[...,None],np.clip(near*1.1+.10,0,1)*(d<9e4)[...,None],near); T,mist=s.light(Z,I,D,f,d,near); T=T**(1/2.2); O=T.reshape(-1,3).copy(); ok=~her.ravel(); q_=Q.reshape(-1,3)[ok]; b_=band.ravel()[ok]; X=O[ok]; c_=I.ravel()[ok]; nr=near.ravel()[ok]
        for q,(L,W,cov,mx) in enumerate(LAY):
            j,a,u,v=s.find(q,q_,b_); g=j>=0; n=int(j.max())+1
            if n<1: continue
            cnt=np.maximum(np.bincount(j[g],minlength=n),1); mean=np.stack([np.bincount(j[g],X[g,e],minlength=n)/cnt for e in range(3)],1).astype(F); r=np.modf(np.sin((np.arange(n)+q*77.7)*78.233)*43758.5453)[0].astype(F); mean*=(1+r*np.array([.045,.05,.045])[q])[:,None]; h2=np.modf(np.sin((np.arange(n)+q*31.3)*45.164)*24634.6345)[0].astype(F); mean*=1+(h2[:,None]*np.array([.085,-.012,-.085],F)+(np.abs(h2)>.72)[:,None]*np.array([.05,-.03,.06],F))*(1.,.9,.6)[q]; jj=np.maximum(j,0); hair=np.sin(v*9+r[jj]*40)*.5+np.sin(v*21+r[jj]*90)*.5; k=mx*np.clip(a,0,1)*g; k=np.where(np.isin(c_,[LEAF,GRASS,PETAL]),k*(.92,.72,.50)[q],k); k=np.where(c_==0,k*(.9,.55,.0)[q],k); k=np.where(c_==PAD,k*.75,k); X=lerp(X,mean[jj]*(1+np.where(c_==WOOD,.055,.030)*hair*(.3+.7*np.clip(nr,0,1)))[:,None],k[:,None])
        O[ok]=X; O=O.reshape(h,w,3)
        if her.any(): O=cv2.inpaint((np.clip(O,0,1)*255).astype(np.uint8),cv2.erode(her.astype(np.uint8),np.ones((3,3))),3,cv2.INPAINT_TELEA).astype(F)/255 if her.sum()<30000 else fill(O,her)
        return np.clip(O,0,None)**2.2,dict(I=I,her=her,d=d,near=near[...,0],mist=mist,f=f)
def fill(O,m):
    """quick soft background behind her, so that edges never show a hole"""
    k=(~m).astype(F); R=O*k[...,None]; out=O.copy(); left=m.copy()
    for s in(3,9,27,80,200): a=G(k,s); c=G(R,s)/np.maximum(a,1e-4)[...,None]; t=left&(a>.05); out[t]=c[t]; left&=~t
    return out
