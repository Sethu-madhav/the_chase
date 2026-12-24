"""Paints the big portrait over its light: airbrushed skin with soft dabs, painted eyes, hair pulled into strokes, sunlit swamp far out of focus, lens and grade.
python heropaint.py <light.npz> <swamp plate.npy> <out.png>"""
import sys,os,time,ctypes,numpy as np,cv2; from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import figure as G
from figure import ss,lerp,nrm,F,SKIN,BROW,LASH,EYE,HAIR,TOP,BAND,WRAP,SKIRT,LILY,SPEAR,TIP,LEATHER,BEAD
c8=lambda *c:np.array(c,F)/255; blur=lambda x,s:cv2.GaussianBlur(x,(0,0),s) if s>.05 else x; lum=lambda x:x@np.array([.30,.55,.15],F)
def mblur(x,m,s): w=blur(m.astype(F),s); return blur(x*(m[...,None] if x.ndim==3 else m),s)/np.maximum(w[...,None] if x.ndim==3 else w,1e-4)
def film(x): return np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0,1)
def disc(x,r):
    """lens blur: bright spots open into soft discs"""
    n=int(r)*2+3; y,q=np.mgrid[:n,:n]-n//2; k=np.clip(r+.5-np.hypot(q,y),0,1).astype(F); return cv2.filter2D(x,-1,k/k.sum(),borderType=cv2.BORDER_REFLECT)
def kuwahara(x,r,q=6.,aniso=None):
    """eight soft sectors, the calmest ones win: turns shading into painted patches"""
    L=lum(x); n=2*r+1; yy,xx=np.mgrid[-r:r+1,-r:r+1]; an=np.arctan2(yy,xx); ra=np.hypot(xx,yy); g=np.exp(-(ra/(.55*r))**2)*(ra<=r+.3); 
    def sec(i):
        d=(an-i*np.pi/4+np.pi)%(2*np.pi)-np.pi; k=(np.exp(-(d/.42)**2)*g+g*(ra<1.5)*.3).astype(F); k/=k.sum(); m=cv2.filter2D(x,-1,k); l=cv2.filter2D(L,-1,k); v=np.maximum(cv2.filter2D(L*L,-1,k)-l*l,0); w=1/(1+(900*v)**(q/2)); return m*w[...,None],w
    with TP(8) as p: S=list(p.map(sec,range(8)))
    return sum(a for a,_ in S)/np.maximum(sum(b for _,b in S),1e-6)[...,None]
def lic(X,D,m,n,step):
    """pulls the colour along the hair"""
    h,w=m.shape; gy,gx=np.mgrid[:h,:w].astype(F); mf=m.astype(F); src=np.dstack([X*mf[...,None],mf]); 
    def way(sg):
        x,y=gx.copy(),gy.copy(); px,py=D[...,0]*sg,D[...,1]*sg; acc=np.zeros_like(src)
        for i in range(n):
            x+=px*step; y+=py*step; q=cv2.remap(D,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); s=np.sign(q[...,0]*px+q[...,1]*py); s[s==0]=1; px,py=q[...,0]*s,q[...,1]*s; acc+=cv2.remap(src,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*(1-((i+1)/(n+1))**2)
        return acc
    with TP(2) as p: a,b=p.map(way,(1,-1))
    q=src+a+b; return q[...,:3]/np.maximum(q[...,3:],1e-3)
def dabbed(X,Z,cl,I,k,rng):
    """dabs planted on the model; each pulls the colour under it towards one value"""
    O=X.copy()
    for ii in np.unique(I[cl==k]):
        m=I==ii; 
        if m.sum()<60 or f'V{ii}' not in Z: continue
        V,Fc=Z[f'V{ii}'].astype(np.float64),Z[f'F{ii}']; P=Z['R'][m]; V_=V; lo,hi=P.min(0)-3,P.max(0)+3; ok=np.ones(len(Fc),bool) if Z.get('shot') else ((V[Fc]>lo)&(V[Fc]<hi)).all((1,2)) if not Z['clip'] else (V[Fc][:,:,1]>150).all(1)|(k!=SKIN); Fc=Fc[ok]; rng=np.random.default_rng(int(ii)) if Z['clip'] else rng        # in a clip the dabs keep their place
        if len(Fc)<4: continue
        for (L,W),r in zip(*LAY[k]):
            s=G.seed(V_,Fc,Z.get(f'T{ii}'),k,L,W,22,5.,rng); i,a,u,v=G.cover(P,s,.25); j=np.maximum(i,0); n=len(s[0]); c=O[m]; w=np.bincount(j,minlength=n)+1e-6; mean=np.stack([np.bincount(j,c[:,q],n)/w for q in range(3)],1); mean*=1+rng.normal(0,.020,(n,1))+rng.normal(0,.010,(n,3)); e=np.zeros((*m.shape,4),F); e[m]=np.c_[(mean[j]-c)*(a*(i>=0))[:,None]*r,np.ones(len(c))]; e=blur(e,.9*SC); O[m]+=(e[...,:3]/np.maximum(e[...,3:],1e-3))[m]
    return O
LAY={15:([(5.,1.9),(2.6,.9)],(.5,.4)),SKIRT:([(6.5,2.0),(3.2,.9)],(.5,.4)),WRAP:([(2.6,.8),(1.3,.4)],(.45,.35)),SPEAR:([(4.,.7),(2.,.35)],(.5,.4)),TIP:([(2.4,1.1),(1.2,.5)],(.55,.4)),SKIN:([(3.0,1.3),(1.5,.6)],(.52,.36)),TOP:([(4.5,1.8),(2.2,.8)],(.5,.4)),BAND:([(1.6,.7),(.8,.3)],(.5,.4)),LILY:([(2.4,.7),(1.2,.3)],(.5,.4)),LEATHER:([(2.,.8),(1.,.35)],(.5,.4)),BEAD:([(.6,.4)],(.5,))}
def clouds(h,w,sc,seed,ax=1.6):
    r=np.random.default_rng(seed); o=np.zeros((h,w),F); a=1.; t=0
    for k in range(6): n=max(3,int(3*2**k)); q=r.random((n+2,int(n*w/h/ax)+3)).astype(F); o+=a*cv2.resize(q,(w,h),interpolation=cv2.INTER_CUBIC); t+=a; a*=.52
    return (o/t-.5)*2*sc
def backdrop(pl,h,w,rng):
    """the painted swamp behind her, out of focus: sunlit trunks and moss on her side, bright haze where she looks"""
    p=np.clip(pl.astype(F)[:, ::-1],0,None); H,W=p.shape[:2]; cw=int(W*.80); ch=int(cw*h/w); x0,y0=int(W*.17),int(H*.03); p=p[y0:y0+ch,x0:x0+cw]; p=cv2.resize(p,(w,h),interpolation=cv2.INTER_CUBIC); p=np.clip(p,0,None); y,x=np.mgrid[:h,:w].astype(F); x/=w; y/=h
    l=lum(p); lo,hi=np.percentile(l,[1,98]); t=np.clip((l-lo)/(hi-lo),0,1.4); hue=p/np.maximum(l[...,None],1e-3); far=ss(.50,.18,x+.08*clouds(h,w,1.,5))[...,None]
    tone=lerp(c8(104,84,96)**2.2,c8(255,238,204)**2.2,(t**1.25)[...,None]); c=tone*lerp(np.ones(3,F),hue,1.05); warm=ss(.35,.95,t)[...,None]; c=c*lerp(c8(222,218,255),c8(255,244,214),warm)
    haze=lerp(c8(176,172,200)**2.2,c8(255,236,204)**2.2,np.clip(ss(.75,.0,y)*.8+.25*clouds(h,w,1.,11),0,1)[...,None]); c=lerp(c,haze,far*.66+.07); sun=np.exp(-((x-.06)/.34)**2-((y+.05)/.55)**2)[...,None]; c=c+sun*.85*c8(255,226,174)**2.2
    c=c*(1-.30*ss(.60,1.02,y))[...,None]
    n=5200; q=np.empty((n,6),F); q[:,0]=rng.uniform(0,w,n); q[:,1]=rng.uniform(0,h,n); g=blur(lum(c),6*SC); gx,gy=cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1); a=np.arctan2(blur(2*gx*gy,8*SC),blur(gx*gx-gy*gy,8*SC))/2+np.pi/2; iy,ix=np.clip(q[:,1].astype(int),0,h-1),np.clip(q[:,0].astype(int),0,w-1); q[:,2]=a[iy,ix]+rng.normal(0,.35,n); s=np.linspace(1,.35,n); q[:,3]=96*SC*s*rng.uniform(.5,1.3,n); q[:,4]=30*SC*s*rng.uniform(.5,1.3,n); q[:,5]=rng.uniform(0,900,n); b=blur(c,4*SC); col=b[iy,ix]*(1+rng.normal(0,.09,(n,1))+rng.normal(0,.04,(n,3))); c=np.ascontiguousarray(c,F).copy(); q,col=[np.ascontiguousarray(v,F) for v in(q,col)]; G.LIB.lay(h,w,G._p(c),n,G._p(q),G._p(col),ctypes.c_float(.5),ctypes.c_float(.62))
    return disc(np.minimum(c,2.2),8.5*SC)
SHIRT=15
PORTRAIT=26.15                                                # picture points per cm of the portrait: what all brush sizes were made for
def cloth(e,Ca,m,k):
    """painted cloth, leather, wood and stone: violet in the shade, ivory in the sun, a warm seam between"""
    al=mblur(Ca,m,1.*SC); g=al.mean(-1,keepdims=True); al=g+(al-g)*(.66 if k==SKIRT else .9); f=lum(e)/(lum(al)*.95+.04); q=np.clip(f,0,1.6)[...,None]; dk,md,li=al*np.array([.36,.27,.42],F),al*np.array([.80,.74,.88],F)+c8(4,4,10),al*np.array([1.14,1.06,.92],F)+c8(26,20,10); r=lerp(lerp(dk,md,ss(.18,.72,q)),li,ss(.70,1.12,q)); r=r*(1-.16*np.exp(-((q-.82)/.10)**2)*(1-c8(255,150,120))); return np.clip(lerp(r,e,.18),0,1)
def main(zp,pp,out,static=None,bgfile=None,shot=False):
    """shot = a film shot from heroshot.py: only her, brush sizes follow her size in the picture; gives back painting, cover, distance"""
    global SC; t0=time.time(); Z=dict(np.load(zp)); clip=static is not None or shot; Z.update(static or {}); Z.update({k:np.maximum(cv2.resize(Z[k],Z['I'].shape[::-1],interpolation=cv2.INTER_CUBIC),0) for k in('rgb','sky','A','O') if Z[k].shape[:2]!=Z['I'].shape}); Z['A']=np.minimum(Z['A'],1); X=Z['rgb'].astype(F); A=Z['A'].astype(F); I=Z['I'].astype(np.int32); h,w=A.shape; FH,FW=[int(q) for q in Z.get('full',(h,w))]; XO=int(Z.get('x0',0)); Z['clip'],Z['shot']=clip,shot; SC=FW/1920; 
    if shot: di=np.linalg.norm(Z['P'].astype(F)-Z['cam'][:3,3].astype(F),axis=-1); FW,FH=w,h; q=(I>0)&(I%100!=LILY); f0=float(np.median(di[q])) if q.any() else 300.; W_=1920*int(Z['k']); SC=max(float(Z['lens'])/36*W_/f0/PORTRAIT,.17*W_/1920)
    cl=I%100; R=Z['R'].astype(F); cam=Z['cam'].astype(F); hz=cl==HAIR; tz=cl==TOP; to=cv2.morphologyEx(tz.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(6*SC)|1,)*2)).astype(bool); tl=tz&~to&(blur(hz.astype(F),6*SC)>.35); tz&=~tl; yy_,xx_=np.mgrid[:h,:w]; strag=(not shot)&hz&~cv2.morphologyEx(hz.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(4*SC)|1,)*2)).astype(bool)&(blur(tz.astype(F),4*SC)>.12); ac_=blur(np.where(hz,R[...,0],0).astype(F),3*SC)/np.maximum(blur(hz.astype(F),3*SC),.05); dn=(46*SC*G.noise((ac_*1.5+xx_*.050/SC).astype(F),41)**1.5+7*SC*G.noise((xx_*.22/SC).astype(F),43)).astype(int); strag|=(not shot)&hz&(R[...,0]<400)&tz[np.minimum(yy_+dn,h-1),xx_]&(yy_>.86*h); strag|=tl; cl[strag]=TOP; rng=np.random.default_rng(3); say=lambda s:0 and print("HP",s,round(time.time()-t0,1),flush=True)
    ex=TP(1); BG=None if shot else ex.submit((lambda:np.load(bgfile)) if bgfile and os.path.exists(bgfile) else (lambda:backdrop(np.load(pp),FH,FW,np.random.default_rng(8)))); X=X*.80/np.maximum(A,.02)[...,None]*(A>.02)[...,None]; X[strag]=np.where((blur(tz.astype(F),4*SC)>.05)[...,None],mblur(X,tz,4*SC),mblur(X,tz,14*SC))[strag]; Y=film(X*1.02)**(1/2.2)     # the painting is done on what the eye sees
    SU=Z['suns'].astype(F) if shot else None; sd=-1. if shot and SU[0]@cam[:3,0]>0 else 1.; y_,x_=np.mgrid[:h,:w].astype(F); sk=(cl==SKIN); rx,ry,rz=R[...,0],R[...,1],R[...,2]; ax=np.abs(rx); mouth=sk&(ax<4.2)&(np.abs(ry-167.75)<3.2); face=sk*ss(4,9,rz)*ss(158,162,ry)
    # ---- skin: the shade and the sunlight are painted as two layers of brush planes
    M=np.clip(Z['M'].astype(F),0,1); lipm,lidm,neck=M[...,0]*sk,M[...,1]*sk,M[...,2]*sk; b=Y.copy(); fill=mblur(b,cl!=0,1.2*SC); b[cl==0]=fill[cl==0]; kb=kuwahara(b,int(7*SC)); kf=kuwahara(b,int(3*SC))
    C_=np.clip(Z['C'].astype(F),0,1); Ca=C_**(1/2.2); sky=np.clip(Z['sky'].astype(F)/np.maximum(A,.02)[...,None],0,None); sun=np.clip(X/.80-sky,0,None); say('patches'); smo=lambda q,m,s:mblur(q,m,s)
    keep=np.clip(blur(np.maximum(np.maximum(lipm,lidm),((cl==EYE)|(cl==LASH)|(cl==BROW)).astype(F)),3*SC)*1.3,0,1)[...,None]                            # fine drawing survives here
    shade=film(sky*1.25)**(1/2.2); shade[~sk]=mblur(shade,sk,2*SC)[~sk]; big=kuwahara(shade,int(9*SC)); mid=kuwahara(shade,int(3*SC)); sh=lerp(lerp(big,mid,.40),shade,keep*.8+.08); sh=dabbed(sh,Z,cl,I,SKIN,rng)
    ao=ss(.12,.80,smo(Z['O'].astype(F),sk,2*SC)); l=lum(sh)[...,None]; dk,md,lt=c8(52,24,30),c8(150,92,80),c8(222,164,140); ramp=np.where(l<.36,lerp(dk,md,ss(.06,.36,l)),lerp(md,lt,ss(.34,.66,l))); sh=lerp(sh,ramp,.45); g_=sh.mean(-1,keepdims=True); sh=g_+(sh-g_)*.90; sh=sh*(1-((1-ao)*.62)[...,None]*(1-c8(120,58,62))); sh=sh*(1-(neck*.78)[...,None]*(1-c8(108,60,74)))
    Nz=Z['N'].astype(F); up=np.clip(Nz[...,2]*.8+.2,0,1); front=np.clip(-(Nz@cam[:3,0])*sd,0,1); sh=sh+((up*.5+front*.5)*ss(.10,.40,l[...,0])*(1-neck)*.110)[...,None]*c8(186,184,240); back=np.clip(Nz@cam[:3,0]*sd*.9+.15,0,1); sh=sh*(1-(back*.42*(1-(cl==0)))[...,None]*(1-c8(128,84,104)))      # cool sky from the front and above, the side of the face falls away
    k=lum(sun)/(lum(C_)*.62+.05); k[~sk]=0; k=k*(1-np.clip(1.25*np.exp(-((ax-5.6)/3.2)**4-((ry-179.75)/1.55)**4)*ss(10,13,rz),0,1)); nb,lb_,sb_,_=cv2.connectedComponentsWithStats((k>.20).astype(np.uint8)); sp_=cv2.dilate(((sb_[:,4]<1500*SC*SC)[lb_]&(k>.20)).astype(np.uint8),np.ones((int(7*SC)|1,)*2,np.uint8)); k=lerp(k,np.minimum(k,mblur(k,sk&(sp_==0),7*SC)),np.clip(blur(sp_.astype(F),1.5*SC)*1.2,0,1)); 
    if shot:                                                   # small islands of shade inside the light, and of light inside the shade, only make a small face look dirty
        for inv_ in(0,1): q=(((k>.20) if inv_ else (k<=.20))&sk&(mouth==0)).astype(np.uint8); nb,lb_,sb_,_=cv2.connectedComponentsWithStats(q); sm_=((sb_[:,4]<5200*SC*SC)[lb_]&(q>0)); sp_=cv2.dilate(sm_.astype(np.uint8),np.ones((int(9*SC)|1,)*2,np.uint8))>0; k=lerp(k,mblur(k,sk&~sp_,12*SC),np.clip(blur(sp_.astype(F),3*SC)*1.2,0,1)*(sk&(blur((sk&~sp_).astype(F),12*SC)>.02)))
        k=smo(k,sk,3.*SC)
    k=smo(k,sk,1.0*SC); kk=kuwahara(np.repeat(k[...,None],3,2),int(5*SC))[...,0]; k=lerp(k,kk,.40)*(1-keep[...,0])+k*keep[...,0]; j=G.noise(rx*2.3+ry*1.1,3)*.5+G.noise(ry*3.1-rz*1.7,7)*.5; k=k*(1+.35*(j-.5)); lit=(.45*ss(.06,.42,k)+.55*ss(.25,2.0,k))[...,None]; hot=ss(.45,2.2,k)[...,None]
    g_=Ca.mean(-1,keepdims=True); li=np.clip((g_+(Ca-g_)*(.86 if shot else .72))*c8(255,240,214)*(1.24 if shot else 1.36)+(.04 if shot else .08),0,1); li=lerp(li,c8(255,236,210),hot*(.30 if shot else .62)); under=ss(-.15,-.65,Nz[...,2])*ss(169.8,170.8,ry)*ss(174.,173.,ry)*ss(4.0,2.6,ax)*ss(8,12,rz); sock=.6*np.exp(-((ax-2.5)/1.0)**2-((ry-178.6)/1.5)**2)*ss(14,17,rz); sh=sh*(1-np.clip(under*.55+sock*.50,0,.8)[...,None]*(1-c8(104,48,52))); chk=np.exp(-((ax-7.6)/2.6)**2-((ry-173.2)/2.0)**2)*ss(8,12,rz); sh=1-(1-sh)*(1-(chk*.13)[...,None]*c8(206,190,226)); edge=np.exp(-((k-.17)/.13)**2)*ss(.02,.10,k); S_=lerp(sh,li,lit); S_=S_*(1-(edge*(.13 if shot else .34))[...,None]*(1-c8(250,150,128)))+(edge*.03)[...,None]*c8(255,90,60)
    ls=lum(film(sky*1.12)**(1/2.2)); ex_=np.clip(ls-mblur(ls,sk,3*SC),0,1)*sk; ly=np.clip(lum(Y)-mblur(lum(Y),sk,3*SC),0,1)*lipm; ex_=np.maximum(ex_,ly*.7); S_=S_+(ss(.02,.10,ex_)*lipm*.26*(ss(3.4,2.4,ax) if shot else 1))[...,None]*c8(255,226,226)+(ss(.03,.12,ex_)*(1-lipm)*.18)[...,None]*c8(255,238,220); det=np.clip(Ca/np.maximum(mblur(Ca,sk,3.5*SC),.03),.35,1.15); S_=S_*lerp(np.ones(3,F),det,(.85*sk*(1-keep[...,0]))[...,None]); hole=cv2.distanceTransform((A>.5).astype(np.uint8),cv2.DIST_L2,5)/SC; lft=np.clip(-(Nz@cam[:3,0])*sd,0,1); rim=ss(6.0,1.5,hole)*ss(.55,.9,lft)*ss(.0,.35,Nz[...,2]+.25)*(1-neck)*face; S_=lerp(S_,c8(255,244,224),(rim*.80)[...,None]); O=Y.copy(); O[sk]=np.clip(S_,0,1)[sk]; say('skin')
    if shot: q=sk&(ry>184.5)&(ry<215)&(lum(Ca)<.42)&(ax<14); st_=.5+.5*np.sin(rx*5.2+1.3*np.sin(rz*.8)); O[q]=lerp(c8(44,25,29),c8(104,66,54),(st_*.55+.35*np.clip(lum(sh)*2.,0,1))[...,None])[q]                       # what shows in her parting is hair, not a hole
    # ---- hair: painted clumps. The light is worked out for the big soft shape of the head, every lock takes its own tone, gaps stay dark
    hm=cl==HAIR; T=Z['T'].astype(F); vw=nrm(Z['P'].astype(F)-cam[:3,3]); Tp=T-(T*vw).sum(-1,keepdims=True)*vw; dx,dy=Tp@cam[:3,0],-(Tp@cam[:3,1]); a2=np.arctan2(dy,dx)*2; m_=hm.astype(F)*np.hypot(dx,dy); c2,s2=blur(np.cos(a2)*m_,2.*SC),blur(np.sin(a2)*m_,2.*SC); an=np.arctan2(s2,c2)/2; D=np.dstack([np.cos(an),np.sin(an)]).astype(F)
    rt_,up_,bk=cam[:3,0],cam[:3,1],cam[:3,2]; Ns=nrm(mblur(Z['N'].astype(F),hm,13*SC)*.75+mblur(Z['N'].astype(F),hm,4*SC)*.45); Ts=T*np.sign((T@up_)[...,None]+1e-6); Ts=nrm(mblur(Ts,hm,1.5*SC)); lock=np.round(np.where(hm,rz,0)/3.7); braid=hm&(rx>400); f1=G.noise(lock*1.0,11); f2=G.noise(lock*1.0,23); across=np.where(braid,rx-500,rx)
    fib=.55*G.noise(across*6.+lock*7.3+.05*ry,3)+.45*G.noise(across*17.+lock*3.1+.12*ry,5); dl=lambda v:nrm(np.asarray(v,F)); v_=-vw
    def sheen(l,p,sh): h_=nrm(l+v_); t_=(Ts*h_).sum(-1)+sh; return np.clip(1-t_*t_,0,1)**(p/2)*np.clip((Ns@l)*.75+.25,0,1)
    sky_=dl(up_*.85-rt_*.25+bk*.45); sun_=dl(-rt_*.80-bk*.52+up_*.60); rim_=dl(rt_*.90-bk*.42+up_*.35); sun_,rim_=(dl(SU[0]),dl(SU[2])) if shot else (sun_,rim_); jit=(f1-.5)*.34+(fib-.5)*.30; occ=ss(.02,.30,mblur(lum(film(sky)**(1/2.2)),hm,5*SC))
    clump=ss(.40,.78,.6*G.noise(across*.9+lock*2.3+.03*ry,31)+.4*G.noise(across*2.6+lock*5.1+.02*ry,37)); tone=.125+.13*clump+.20*np.clip(Ns@sky_*.6+.4,0,1)*(.55+.9*f2)+.62*sheen(sky_,26,jit)*(.35+.9*f1)+.85*sheen(rim_,16,jit)*(.4+.8*f2)+1.0*sheen(sun_,14,jit)*(.5+.7*f1); tone=tone*(.74+.26*occ)*(.62+.76*fib)
    gap=np.zeros((h,w),F); s_=max(1,int(1.2*SC))
    for ax_ in(0,1): q=(np.abs(np.roll(lock,s_,ax_)-np.roll(lock,-s_,ax_))>.5)&hm; gap=np.maximum(gap,q)
    gap=blur(gap.astype(F),1.3*SC); nearc=cv2.distanceTransform((cl!=TOP).astype(np.uint8),cv2.DIST_L2,5)/SC; tone=tone*(1-.38*np.exp(-(nearc/7.)**1.3)*hm*(~braid)); tone=tone*(1-.55*np.clip(gap*1.3,0,1)*(~braid)); t3=np.repeat(tone[...,None],3,2).astype(F); t3[~hm]=0; big=lic(mblur(t3,hm,1.8*SC),D,hm,15,2.0*SC)[...,0]; fine=lic(t3,D,hm,7,1.1*SC)[...,0]; tn=lerp(big,fine,.55); tn=np.where(braid,lerp(tn,lum(Y)*.9,.55),tn); tn=np.where(tn>.42,.42+(tn-.42)*.40,tn)*.92 if shot else tn
    c_=[(0.,c8(20,11,17)),(.12,c8(44,25,30)),(.28,c8(86,50,46)),(.48,c8(142,90,70)),(.72,c8(206,152,112)),(1.,c8(252,226,186))]; H_=np.stack([np.interp(tn,[a for a,_ in c_],[v[k] for _,v in c_]) for k in range(3)],-1).astype(F); H_=H_+((Ns@up_).clip(0,1)*ss(.35,.05,tn)*.045)[...,None]*c8(150,140,230); O[hm]=np.clip(H_,0,1)[hm]; say('hair')
    # ---- cloth, band, lily, beads
    for k in(TOP,BAND,LILY,LEATHER,BEAD,WRAP,TIP,SPEAR,SKIRT,SHIRT):
        m=cl==k
        if m.any(): e=lerp(b,kf if k not in(TOP,SHIRT,SKIRT) else kb,.75); e=cloth(e,Ca,m,k) if k in(LEATHER,BEAD,WRAP,TIP,SPEAR,SKIRT,SHIRT) and shot else e; e=dabbed(e,Z,cl,I,k,rng) if k in LAY else e; O[m]=e[m]
    m=cl==TOP
    if m.any(): l=lum(kuwahara(np.where((cl==0)[...,None],b,mblur(Y,m,1.5*SC)),int(4*SC))); p0,p1,p2=np.percentile(l[m],[3,64,99.7] if shot else [3,55,99]); l=np.interp(l,[p0,p1,p2],[0.,.5,1.]).astype(F)[...,None]; wv=0 if not shot else (.55*(G.noise(rx*.55+.6*np.sin(ry*.16),51)-.5)+.45*(G.noise(rx*1.5+ry*.12,53)-.5)+.35*(G.noise(ry*.9+rx*.2,57)-.5))[...,None]; l=l if not shot else np.clip(l*.90+wv*.42,0,1); r_=np.where(l<.5,lerp(c8(50,9,22),c8(134,22,30),ss(-.05,.56,l)),lerp(c8(130,21,30),c8(212,80,62),ss(.44,1.12,l))); O[m]=lerp(O,r_,.92)[m]
    Al=blur(np.clip(Z['C'].astype(F),0,1)**(1/2.2),.9*SC)*(1+.22*(G.noise(rx*1.7+ry*.8,5)*G.noise(ry*2.1-rz*.6,9)-.25))[...,None]; l=lum(mblur(Y,cl==BAND,1.*SC))[...,None]; m=cl==BAND; O[m]=lerp(O,Al*(.30+1.05*ss(.05,.95,l))*lerp(c8(210,190,240),c8(255,240,214),ss(.3,.7,l)),.75)[m]; m=cl==LILY; l=lum(O)[...,None]; O[m]=np.clip(lerp(O,Al*(.60+.62*ss(.30,.80,l))+.05,.78),0,1)[m]; say('cloth')
    # ---- eyes: lid shade, soft round lights, wet rim
    em=cl==EYE; n_,lab,st,ce=cv2.connectedComponentsWithStats(em.astype(np.uint8)); O[em]=lerp(film(sky*1.55)**(1/2.2),kf,.25)[em]
    for k in range(1,n_):
        if st[k,4]<120*SC*SC: continue
        x0,y0,bw,bh=st[k,:4]; m=lab==k; ex_=np.where(rx[m].mean()>0,5.645,-5.645); er=np.hypot(rx-ex_,ry-177.54); iris=m&(er<1.4)&(rz>15); co=m.any(0); ys=np.where(co,m.argmax(0),h); yb=np.where(co,h-1-m[::-1].argmax(0),-1); ys=np.interp(x_[0],np.flatnonzero(co),cv2.GaussianBlur(ys[co].astype(F)[None],(0,0),3*SC)[0]); dtop=(y_-ys[None])/SC; u=(x_-x0)/max(bw,1)
        O=np.where(m[...,None],O*lerp(c8(74,52,74),c8(255,252,250),ss(-2.,15.,dtop+2*np.abs(u-.5)*-3)[...,None]),O); q=m*(1-iris)*(np.clip(np.abs(u-.5)*2,0,1)**3); O=O*(1-(q*.40)[...,None]*(1-c8(180,110,110)))
        if iris.sum()>20*SC*SC:
            cx,cy=x_[iris].mean(),y_[iris].mean(); ri=np.sqrt(((x_[iris]-cx)**2/.72+(y_[iris]-cy)**2).mean())*1.42; EB.append((float(cx),float(cy),float(ri))); q=np.hypot((x_-cx+.30*ri)/(.17*ri),(y_-cy+.42*ri)/(.25*ri)); O=lerp(O,c8(255,252,244),(ss(1.25,.75,q)*m)[...,None]); q=np.hypot((x_-cx-.36*ri)/(.36*ri),(y_-cy-.45*ri)/(.26*ri)); O=1-(1-O)*(1-(ss(1.3,.1,q)*iris*.34)[...,None]*c8(236,226,170))
        wet=ss(1.5,.4,np.abs((yb[None]-y_)/SC-1.2))*m*ss(.10,.4,u)*ss(1.,.8,u); O=lerp(O,c8(248,222,214),(wet*.50)[...,None])
    m=cl==BROW; O[m]=np.clip(lerp(film(sky*1.2)**(1/2.2),kf,.4)*.92+c8(34,17,12),0,1)[m]; m=cl==LASH; O[m]=(Y*.5)[m]; say('eyes')
    # single hairs that surface alone on the skin are painted out
    n_,lb,st,_=cv2.connectedComponentsWithStats(hm.astype(np.uint8)); q=(st[:,4]<(420 if shot else 170)*SC*SC)[lb]&hm&(blur(sk.astype(F),7*SC)>(.5 if shot else .62))
    if q.any(): q=cv2.dilate(q.astype(np.uint8),np.ones((int(3*SC)|1,)*2,np.uint8)); O=lerp(O,cv2.inpaint((np.clip(O,0,1)*255).astype(np.uint8),q,5*SC,cv2.INPAINT_TELEA).astype(F)/255,blur(q.astype(F),.6*SC)[...,None])
    thin=hm&~cv2.morphologyEx(hm.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(4*SC)|1,)*2)).astype(bool)&~braid; q=np.clip(blur(cv2.dilate(thin.astype(np.uint8),np.ones((3,3),np.uint8)).astype(F),1.*SC)*1.6,0,1)*(A>.5); fb=mblur(O,A>.5,1.05*SC); O=lerp(O,fb,(q*.85)[...,None])      # thin hairs melt into what lies behind
    # ---- put together
    if shot: return O,A,di,cl,f0
    B=BG.result()
    if bgfile and not os.path.exists(bgfile): np.save(bgfile+'.tmp.npy',B); os.replace(bgfile+'.tmp.npy',bgfile)
    if w!=FW: q=lambda a:cv2.copyMakeBorder(a,0,0,XO,FW-w-XO,cv2.BORDER_CONSTANT,value=0); O,A,cl=q(O),q(A),q(cl.astype(np.int16)); w=FW; y_,x_=np.mgrid[:h,:w].astype(F)
    B=film(B*1.0)**(1/2.2); say('background'); a=A[...,None]; fz=(blur(A,2.2*SC)*A)[...,None]; C=lerp(B,O,a); wrap=blur(B,26*SC); C=C+(wrap-C)*(a*(1-blur(A,9*SC)[...,None])*.42); C=1-(1-C)*(1-.10*np.clip(blur(np.clip(C-.62,0,1)*1.9,34*SC),0,1))
    y,x=y_/h,x_/w; mist=np.exp(-((x-.02)/.50)**2-((y+.1)/.8)**2)[...,None]; C=1-(1-C)*(1-mist*.13*c8(255,236,206)); C=lerp(C,c8(196,186,196),.035)
    q=lum(C)[...,None]; C=C+(ss(.55,.0,q)*.020)*c8(150,90,170); C=C*(1-.16*ss(-.1,.75,x)[...,None]*(((x-.5)/.72)**2+((y-.5)/.80)**2)[...,None]**1.3); C=np.clip(C,0,1)**1.07; C=C-.030*np.sin(2*np.pi*C); s=C.mean(-1,keepdims=True); C=s+(C-s)*1.07
    for k in range(0 if clip else 34):                                                                                                                      # light on dust and pollen
        px,py,r_,o_=rng.uniform(0,w),rng.uniform(0,h),SC*rng.choice([1.3,1.8,2.6,5.,9.],p=[.35,.3,.2,.1,.05]),rng.uniform(.25,.7); o_*=min(1,2.4*SC/r_); u0,u1,v0,v1=[int(max(0,q)) for q in(px-3*r_-2,px+3*r_+2,py-3*r_-2,py+3*r_+2)]; q=ss(1.25,.7,np.hypot(x_[v0:v1,u0:u1]-px,y_[v0:v1,u0:u1]-py)/r_)*o_; onher=cl[min(int(py),h-1),min(int(px),w-1)]!=0; C[v0:v1,u0:u1]=1-(1-C[v0:v1,u0:u1])*(1-q[...,None]*c8(255,240,205)*(.0 if onher else 1.))
    if w>1920: C=cv2.resize(C,(1920,round(h*1920/w)),interpolation=cv2.INTER_AREA)
    C=np.dstack([cv2.warpAffine(C[...,k],np.float32([[1+e,0,-e*960],[0,1+e,-e*402]]),(C.shape[1],C.shape[0]),borderMode=cv2.BORDER_REFLECT) for k,e in((0,.0005),(1,0),(2,-.0005))]); C=C+(C-blur(C,1.4))*.22
    if clip: np.save(out+'.tmp.npy',np.dstack([C[...,::-1],cv2.resize(A,(C.shape[1],C.shape[0]),interpolation=cv2.INTER_AREA)]).astype(np.float16)); os.replace(out+'.tmp.npy',out); cv2.imwrite(out[:-4]+'.jpg',(np.clip(C,0,1)*255+.5).astype(np.uint8)[...,::-1]); return
    g=blur(rng.normal(0,1,C.shape[:2]).astype(F),.7)[...,None]; C=C+g*.011; cv2.imwrite(out,(np.clip(C,0,1)*255+.5).astype(np.uint8)[...,::-1]); L=lum(np.clip(C,0,1)); print('mean',L.mean().round(3),'p2/50/98',np.percentile(L,[2,50,98]).round(2),'eyes',EB); say('saved')
EB=[]
def clip(folder,pp,poses):
    """paints the poses of a clip as they arrive from the renderer"""
    st=None; todo=[int(q) for q in poses.split(',')]
    for i in todo:
        f=f'{folder}/r{i:03d}.npz'; t1=time.time()
        while not os.path.exists(f):
            if time.time()-t1>300: sys.exit('no pose '+str(i))
            time.sleep(.3)
        if st is None:
            f0=f'{folder}/static.npz'
            while not os.path.exists(f0): time.sleep(.3)
            st=dict(np.load(f0))
        t1=time.time(); EB.clear(); main(f,pp,f'{folder}/c{i:03d}.npy',st,f'{folder}/bg.npy'); os.remove(f); print('PAINT',i,round(time.time()-t1,1),flush=True)
if __name__=='__main__': clip(*sys.argv[2:5]) if sys.argv[1]=='clip' else main(*sys.argv[1:4])
