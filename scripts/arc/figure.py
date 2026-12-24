"""Paints the girl from the passes: every surface is covered with brush dabs planted on her body, each dab gets one value of light, then light and shadow are cut into clear shapes with coloured edges.
from figure import paint;  rgb (linear light, no background), alpha, extras = paint('passes.npz')"""
import os,ctypes,subprocess,numpy as np,cv2
F=np.float32; H=os.path.dirname(os.path.abspath(__file__)); np.seterr(all='ignore')
def _lib():
    so,c=H+'/__pycache__/dabs.so',H+'/dabs.cpp'
    if not os.path.exists(so) or os.path.getmtime(so)<os.path.getmtime(c): os.makedirs(H+'/__pycache__',exist_ok=True); subprocess.check_call(['c++','-O3','-march=native','-std=c++17','-shared','-fPIC',c,'-o',so])
    return ctypes.CDLL(so)
LIB=_lib(); _p=lambda a:a.ctypes.data_as(ctypes.c_void_p)
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)).astype(F); lerp=lambda a,b,k:a*(1-k)+b*k; nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6); rgb=lambda r,g,b:(np.array([r,g,b],F)/255)**2.2
SKIN,BROW,LASH,EYE,HAIR,TOP,BAND,WRAP,SKIRT,LILY,SPEAR,TIP,LEATHER,BEAD=range(1,15)
#            dab length, width (rig cm) per layer; how much the dab replaces the smooth value; how ragged; wobble of direction (degrees)
SET={SKIN:([(4.2,2.0),(2.2,1.0),(1.1,.5)],(.62,.42,.24),.30,24),HAIR:([(9.,.85),(5.,.40)],(.55,.50),.8,5),TOP:([(5.5,2.5),(3.2,1.4),(1.6,.7)],(.50,.40,.28),.30,26),BAND:([(3.,1.2),(1.6,.5)],(.55,.4),.9,18),WRAP:([(4.5,1.4),(2.6,.6)],(.7,.6),1.,14),SKIRT:([(5.5,2.5),(3.2,1.4),(1.6,.7)],(.50,.40,.28),.30,26),LEATHER:([(3.5,1.3),(1.8,.55)],(.7,.55),1.,20),SPEAR:([(4.,.9),(2.,.4)],(.6,.5),1.,12),LILY:([(3.,1.),(1.6,.45)],(.6,.5),.7,12),TIP:([(4.,2.),(2.,.8)],(.7,.5),.9,40),BEAD:([(.8,.5),],(.6,),.8,20)}
def seed(V,Fc,T,cls,L,W,wob,cover,rng):
    """plants the dabs of one layer on a surface"""
    a,b,c=V[Fc[:,0]],V[Fc[:,1]],V[Fc[:,2]]; n=np.cross(b-a,c-a); A=np.linalg.norm(n,axis=1)/2; n=nrm(n); vn=np.zeros_like(V); [np.add.at(vn,Fc[:,k],n*A[:,None]) for k in range(3)]; vn=nrm(vn); N=int(np.clip(A.sum()*cover/(L*W),30,160000)); i=rng.choice(len(A),N,p=A/A.sum()); u,v=rng.random((2,N)); k=u+v>1; u[k],v[k]=1-u[k],1-v[k]; u,v=u[:,None],v[:,None]; C=a[i]*(1-u-v)+b[i]*u+c[i]*v; Nn=nrm(vn[Fc[i,0]]*(1-u-v)+vn[Fc[i,1]]*u+vn[Fc[i,2]]*v)
    if T is not None and cls in(HAIR,BROW): d=T[Fc[i,0]]
    else:
        up=np.array([0,1.,0])+0*C
        if cls==SKIN: k=ss(162,184,C[:,1])[:,None]*(C[:,1:2]>158); up=np.stack([np.sign(C[:,0])*-.55,np.ones(N),0*u[:,0]],1); arm=(np.abs(C[:,0])>24)[:,None]; up=np.where(arm,[1.,0,0],up)
        if cls in(WRAP,LEATHER): up=np.cross(Nn,[0,1.,0])
        if cls==BAND: up=np.cross(Nn,[0,1.,0])
        if cls==LILY: up=C*[1,1,.4]
        d=up
    d=nrm(d-(d*Nn).sum(1,keepdims=True)*Nn); b_=np.cross(Nn,d); an=np.radians(rng.normal(0,wob,N))[:,None]; d=d*np.cos(an)+b_*np.sin(an); lw=np.stack([L*rng.uniform(.65,1.25,N),W*rng.uniform(.65,1.25,N)],1); return [np.ascontiguousarray(q,F) for q in (C,Nn,nrm(d),lw,rng.random(N))]
def cover(P,s,rag):
    n=len(P); i=np.empty(n,np.int32); a,u,v=[np.empty(n,F) for _ in range(3)]; P=np.ascontiguousarray(P,F); LIB.dabs(n,_p(P),len(s[0]),_p(s[0]),_p(s[1]),_p(s[2]),_p(s[3]),_p(s[4]),ctypes.c_float(rag),_p(i),_p(a),_p(u),_p(v)); return i,a,u,v
def noise(x,s=0):
    i=np.floor(x); t=x-i; t=t*t*(3-2*t); h=lambda q:np.modf(np.abs(np.sin(q*12.9898+s*78.233)*43758.5453))[0]; return (h(i)*(1-t)+h(i+1)*t).astype(F)
class _Pass:
    """passes of a still (whole pictures) or of a film shot (only her pixels, plus a file with her resting surfaces)"""
    def __init__(s,path): s.z=[np.load(p) for p in ([path] if isinstance(path,str) else path)]; s.files=[k for z in s.z for k in z.files]; s.small='m' in s.files
    def __getitem__(s,k): return next(z for z in s.z if k in z.files)[k]
    def m(s,ids): return s['m'] if s.small else np.isin(s['I'],ids)
    def at(s,k,m): return s[k] if s.small else s[k][m]
def paint(path,seedn=3,look={}):
    Z=_Pass(path); ids=np.array([int(q.split(':')[0]) for q in Z['names']]); m=Z.m(ids); yx=np.nonzero(m); I=Z.at('I',m); cl=I%100; P,N,R=[Z.at(k,m).astype(F) for k in 'PNR']; N=nrm(N); C=np.clip(Z.at('C',m).astype(F),0,1); L=np.stack([Z.at('L_'+g,m).astype(F) for g in('key','rim','bounce','lily','sky')],1); cam=Z['cam'][:3,3].astype(F); Vw=nrm(cam-P); rng=np.random.default_rng(seedn); n=len(I); print('pixels',n)
    PJ=(np.modf(np.sin((Z.at('L',m)*131+I)*12.9898)*43758.5453)[0].astype(F) if 'L' in Z.files else np.zeros(n,F)); X=np.concatenate([N,L,C,PJ[:,None]],1); jit=np.ones(n,F); hue=np.zeros(n,F); ridge=np.zeros(n,F); top=np.zeros(n,F)
    for i in np.unique(I):
        k=np.nonzero(I==i)[0]; c=int(i%100)
        if c not in SET or len(k)<20: continue
        lay,mix,rag,wob=SET[c]; T=Z['T'+str(i)] if 'T'+str(i) in Z.files else None; V,Fc=Z['V'+str(i)].astype(float),Z['F'+str(i)]; x=X[k]; pr=R[k]
        for q,((l,w),mx) in enumerate(zip(lay,mix)):
            s=seed(V,Fc,T,c,l,w,wob,(5.,3.2,2.2)[q],rng); j,a,u,v=cover(pr,s,rag); g=j>=0
            if not g.any(): continue
            cnt=np.bincount(j[g],minlength=len(s[0])); mean=np.stack([np.bincount(j[g],x[g,e],minlength=len(s[0]))/np.maximum(cnt,1) for e in range(x.shape[1])],1).astype(F); r1,r2=rng.normal(0,1,(2,len(s[0]))).astype(F)
            keep=1. if q==0 else ((np.modf(s[4]*7.77)[0]<(.72 if q==1 else .55))[np.maximum(j,0)])                      # the finer layers leave gaps
            w_=(mx*a*g*keep)[:,None].astype(F)
            if c==SKIN: fm=facemask(pr); w_=w_*(1-.55*fm[:,None]*(1 if q==0 else .6))
            x=lerp(x,mean[np.maximum(j,0)],w_); st=(noise(v*4.5+s[4][np.maximum(j,0)]*91,1)-.5)*.5+(noise(v*11+s[4][np.maximum(j,0)]*37,2)-.5)*.5
            ww=w_[:,0]/mx; amp={SKIN:.030,HAIR:.05,TOP:.075,SKIRT:.08}.get(c,.07); jit[k]*=1+ww*amp*(r1[np.maximum(j,0)]*.9+st*1.6); hue[k]+=ww*r2[np.maximum(j,0)]*(.35 if q else .6); ridge[k]=ridge[k]*(1-ww)+ww*(ss(.55,.92,v)-ss(.55,.92,-v)*.8)*(1-np.abs(u)**4)
        X[k]=x
    return finish(Z,X,I,cl,P,N,R,Vw,m,yx,jit,hue,ridge,L,{**LIGHT,**look.get('light',{})})
FS=.94; EYEY=177.54; EX=5.645
def facemask(R): x,y,z=R.T; return ss(6,11,z)*ss(160,163,y)*ss(193,189,y)
def features(C,R,cl,N,Vw):
    """what a painter would draw on the face by hand: warm sockets, blush, a firm mouth, graphic brows; all in the coordinates of her resting face"""
    k=np.nonzero(cl==SKIN)[0]; x,y,z=R[k].T; a=np.abs(x); c=C[k].copy(); fm=ss(5,10,z)*ss(158,161,y); G=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y-cy)/ry)**2)*fm
    def mul(m,col,w): c[:]=c*(1-(m*w)[:,None]*(1-np.array(col,F)))
    def put(m,col,w=1.): c[:]=lerp(c,np.array(col,F),np.clip(m*w,0,1)[:,None])
    sat=c.mean(1,keepdims=True); c[:]=np.clip(sat+(c-sat)*1.12,0,1)
    mul(G(5.2,179.9,4.0,1.5),(.50,.27,.20),.80); mul(G(3.0,178.6,1.3,2.0),(.45,.22,.17),.75); mul(G(5.8,174.9,3.4,1.0),(.60,.34,.28),.62); mul(G(8.6,178.6,1.6,1.7),(.6,.36,.28),.45)          # sockets, inner corner, under the eye
    put(G(7.2,172.4,2.9,2.0),rgb(206,92,62),.34); put(G(0,173.0,1.9,1.4),rgb(204,88,62),.32); put(G(0,162.6,2.4,1.2),rgb(196,104,76),.18)                                            # blush on cheeks, nose, chin
    mul(G(2.35,171.6,.55,.9),(.42,.22,.18),.75); mul(np.exp(-((a-.95)/.55)**2-((y-171.35)/.35)**2)*fm,(.22,.10,.09),.95); mul(G(0,170.9,1.7,.35),(.6,.36,.3),.45)                                      # wings of the nose, nostrils
    put(G(1.15,176.,.55,3.),rgb(236,176,132),.16); mul(np.exp(-((a-1.75)/.45)**2-((y-176.6)/3.)**2)*fm,(.70,.48,.40),.40)                                                              # bridge: light top, darker side
    # mouth
    my=167.75-.10*np.cos(a*1.2)-.018*a*a; mw=3.55; t=np.clip(1-(a/mw)**2,0,1); up=1.02*t**.62*(1-.22*np.exp(-(a/.45)**2)); lo=1.30*t**.72; d=y-my; ed=.10
    ku=ss(ed,-ed,d-up)*(d>-.05)*(t>0)*fm; kl=ss(ed,-ed,-d-lo)*(d<=.05)*(t>0)*fm; put(ku,rgb(120,46,42),.80); put(kl,rgb(178,78,68),.74); put(kl*np.exp(-((a-.75)/.75)**2-((d+.50*lo)/.20)**2),rgb(240,150,130),.75); mul(np.exp(-((d-.02)/.11)**2)*ss(mw*1.10,mw*.9,a)*fm,(.16,.06,.06),1.); mul(np.exp(-((a-mw)/.38)**2-((y-my)/.34)**2)*fm,(.35,.18,.15),.8); mul(np.exp(-((d+lo+.55)/.42)**2)*np.exp(-(a/2.0)**2)*fm,(.55,.33,.28),.60)
    # brows: two clean wedges
    q=(a-1.85)/7.5; cy=179.72+.85*np.sin(np.clip(q/.70,0,1)*np.pi/2)**1.1-1.05*np.clip((q-.66)/.34,0,1)**1.5; th=.60*(1-ss(.38,1.02,q)*.92); rough=.16*(noise(a*3.1+y*1.3,5)-.5)+.10*(noise(a*9,6)-.5); kb=ss(.13,-.06,np.abs(y-cy)-th-rough)*ss(-.03,.02,q+.02*(y-cy))*ss(1.03,.98,q)*fm; put(kb,rgb(40,22,18),.97)
    # upper lid: dark line that grows outwards, and the crease
    r=np.hypot((a-EX)/3.55,(y-EYEY)/2.35); an=np.arctan2((y-EYEY)/2.35,(a-EX)/3.55); mul(np.exp(-((r-1.30)/.075)**2)*ss(-.1,.5,np.sin(an))*fm,(.35,.17,.14),.75)
    # freckles and two old scars
    g=np.random.default_rng(11)
    for _ in range(70):
        s=g.choice([-1,1]); px,py=s*abs(g.normal(3.6,2.4)),g.normal(173.6,1.25); rr=g.uniform(.07,.17); dd=np.hypot(x-px,(y-py)*1.1); put(ss(rr*1.3,rr*.6,dd)*fm,rgb(112,54,34),g.uniform(.25,.6))
    for (x0,y0),(x1,y1),wd in (((6.0,174.6),(8.9,171.2),.17),((7.6,174.4),(9.2,172.4),.12)):
        ab=np.array([x1-x0,y1-y0]); tt=np.clip(((x-x0)*ab[0]+(y-y0)*ab[1])/(ab@ab),0,1); dd=np.hypot(x-x0-tt*ab[0],y-y0-tt*ab[1]); ww=wd*(.35+np.sin(tt*np.pi)); put(ss(ww*1.4,ww*.7,dd)*fm,rgb(232,166,136),.75); mul(np.exp(-((dd-ww*1.5)/(ww*.7))**2)*fm,(.6,.4,.35),.4)
    C[k]=c
    # the old thin brow hairs vanish into the wedges
    C[cl==BROW]=rgb(40,22,18)
    # eyes
    k=np.nonzero(cl==EYE)[0]; x,y,z=R[k].T; a=np.abs(x); qx,qy=(a-EX)*1.,y-EYEY; r=np.hypot(qx,qy); IR=1.62; q=r/IR; an=np.arctan2(qy,qx); spoke=.5+.5*np.sin(an*17+2*np.sin(an*5)); ir=lerp(rgb(66,30,14),rgb(196,112,38),(ss(.35,.9,q)*(.35+.65*ss(.35,-.9,np.sin(an)))*(.7+.3*spoke))[:,None]); ir=lerp(ir,rgb(24,10,8),ss(.80,1.0,q)[:,None]); ir=lerp(ir,rgb(7,4,5),ss(.47,.41,q)[:,None]); wh=lerp(rgb(216,206,192),rgb(196,96,80),(ss(1.6,3.4,r)*.75)[:,None]); wh=lerp(wh,rgb(196,70,66),(ss(1.6,3.0,-qx)*.8)[:,None]); C[k]=lerp(ir,wh,ss(.97,1.05,q)[:,None]); C[cl==LASH]=rgb(18,9,9)
    # richer cloth and leather
    k=cl==TOP; g_=C[k].mean(1,keepdims=True); C[k]=np.clip((g_+(C[k]-g_)*.92)*[.66,.52,.56],0,1)
    k=cl==HAIR; C[k]=lerp(C[k],rgb(58,36,30),.35)
    return C
LIGHT=dict(key=(np.array([1.,.89,.75],F),1.42),rim=(np.array([.70,1.,.88],F),3.6),bounce=(np.array([.20,.56,.62],F),1.05),lily=(np.array([1.,.26,.52],F),.26),up=np.array([.20,.42,.48],F)*.42,down=np.array([.16,.17,.25],F)*.26)
SUN=dict(key=(np.array([1.,.925,.80],F),1.75),rim=(np.array([1.,.94,.80],F),4.2),bounce=(np.array([.44,.50,.92],F),1.25),lily=(np.array([1.,.34,.56],F),.30),up=np.array([.44,.50,.80],F)*.62,down=np.array([.52,.26,.40],F)*.42,sky=2.2,cool=1.)      # the light of the film: ivory sun, lavender air, plum shadows
def cooler(C,cl):
    """the same costume in cleaner colours: leather and cloth lose the yellow, skin the orange"""
    C=C.copy()
    for ids,tint,k in(((SKIRT,),(.56,.47,.42),.90),((WRAP,),(.46,.37,.36),.80),((SPEAR,),(.34,.20,.16),.80),((LEATHER,),(.34,.17,.19),.80),((HAIR,BROW),(.105,.062,.078),.75),((BAND,),(.44,.17,.17),.35)):
        m=np.isin(cl,ids)
        if m.any(): l=C[m].mean(1,keepdims=True); t=np.array(tint,F); C[m]=lerp(C[m],lerp(l/max(float(l.mean()),1e-3),1.,.90 if SKIRT in ids else .72)*t,k)
    m=cl==SKIN; q=np.clip(C[m]*np.array([1.04,.95,1.30],F),0,1); C[m]=lerp(q,q.mean(1,keepdims=True)*np.array([1.12,.96,.92],F),.30); m=cl==TOP; g=C[m].mean(1,keepdims=True); C[m]=lerp(C[m]*np.array([1.5,.80,1.0],F),lerp(g/max(float(g.mean()) if m.any() else 1.,1e-3),1.,.4)*np.array([.56,.045,.075],F),.6); return C
def finish(Z,X,I,cl,P,N0,R,Vw,m,yx,jit,hue,ridge,L0,LIGHT=LIGHT):
    SU=np.asarray(Z['suns']); n=len(I); N=nrm(X[:,:3]); K,RI,B,LI,SK=X[:,3:8].T; SK=np.minimum(SK*LIGHT.get('sky',1.),1.); pj=X[:,11]; C=features(np.clip(X[:,8:11],0,1),R,cl,N,Vw); C=cooler(C,cl) if LIGHT.get('cool') else C; skin=np.isin(cl,[SKIN]); hair=cl==HAIR; cloth=np.isin(cl,[TOP,SKIRT,WRAP,LEATHER,BAND])
    ub=1-ss(183.75,184.05,R[:,1]+.25*noise(R[:,0]*1.7,4))*skin*(R[:,2]>8); K,RI,B,LI,SK=K*ub+(1-ub)*.13,RI*ub,B*ub,LI*ub,np.maximum(SK*ub,(1-ub)*.72)      # one clean shadow under the headband
    j=lambda x:x*(1+.10*(jit-1)/.05*.5)
    two=lambda x,a,b,c,d,h:ss(a,b,x)*h+ss(c,d,x)*(1-h)
    kv=K*1.05; key=two(j(kv),.07,.20,.44,.62,.52); soft=np.where(skin,.45,np.where(np.isin(cl,[SKIRT,TOP]),.80,0.))*bool(LIGHT.get('cool')); key=lerp(key,ss(.04,.80,kv),soft); fre=(1-np.clip((N0*Vw).sum(1),0,1)); rim=two(RI,.02,.10,.22,.40,.45)*ss(.38,.72,fre); bo=two(B,.22,.36,.62,.74,.42)*(1-key*.85); li=LI/(1+LI*.55); li=two(li,.03,.28,.42,.85,.5)
    face=lambda d:np.clip((N*nrm(np.array(d,F))).sum(1),0,1); key=key*(.30+1.02*face(SU[0])**1.5); bo=bo*(.28+1.10*face(SU[2])**1.2); rim=rim*np.where(hair,.04+.36*ss(.60,.98,fre),np.where(np.isin(cl,[TOP,SKIRT]),.42,1.))
    ao=np.clip(SK,0,1); ao=ao**1.7; h=(N[:,2]*.5+.5)[:,None]; amb=lerp(LIGHT['down'],LIGHT['up'],h**1.2)*ao[:,None]*(.80+.42*np.clip(N[:,:1]*.8+.35,0,1))
    c=np.where(skin[:,None],C*np.array([.90,.88,.92],F),C); lit=np.clip(key+rim*.8+li*.6,0,1)[:,None]; g=c.mean(1,keepdims=True); sh=np.clip(g+(c-g)*np.where(skin,.62,1.05)[:,None],0,1)*(np.where(skin[:,None],[1.04,.84,1.06],[.90,.92,1.12]) if LIGHT.get('cool') else [.80,.98,1.12]); c=lerp(sh,c,lit)                                     # shadows keep more colour
    term=(np.exp(-((kv-.15)/.085)**2)*ss(.3,.7,ao)).astype(F); c=np.where(skin[:,None],c*(1+term[:,None]*(np.array([.22,-.08,-.04],F) if LIGHT.get('cool') else np.array([.42,-.06,-.22],F))),c*(1+term[:,None]*np.array([.12,-.02,-.08],F)))
    E=amb+LIGHT['key'][0]*LIGHT['key'][1]*key[:,None]+LIGHT['bounce'][0]*LIGHT['bounce'][1]*bo[:,None]*(.35+.65*ao[:,None])+np.where(skin[:,None],LIGHT.get('lily_skin',LIGHT['lily'][0]),LIGHT['lily'][0])*LIGHT['lily'][1]*li[:,None]
    o=c*E*jit[:,None]; o*=1+hue[:,None]*np.array([.035,0,-.035],F); o*=(1+pj*np.where(hair,.07,np.where((cl==SKIRT)&bool(LIGHT.get('cool')),.025,.095)))[:,None]*(1+pj[:,None]*np.array([-.03,.0,.05],F))
    # edge light: the mist behind her
    o+=(LIGHT['rim'][0]*LIGHT['rim'][1])*(rim*(.25+.75*ss(.25,.75,fre)))[:,None]*lerp(c,np.full(3,.35,F),.35)
    o*=(1+ridge*np.where(skin,.018,.055))[:,None]
    # soft shine: hair streaks, skin on nose, lip and cheek, leather
    H_=nrm(nrm(SU[0].astype(F))[None]+Vw); nh=np.clip((N*H_).sum(1),0,1); T=Z.at('T',m).astype(F); th=(nrm(T+1e-5)*H_).sum(1); hs=np.sqrt(np.clip(1-th*th,0,1))**38; o+=(hair*key*hs)[:,None]*np.array([1.,.80,.60],F)*.34; o+=(hair*(ss(.62,.86,noise(R[:,0]*2.1+R[:,2]*1.3,8))*ss(.25,.7,np.sqrt(np.clip(1-th*th,0,1))**14)*ss(.25,.8,ao)))[:,None]*np.array([.20,.40,.42],F)*.16; o+=(skin*key*ss(.93,.985,nh))[:,None]*np.array([1.,.86,.66],F)*.20; o+=(np.isin(cl,[LEATHER,WRAP,BEAD,TIP])*key*ss(.86,.97,nh))[:,None]*np.array([1.,.84,.62],F)*.16
    # eyes: lid shadow, one hard window of light, a soft glow in the lower iris
    k=np.nonzero(cl==EYE)[0]; 
    if len(k): x,y,z=R[k].T; a=np.abs(x); q=np.hypot(a-EX,y-EYEY)/1.62; lid=ss(1.75,.45,y-EYEY)[:,None]; e=C[k]*(np.array([.50,.52,.50],F)*.55+LIGHT['key'][0]*1.35*(.35+.65*ss(.0,.2,K[k]))[:,None]*.55)*(.30+.70*lid); wx,wy=(x-np.where(x>0,EX,-EX)+.86)/.27,(y-EYEY-.74)/.36; sk_=wx+wy*.18; e=lerp(e,np.array([1.9,1.8,1.6],F),(ss(1.12,.92,np.abs(sk_))*ss(1.12,.92,np.abs(wy)))[:,None]); wx=(x-np.where(x>0,EX,-EX)-.60)/.26; wy=(y-EYEY+.72)/.18; e+=np.array([1.,.35,.6],F)*.30*(ss(1.3,.5,np.hypot(wx,wy)))[:,None]; o[k]=e
    k=cl==LASH; o[k]=rgb(16,8,9)
    # the flower is its own lamp
    k=np.nonzero(cl==LILY)[0]
    if len(k): r_=np.linalg.norm(R[k][:,:2],axis=1); hot=ss(6.5,1.0,r_)*(R[k][:,2]>-3); g=C[k]; green=(g[:,1]>g[:,0]*.95)|(R[k][:,2]<-3.2); col=lerp(np.array([.92,.12,.25],F)[None],np.array([1.75,1.0,.80],F)[None],(hot**1.5)[:,None]); fac=(.55+.75*ss(.2,.9,np.abs((N[k]*Vw[k]).sum(1)))); o[k]=np.where(green[:,None],o[k]*1.2+g*np.array([.10,.34,.24],F) if LIGHT.get('cool') else o[k]*1.2+g*np.array([.5,.25,.25],F),col*(fac*jit[k]*(1+.10*ridge[k]))[:,None])
    h,w=m.shape; A=m.astype(F); O=np.zeros((h,w,3),F); O[m]=np.maximum(o,0); cls=np.zeros((h,w),np.uint8); cls[m]=cl; ex=dict(cls=cls,rim=np.zeros((h,w),F),P=Z['P'] if not Z.small else None,cam=Z['cam'],lens=float(Z['lens']),lily=Z['lily']); ex['rim'][m]=rim; return O,A,ex
