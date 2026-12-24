# top, shorts, wrap skirt, belts, pouches, wraps, sandals (run inside girl_b_build.py)
cloth=mat('Girl_Cloth',.92,.10,[((5,5,5),.35,4),((26,3.5,26),.22,1)],sheen=.15); skirtm=mat('Girl_SkirtCloth',.95,.08,[((3.5,2.2,3.5),.45,5),((22,3,22),.25,1)]); leather=mat('Girl_Leather',.55,.32,[((2.6,2.6,2.6),.30,5),((13,13,13),.18,2)]); wrapm=mat('Girl_Wraps',.95,.08,[((4,4,4),.35,4),((24,24,24),.25,1)])
skW=lambda v:near(v,sv[::2],sw[::2],5)
def cloth_edge(m,n=.0):                                             # give single sheets a visible edge
    for o in m: q=o.modifiers.new('Thick','SOLIDIFY'); q.thickness=.42; q.offset=-1.; q.use_rim=True; q.use_quality_normals=False
# ---------- top: her own torso shape, a little loose, torn at shoulders, neck and hem ----------
tg=G0=='helper-tights'; fc2=V0[F0].mean(1); a2=np.abs(fc2[:,0]); k=tg&(fc2[:,1]>108)&(a2<33)&(fc2[:,1]<172); v,f,w,_=take(V0,F0,W0,k); av=rings(v,f); bd=np.unique(border(f)); fix=np.zeros(len(v),bool); fix[bd]=1
for _ in range(9): q=av(v); v=np.where(fix[:,None],v,.5*v+.5*q)
tv,tf,tw,_=subdiv(v,f,w,3); tn=normals(tv,tf); tf=tf if (tn*(tv-[0,135,3]))[np.abs(tv[:,1]-130)<8].sum()>0 else tf[:,::-1]; tn=normals(tv,tf); X,Y,Z=tv.T; aX=np.abs(X); PH=np.arctan2(X,Z-3)
fold=.55*noise3(tv*[1,.42,1],.34,21)+.45*np.sin(Y*.62+1.9*np.sin(PH*2.3)+.6*np.abs(X)*.12)*ss(134,120,Y)+.5*np.sin((aX*.9-Y*.55)*.62+noise3(tv,.2,5))*ss(128,140,Y)*ss(6,14,aX)
off=1.0+.62*fold+.9*ss(130,116,Y)+.5*ss(19,25,aX); tv=tv+tn*off[:,None]; av=rings(tv,tf)
for _ in range(3): tv=.5*tv+.5*av(tv)
tw=.0+tw
for _ in range(10): tw=.5*tw+.5*av(tw)
X,Y,Z=tv.T; aX=np.abs(X); PH=np.arctan2(X,Z-3); rag=lambda p,s,a,b:a*noise3(np.c_[np.cos(p)*3,np.sin(p)*3,0*p],1.3,s)+b*np.abs(((p*b*7+1.7*np.sin(p*3))%1)-.5)
hem_=115.4+rag(PH,31,1.3,2.2); sa=np.arctan2(Y-148.6,Z-1.9); shoulder=16.9+4.6*np.clip(np.sin(sa),0,1)**1.6+1.0*noise3(np.c_[np.cos(sa)*4,np.sin(sa)*4,np.sign(X)*3],1.5,33)+1.7*np.abs(((sa*3.2+.4*np.sin(sa*5))%2)-1)+.7*np.abs(((sa*9.1+.6*np.sin(sa*4))%2)-1)-.6; nkr=np.hypot(X/9.4,(Z-1.6)/9.2); vee=aX-np.maximum(Y-144.6,0)*.36; cut=(Y<hem_)|(aX>shoulder)|((nkr<1)&(Y>149))|((vee<0)&(Z>4)&(Y>144.6))
kf=~cut[tf].any(1); lk=np.zeros(len(tv)); lk[np.unique(border(tf[kf]))]=1; dist=lk.copy()                                          # frayed, darker rim
for _ in range(7): dist=np.maximum(dist,av(dist)*.93)
RD,RL=rgb(122,46,40),rgb(194,92,78); q=np.clip(.52+.42*fold+.20*noise3(tv,.8,22),0,1)[:,None]; C=mix(RD,RL,q); C=blend(C,rgb(84,34,30),.55*ss(.35,1.,dist)); C=blend(C,rgb(214,120,100),.18*ss(.5,1.1,noise3(tv,1.5,41))); C=blend(C,rgb(92,60,42),.35*ss(.45,1.1,noise3(tv,.35,42))*ss(134,116,Y)); be=border(tf[kf]); bi=np.unique(be)
for _ in range(2): sm=np.zeros((len(tv),3)); np.add.at(sm,be[:,0],tv[be[:,1]]); np.add.at(sm,be[:,1],tv[be[:,0]]); cn_=np.bincount(be.ravel(),minlength=len(tv)).clip(1); tv[bi]=.45*tv[bi]+.55*(sm/cn_[:,None])[bi]
u=np.unique(tf[kf]); mp=-np.ones(len(tv),int); mp[u]=np.arange(len(u)); top=obj('Girl_Top',tv[u],mp[tf[kf]],C[u],tw[u],cloth); cloth_edge([top]); TB=bvh(tv,tf); tW=lambda v:near(v,tv[::5],tw[::5],5)
def on_top(o,d,far=60): q=TB.ray_cast(Vector(o)+Vector(d)*far,-Vector(d),far*2); return np.array(q[0]) if q[0] else None
def ribbon(P,O,w,th,closed=False,n=9,rnd=4):
    """flat strap along P; O points away from her"""
    P=np.asarray(P,float); T=nrm(np.roll(P,-1,0)-np.roll(P,1,0)) if closed else nrm(np.gradient(P,axis=0)); O=nrm(O-T*(O*T).sum(1,keepdims=True)); B=np.cross(T,O); w=np.broadcast_to(w,(len(P),)); th=np.broadcast_to(th,(len(P),)); s=np.linspace(-1,1,n); up=np.stack([P+B*(w*.5*q)[:,None]+O*(th*(.35+.65*(1-abs(q)**rnd)))[:,None] for q in s],1); lo=np.stack([P+B*(w*.5*q)[:,None]-O*.15 for q in s[::-1]],1); V=np.concatenate([up,lo],1); m=V.shape[1]; F=grid(len(P)+closed,m,True)%(len(P)*m); V=V.reshape(-1,3); return V,outward(V,F,P.mean(0)) if closed else (lambda n_:F if (n_.reshape(len(P),m,3)[:,n//2]*O).sum()>0 else F[:,::-1])(normals(V,F))
LE=lambda v,c,s:np.asarray(c)*(1+.16*noise3(v,.55,s)+.10*noise3(v,1.9,s+1))[:,None]
# lacing at the neck: a cord zig-zag and a small bone toggle
bag=Bag(); pts=[]
for yy,sx in ((146.4,-1),(148.0,1),(149.4,-1),(151.0,1),(152.6,-1)): p=on_top((sx*((yy-144.6)*.36+1.0),yy,0),(0,0,1)); pts.append(p+[0,0,.45])
for a,b in zip(pts[:-1],pts[1:]): t=np.linspace(0,1,14)[:,None]; v,f=tube(a*(1-t)+b*t+np.sin(t*math.pi)*[0,0,.5],.26,7); bag.add(v,f,rgb(170,132,88),tW(v))
p=on_top((0,143.4,0),(0,0,1))+[0,0,.9]; t=np.linspace(-1,1,16); v,f=tube(np.stack([p[0]+t*2.3,p[1]+.35*t,p[2]-.25*t*t],1),.52*np.sqrt(np.clip(1.06-t**2,0,1)),9); bag.add(v,f,rgb(224,200,160),tW(v)); 
for s in (-1,1): t=np.linspace(0,1,12); v,f=tube(np.stack([p[0]+s*(.2+.9*t),p[1]-3.4*t,p[2]+.2-.35*t],1),.2,6); bag.add(v,f,rgb(160,122,80),tW(v))
bag.make('Girl_Lace',leather)
# strap: over her right shoulder, under her left arm
sp=[]; n_=nrm(np.array([.78,.62,.08])); e1=np.array([0,0,1.])-n_*n_[2]; e1=nrm(e1); e2=np.cross(n_,e1); c=np.array([-.5,138.,2.6])
for a in np.linspace(0,2*math.pi,150,endpoint=False): d=e1*math.cos(a)+e2*math.sin(a); q=on_top(c,d); sp.append(q if q is not None else c+d*14)
sp=np.array(sp)
for _ in range(8): sp=.5*sp+.25*(np.roll(sp,1,0)+np.roll(sp,-1,0))
O=nrm(sp-c); v,f=ribbon(sp+O*.45,O,2.5,.55,True); obj('Girl_Strap',v,f,LE(v,rgb(108,66,42),44),tW(v),leather); STRAP=sp.copy()
# ---------- shorts under the skirt ----------
k=tg&(fc2[:,1]>64)&(fc2[:,1]<112); v,f,w,_=take(V0,F0,W0,k); a_=rings(v,f)
for _ in range(4): v=.5*v+.5*a_(v)
v,f,w,_=subdiv(v,f,w,1); n=normals(v,f); f=f if (n*(v-[0,100,4]))[v[:,1]>96].sum()>0 else f[:,::-1]; n=normals(v,f); v=v+n*.7; obj('Girl_Shorts',v,f,rgb(84,62,45)*(1+.22*noise3(v,.6,12))[:,None],w,skirtm)
k=tg&(fc2[:,1]>36)&(fc2[:,1]<113); v,f,w,_=take(V0,F0,W0,k); v,f,w,_=subdiv(v,f,w,1); n=normals(v,f); n=n if (n*(v-[0,100,4]))[v[:,1]>96].sum()>0 else -n; core=obj('Girl_LegCore',v+n*.9,f,rgb(58,44,34)*np.ones((len(v),1)),w,cloth); core.hide_render=True; core.display_type='WIRE'
def over_legs(o,d): m=o.modifiers.new('OverLegs','SHRINKWRAP'); m.target=core; m.wrap_method='NEAREST_SURFACEPOINT'; m.wrap_mode='OUTSIDE'; m.offset=d; s_=o.modifiers.new('Soften','CORRECTIVE_SMOOTH'); s_.factor=.6; s_.iterations=24; s_.smooth_type='LENGTH_WEIGHTED'; s_.rest_source='ORCO'
# ---------- wrap skirt ----------
def skw(phi,y):
    k=(phi%(2*math.pi))/(2*math.pi)*12; i=np.floor(k).astype(int)%12; f=k-np.floor(k); f=f*f*(3-2*f); W=np.zeros((len(y),len(Rig.ALL))); g=np.interp(y,[SK_Y[3],(SK_Y[2]+SK_Y[3])/2,(SK_Y[1]+SK_Y[2])/2,(SK_Y[0]+SK_Y[1])/2,SK_Y[0]+3],[3,3,2,1,0]); r=np.arange(len(y)); tab=np.array([[AI['Hips']]+[AI[f'Skirt{c:02d}_{s}'] for s in range(3)] for c in range(12)])
    for ch,wc in ((i,1-f),((i+1)%12,f)):
        lo=np.floor(g).astype(int).clip(0,3); fr=g-lo
        for l,wl in ((lo,1-fr),((lo+1).clip(0,3),fr)): W[r,tab[ch,l]]+=wc*wl
    return W
def ragged(base,amp,seed,teeth=30):
    r=np.random.default_rng(seed); k=np.sort(r.random(teeth))*2*math.pi; d=amp*r.uniform(-1,1,teeth); jump=r.uniform(1.0,4.2,teeth)*r.choice([-1,1],teeth); kk=np.r_[k-1e-3,k+1e-3]; o=np.argsort(kk); return lambda p:base(p)+np.interp(p%(2*math.pi),kk[o],np.r_[d,d+jump][o],period=2*math.pi)+.6*np.sin(p*57)+.45*np.sin(p*131+seed)
def skirt(name,off,hem,cd,cl_,seed,p0,p1,nu=90,nv=300,pl=1.,ytop=111.6,lift=1.3,closed=False):
    ph=np.linspace(p0,p1,nv,endpoint=not closed); q=np.linspace(0,1,nu)[:,None]; y=ytop-(ytop-hem(ph))[None]*q; a,bf,bb=skr(y); PP=np.repeat(ph[None],nu,0); dn=q**1.15; e0,e1=np.exp(-((PP-p0)/.09)**2)*(not closed),np.exp(-((PP-p1)/.09)**2)*(not closed)
    tear=lambda sd:(.060*noise3(np.stack([y*.45,0*y+sd,0*y],-1),.8,seed+sd)+.012*np.abs(((y*.21+sd*.37)%1)-.5))*ss(.10,.45,q); PP=PP+tear(3)*e0+tear(7)*e1                                  # torn side edges
    wv=PP*8.5+1.8*np.sin(PP*3+seed)+1.3*np.sin(PP*1.7)*dn; pt=pl*((.16+1.55*dn)*(.72*np.sin(wv)+.16*np.sin(PP*25+seed+dn*1.5))+.35*np.sin(PP*2.2+y*.16+seed)); o2=(off(PP) if callable(off) else off)*(.30+.70*ss(0,.22,q))+pt+(1.1*e0+1.1*e1)*dn; x,z=ell(PP,a+o2,bf+o2,bb+o2); v=np.stack([x,y,z+HZ(y)],-1).reshape(-1,3); n=noise3(v*[1,.35,1],.42,seed); m=np.clip(.46+.24*pt.ravel()/max(pl,.1)+.30*n,0,1)[:,None]; C=mix(cd,cl_,m); Q=np.repeat(q,nv,1).ravel(); yy=v[:,1]; ed_=np.maximum(ss(.35,1.,np.maximum(e0,e1).ravel()**6)*ss(.1,.4,Q)*.45,ss(.955,1.,Q))
    crease=(ss(.62,1.,-np.sin(wv))**2*ss(.08,.5,dn)*(.6+.4*noise3(np.stack([PP*3,y*.05,0*y],-1),2.,seed+9))).ravel(); C=C*(1-.42*np.clip(crease,0,1))[:,None]*(1+.13*ss(.5,1.,np.sin(wv+.5))*dn).ravel()[:,None]; C=C*(1-.30*ss(.12,0,Q))[:,None]; C=blend(C,rgb(158,136,98),.62*ed_); C=blend(C,rgb(80,62,44),.40*ss(.3,1.,noise3(v,.22,seed+5))*ss(.4,.95,Q)); C=blend(C,rgb(128,116,74),.35*ss(.2,.9,noise3(v,.30,seed+8))*ss(.45,1.,Q)); C=blend(C,rgb(58,44,30),.5*ss(.75,1.15,noise3(v,.55,seed+6))); o=obj(name,v,outward(v,grid(nu,nv,closed),[0,85,HZ(85)]),C,skw(PP.ravel(),yy),skirtm); over_legs(o,lift); cloth_edge([o]); return o
SD,SL_=rgb(78,58,40),rgb(142,110,76); R=math.radians
def hemline(*pts): d,v=np.radians([p[0] for p in pts]),[p[1] for p in pts]; return lambda p:np.interp(p,d,v)
def torn(base,amp,seed,teeth): f=ragged(lambda p:0*p,amp,seed,teeth); return lambda p:base(p)+f(p)
skirt('Girl_SkirtUnder',.1,ragged(lambda p:61+2.5*np.cos(p*2+.4),1.6,1),SD*.62,SL_*.58,1,0,2*math.pi,80,420,.7,lift=.6,closed=True)
skirt('Girl_SkirtFlap_0',lambda p:np.interp(p,[R(19),R(45),R(75),R(305),R(322),R(332)],[2.5,2.2,1.,1.,.1,-.3]),torn(hemline((19,79),(27,74),(38,67),(50,61),(64,54),(78,51),(105,54),(140,56),(165,49),(178,44),(193,51),(225,55),(262,51),(296,54),(320,58),(344,64)),1.8,11,84),SD*.97,SL_*.98,21,R(19),R(332),90,500,1.,lift=1.5)
skirt('Girl_SkirtFlap_1',lambda p:np.interp(p,[R(-37),R(0),R(29)],[2.3,1.9,1.4]),torn(hemline((-37,58),(-22,54),(-6,48),(4,43),(14,48),(29,57)),1.6,12,48),SD*1.04,SL_*1.05,22,R(-37),R(29),90,180,.9,lift=1.9)          # apron
# rolled waistband: twisted cloth
bag=Bag(); ph=np.linspace(0,2*math.pi,260,endpoint=False)
for j,(yy,rr,oo) in enumerate(((112.6,1.35,.9),(109.9,1.55,1.5))): y=yy+.8*np.sin(ph+1.2*j)+.35*np.sin(ph*5+j); a,bf,bb=skr(y); x,z=ell(ph,a+oo,bf+oo,bb+oo); v,f=tube(np.stack([x,y,z+HZ(y)],1),rr*(1+.10*np.sin(ph*9+j)),18,True); tw_=np.tile(np.arange(18)/18*6.283,260)+np.repeat(ph*3+.6*np.sin(ph*5+j),18); cr_=noise3(np.c_[np.cos(tw_)*2.2,np.sin(tw_)*2.2,np.repeat(ph,18)*2.2],2.2,70+j); v=v+normals(v,f)*(.42*cr_)[:,None]; bag.add(v,f,mix(SD*.85,SL_*.98,np.clip(.5+.55*cr_,0,1)[:,None]),one(len(v),'Hips'))
bag.make('Girl_SkirtBand',skirtm)
# ---------- belts ----------
def waist(ph,y,o): a,bf,bb=skr(y); x,z=ell(ph,a+o,bf+o,bb+o); return np.stack([x,y,z+HZ(y)],1)
ph=np.linspace(0,2*math.pi,220,endpoint=False); BELT={}
for name,yy,tilt,pha,o,wd,c in (('A',106.0,2.0,.2,2.0,3.7,rgb(112,68,42)),('B',105.4,2.8,2.9,2.5,2.8,rgb(94,58,38))): y=yy+tilt*np.sin(ph+pha); pt=waist(ph,y,o); BELT[name]=(yy,tilt,pha,o); v,f=ribbon(pt,nrm(pt*[1,0,1]-[0,0,HZ(yy)]),wd,.75,True,11,8); col=LE(v,c,46)*(1-.4*(np.abs(np.tile(np.r_[np.linspace(-1,1,11),np.zeros(11)],220))**8))[:,None]; obj('Girl_Belt'+name,v,f,col,one(len(v),'Hips'),leather)
bag=Bag(); by=lambda p,n='A':BELT[n][0]+BELT[n][1]*math.sin(p+BELT[n][2]); pb_=R(9); c=waist(np.array([pb_]),np.array([by(pb_)]),2.9)[0]; t=np.linspace(0,2*math.pi,48,endpoint=False); sq=lambda q:np.sign(q)*np.abs(q)**.55; v,f=tube(np.stack([c[0]+3.0*sq(np.cos(t)),c[1]+2.7*sq(np.sin(t)),np.full(48,c[2])+.0],1),.50,8,True); bag.add(v,f,rgb(150,128,96),one(len(v),'Hips')); t=np.linspace(-1,1,10); v,f=tube(np.stack([c[0]+2.8*t,c[1]+0*t,c[2]+.35+0*t],1),.32,7); bag.add(v,f,rgb(168,146,110),one(len(v),'Hips'))
p=np.linspace(0,1,30); a=R(20)+.05*np.sin(p*3); y=by(R(20))-1-15*p; pt=waist(np.broadcast_to(a,(30,))*1.,y,2.7+.6*np.sin(p*4)); v,f=ribbon(pt,nrm(pt*[1,0,1]-[0,0,4]),2.7*(1-.35*ss(.86,1.,p)),.5); w_=skw(np.arctan2(v[:,0],v[:,2]-4),v[:,1]); bag.add(v,f,LE(v,rgb(112,68,42),47),w_); bag.make('Girl_Buckle',leather)
# ---------- pouches ----------
def pouch(nm,ang,y,sz,c,cf,o=3.9,flap=True):
    base=waist(np.array([ang]),np.array([y]),o+sz[2]*.35)[0]; nz_=nrm(np.array([math.sin(ang)*.95,0,math.cos(ang)])); xx=np.array([nz_[2],0,-nz_[0]]); L=lambda v:base+v[:,:1]*xx+v[:,1:2]*np.array([0,1.,0])+v[:,2:]*nz_; b=Bag(); wp_=.55*one(1,'Hips')+.45*skw(np.array([ang]),np.array([91.])); one_=lambda v:np.repeat(wp_,len(v),0)
    v,f=ball((0,0,0),(sz[0]/2,sz[1]/2,sz[2]/2),40,64,.42); v[:,0]*=(1-.10*v[:,1]/sz[1]*2); v[:,2]*=(1-.22*v[:,1]/sz[1]*2); q=L(v); b.add(q,outward(q,f,base),LE(q,c,48)*(1-.35*ss(.30,.5,np.abs(v[:,0])/sz[0])*ss(.0,.3,np.abs(v[:,1])/sz[1]))[:,None],one_(v))
    if flap:
        s,t=np.meshgrid(np.linspace(-1,1,40),np.linspace(0,1,34),indexing='ij'); W_=sz[0]*.54; top_=sz[1]*.5; ang_=np.interp(t,[0,.25,1],[0,1.45,1.62]); py=np.interp(t,[0,.22,1],[top_+.1,top_+.35,top_-sz[1]*.60]); py=py+ss(.75,1.,t)*sz[1]*.10*np.abs(s)**2.2; pz=np.interp(t,[0,.22,.4,1],[-sz[2]*.42,sz[2]*.30,sz[2]*.62,sz[2]*.68])+.35; v=np.stack([s*W_*(1-.03*t),py,pz-.5*np.abs(s)**6],-1).reshape(-1,3); q=L(v); ed=np.maximum(np.abs(s)**14,ss(.93,1.,t)).ravel(); st=((np.abs(np.abs(s)-.88)<.03)|(np.abs(t-.90)<.018)).ravel(); C_=LE(q,cf,49)*(1-.4*ed)[:,None]; C_=np.where(st[:,None],C_*.6,C_); f=grid(40,34); nn=normals(q,f); f=f if (nn@nz_).sum()>0 else f[:,::-1]; b.add(q,f,C_,one_(v))
        p=np.linspace(0,1,24); v=np.stack([0*p,top_*.55-sz[1]*.62*p,np.interp(p,[0,.6,1],[sz[2]*.72,sz[2]*.80,sz[2]*.62])+.35],1); q=L(v); v2,f=ribbon(q,np.repeat(nz_[None],24,0),sz[0]*.16,.35); b.add(v2,f,LE(v2,cf*.75,50),one_(v2)); t=np.linspace(0,2*math.pi,32,endpoint=False); v=np.stack([sz[0]*.13*sq(np.cos(t)),-sz[1]*.03+sz[0]*.12*sq(np.sin(t)),np.full(32,sz[2]*.80+.75)],1); v2,f=tube(L(v),.24,7,True); b.add(v2,f,rgb(170,146,104),one_(v2))
    for sx in ((-.26,.26) if flap else (0,)):                        # loops over the belt
        t=np.linspace(-1.2,1.2,16); v=np.stack([0*t+sx*sz[0],sz[1]*.5+1.2+2.6*np.sin(t),-sz[2]*.3+1.7*np.cos(t)],1); v2,f=ribbon(L(v),nrm(L(v)-L(v).mean(0)),sz[0]*.13,.3); b.add(v2,f,LE(v2,cf*.8,51),one_(v2))
    b.make(nm,leather)
pouch('Girl_Pouch',R(-56),96.6,(13.4,16.2,6.0),rgb(118,74,46),rgb(104,62,38)); pouch('Girl_PouchSmall',R(78),101.0,(7.0,9.6,5.0),rgb(158,130,92),rgb(140,112,78),3.2)
# ---------- cloth wraps on arms and ankles ----------
def wrap(nm,A,B,t0,t1,c,pitch=3.0,th=.55,seed=1,slant=.9,flare=None,n=200,m=84,tail=None):
    """overlapping bandage round the limb from A to B"""
    A,B=np.asarray(A,float),np.asarray(B,float); ax_=nrm(B-A); L_=np.linalg.norm(B-A); u_=nrm(np.cross(ax_,[.0,.3,1.])); w_=np.cross(ax_,u_); s=np.linspace(t0,t1,n)*L_; ang=np.arange(m)/m*2*math.pi; dd=np.cos(ang)[:,None]*u_+np.sin(ang)[:,None]*w_; R_=np.zeros((n,m)); ii=np.arange(0,n,8); ii=np.r_[ii,n-1]
    q=np.array([[(lambda h:np.linalg.norm(np.array(h[0])-(A+ax_*s[i])) if h[0] else np.nan)(SB.ray_cast(Vector(A+ax_*s[i]+d*14),Vector(-d),14.)) for d in dd] for i in ii]); q=np.where(np.isnan(q),np.nanmedian(q,1,keepdims=True),q); q=np.minimum(q,np.median(q,1,keepdims=True)*1.35)
    for _ in range(3): q=.5*q+.25*(np.roll(q,1,1)+np.roll(q,-1,1))
    for j in range(m): R_[:,j]=np.interp(np.arange(n),ii,q[:,j])
    S,An=np.meshgrid(s,ang,indexing='ij'); bw=((S+slant*np.sin(An+seed)+pitch*An/6.283)/pitch); fr=bw-np.floor(bw); idx=np.floor(bw); lay=th*(.45+.75*fr*(1-ss(.90,1.,fr)))+.10*np.sin(idx*2.3+seed); e=np.minimum(S-s[0],s[-1]-S)+.5*np.sin(An*5+seed)+.3*np.sin(An*11); lay=np.where(e<.5,lay*ss(-.5,.5,e),lay)
    if flare is not None: lay=lay+flare(S/L_,An)
    rr=R_+.18+lay+.10*noise3(np.stack([S,np.cos(An)*3,np.sin(An)*3],-1).reshape(-1,3),.8,seed).reshape(S.shape); v=(A+ax_*S[...,None]+(np.cos(An)[...,None]*u_+np.sin(An)[...,None]*w_)*rr[...,None]).reshape(-1,3); sh=(.52+.62*ss(0,.55,fr)*(1-.25*ss(.88,1.,fr)))*(1+.10*np.sin(idx*1.9)); C=np.asarray(c)*sh.ravel()[:,None]*(1+.14*noise3(v,.7,seed+2)+.08*noise3(v,3.,seed+3))[:,None]; f=grid(n,m,True); f=outward(v,f,0) if 0 else f; nn=normals(v,f); o=v-(A+((v-A)@ax_)[:,None]*ax_); f=f if (nn*o).sum()>0 else f[:,::-1]; return obj(nm,v,f,C,skW(v),wrapm),R_
WC=rgb(98,74,60)
for S,s in (('Left',1),('Right',-1)): wrap('Girl_ArmWrap_'+S,h(S+'ForeArm'),h(S+'Hand'),.36,1.02,WC,3.1,.60,3+s,1.0)
wrap('Girl_UpperArmWrap',h('RightArm'),h('RightForeArm'),.44,.72,WC*1.06,2.7,.55,7,1.1)
for S,s in (('Left',1),('Right',-1)):
    kn,an=h(S+'Leg'),h(S+'Foot'); L_=np.linalg.norm(an-kn); top_=1-(27.-an[1])/L_; wrap('Girl_AnkleWrap_'+S,kn,an+(an-kn)*.0+[0,0,-.4],top_,.985,WC*1.02,3.5,.62,11+s,1.3,flare=lambda t,a,tp=top_:(1.15+.45*np.sin(a*4+s)+.3*np.sin(a*9))*ss(tp+.10,tp+.02,t))
# cords crossing over the ankle wraps
def limb_ring(S,y,a,o): kn,an=h(S+'Leg'),h(S+'Foot'); t=(y-kn[1])/(an[1]-kn[1]); c=kn+(an-kn)*t[:,None]; d=np.stack([np.sin(a),0*a,np.cos(a)],1); q=[]; 
bag=Bag(); TT={S:BVHTree.FromObject(bpy.data.objects['Girl_AnkleWrap_'+S],bpy.context.evaluated_depsgraph_get()) for S in ('Left','Right')}
for S in ('Left','Right'):
    kn,an=h(S+'Leg'),h(S+'Foot')
    for sg in (1,-1):
        a=np.linspace(0,2*math.pi*1.6,150); y=np.linspace(11.5,24.,150); t=(y-kn[1])/(an[1]-kn[1]); c=kn+(an-kn)*t[:,None]; d=np.stack([np.sin(sg*a),0*a,np.cos(a)],1); pt=[]
        for c_,d_ in zip(c,d): q=TT[S].ray_cast(Vector(c_+d_*14),Vector(-d_),14.); pt.append(np.array(q[0]) if q[0] else c_+d_*6)
        pt=np.array(pt); 
        for _ in range(4): pt[1:-1]=.5*pt[1:-1]+.25*(pt[2:]+pt[:-2])
        v,f=ribbon(pt+d*.12,d,1.15,.40); bag.add(v,f,LE(v,rgb(78,52,36),60),skW(v))
bag.make('Girl_AnkleCords',leather)
# ---------- sandals ----------
bag=Bag()
for S,s in (('Left',1),('Right',-1)):
    ft=sv[(sv[:,0]*s>1.5)&(sv[:,1]<5.5)]; zz=np.linspace(ft[:,2].min()-.7,ft[:,2].max()+.8,50); lo,hi=[],[]
    for q in zz: k=np.abs(ft[:,2]-q)<1.3; lo.append(ft[k,0].min() if k.any() else np.nan); hi.append(ft[k,0].max() if k.any() else np.nan)
    lo,hi=[np.convolve(np.pad(np.interp(zz,zz[~np.isnan(q)],np.array(q)[~np.isnan(q)]),4,'edge'),np.ones(9)/9,'valid') for q in (lo,hi)]; u=(zz-zz[0])/(zz[-1]-zz[0]); rd=np.sqrt(np.clip(1-np.clip((.09-u)/.09,0,1)**2,0,1))*np.sqrt(np.clip(1-np.clip((u-.86)/.14,0,1)**2,.0,1)); mid=(lo+hi)/2; hw=(hi-lo)/2+.75; hw=hw*np.maximum(rd,.05); OX=np.r_[mid-hw,(mid+hw)[::-1]]; OZ=np.r_[zz,zz[::-1]]; n=len(OX); lev=((-.0,.94),(.15,1.),(1.0,1.02),(1.55,1.),(1.75,.955),(1.72,.6),(1.66,.05)); V_=[]
    cx_=np.r_[mid,mid[::-1]]; cz=zz.mean()
    for yy,kx in lev: V_.append(np.stack([cx_+(OX-cx_)*kx,np.full(n,yy),cz+(OZ-cz)*(1-(1-kx)*.35)],1))
    V_=np.concatenate(V_); f=grid(len(lev),n,True); f=outward(V_,f,[mid.mean(),.9,cz]); ed=np.repeat([.7,.7,.62,.85,.95,1.,1.],n); bag.add(V_,f,LE(V_,rgb(120,82,54),61)*ed[:,None],skW(V_+[0,.8,0]))
    an=h(S+'Foot'); toe=h(S+'ToeBase'); cx=lambda z_:float(np.interp(z_,zz,mid))
    def over(z0,z1,wd,a0=-8,a1=188,y0=2.2,n=70,oo=.12):
        a=np.radians(np.linspace(a0,a1,n)); k=np.linspace(0,1,n); zc=z0+(z1-z0)*k; pt=[]; Ds=[]
        for a_,z_ in zip(a,zc):
            d=np.array([math.cos(a_)*s,math.sin(a_),0]); c=np.array([cx(z_),y0,z_]); q=SB.ray_cast(Vector(c+d*13),Vector(-d),13.); pt.append(np.array(q[0]) if q[0] else c+d*4.5); Ds.append(d)
        pt,Ds=np.array(pt),np.array(Ds)
        for _ in range(4): pt[1:-1]=.5*pt[1:-1]+.25*(pt[2:]+pt[:-2])
        v,f=ribbon(pt+Ds*oo,Ds,wd,.48); bag.add(v,f,LE(v,rgb(112,72,46),62),skW(v))
    zt=toe[2]; zb=an[2]; Lf=zt-zb; over(zt+1.6,zt+.6,2.5); over(zt-.6,zt-7.0,2.0,oo=.25); over(zt-7.0,zt-.6,2.0,oo=.45); over(zb+9.2,zb+8.6,2.1,oo=.3)
    a=np.linspace(0,2*math.pi,90,endpoint=False); pt=[]; Ds=[]                       # strap behind the heel
    for a_ in a: d=np.array([math.cos(a_),0,-math.sin(a_)]); c=np.array([an[0],0,zb+.3])+[0,7.4+1.4*math.sin(a_)*-1,0]; q=SB.ray_cast(Vector(c+d*13),Vector(-d),13.); pt.append(np.array(q[0]) if q[0] else c+d*4.); Ds.append(d)
    pt,Ds=np.array(pt),np.array(Ds)
    for _ in range(4): pt=.5*pt+.25*(np.roll(pt,1,0)+np.roll(pt,-1,0))
    v,f=ribbon(pt+Ds*.15,Ds,2.3,.5,True); bag.add(v,f,LE(v,rgb(112,72,46),63),skW(v))
bag.make('Girl_Sandals',leather)

# ---------- skin that is well under cloth sinks in a little, so it never pokes through ----------
def tuck(tree,sel,depth,reach=3.2):
    cov=np.zeros(len(sv)); i=np.where(sel)[0]
    for j in i:
        q=tree.ray_cast(Vector(sv[j]-sn[j]*.8),Vector(sn[j]),reach+.8); cov[j]=1. if q[0] else 0.
    a_=rings(sv,sf); c=cov.copy()
    for _ in range(5): c=np.minimum(c,a_(c)+.02)
    c=np.clip((c-.35)/.5,0,1)*cov; return -sn*(depth*c)[:,None]
x_,y_=np.abs(sv[:,0]),sv[:,1]; mv=tuck(bvh(tv,tf[kf]),(x_<27)&(y_>108)&(y_<162)&(hd_<.5),1.5); print('under the top',int((np.abs(mv).sum(1)>.5).sum()))
ev=bpy.context.evaluated_depsgraph_get()
for nme,sel,dp in [('Girl_ArmWrap_'+S_,(sv[:,0]*g_>40),.45) for S_,g_ in (('Left',1),('Right',-1))]+[('Girl_UpperArmWrap',(sv[:,0]<-24)&(sv[:,0]>-44),.45)]+[('Girl_AnkleWrap_'+S_,(sv[:,0]*g_>2)&(y_>9)&(y_<30)&(x_<24),.7) for S_,g_ in (('Left',1),('Right',-1))]: mv=mv+tuck(BVHTree.FromObject(bpy.data.objects[nme],ev),sel,dp,2.6)
me=sbody.data; q=np.empty(len(sv)*3,np.float32)
for kb in me.shape_keys.key_blocks: kb.data.foreach_get('co',q); kb.data.foreach_set('co',(q.reshape(-1,3)+mv).astype(np.float32).ravel())
me.vertices.foreach_set('co',(sv+mv).astype(np.float32).ravel()); me.update()
