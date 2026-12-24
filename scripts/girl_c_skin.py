# skin, eyes, lashes, brows, expressions (run inside girl_b_build.py)
SKB,SKD,SKL=rgb(192,131,93),rgb(142,86,58),rgb(218,160,118)
skin=mat('Girl_Skin',.52,.28,[((3.2,3.2,3.2),.10,3),((14,14,14),.05,2)],sub=.10); eyem=mat('Girl_Eye',.10,.12); hairm=mat('Girl_Hair',.58,.10); lashm=mat('Girl_Lash',.7,.1)
body=(G0=='body'); fc=V0[F0].mean(1); ax=np.abs(fc[:,0]); hidden=((fc[:,1]>84)&(fc[:,1]<110)&(ax<30))|((fc[:,1]>124)&(fc[:,1]<142)&(ax<10.5))
eyec=[EL,ER]; inside=np.zeros(len(F0),bool)
keep=body&~hidden; EXN=['Smile','Blink','Frown','Brows','Open']; DM=D['M']; v,f,w,u=take(V0,F0,W0,keep); base=np.c_[DM[u]]; sv,sf,sw,ex=subdiv(v,f,w,2,base); sf=outward(sv,sf,[0,120,4]) if 0 else sf; sn=normals(sv,sf)
if (sn[(sv[:,2]>18)&(sv[:,1]>172)][:,2]).mean()<0: sf=sf[:,::-1]; sn=-sn
KEYV={n:subdiv(v+D['E_'+n][u],f,w,2)[0] for n in EXN}; LIP,CHK,NOS,LDF,EAR=ex.T; _a=rings(sv,sf); _k=(ss(.02,.35,_a(_a(NOS)))*.6)[:,None]; _o=sv.copy()
for _ in range(14): sv=sv+(_a(sv)-sv)*_k                             # a soft, rounded nose
sv[:,2]+=.25*ss(.2,.9,NOS)*(sv[:,2]>10); KEYV={n:q+sv-_o for n,q in KEYV.items()}; sn=normals(sv,sf); x,y,z=sv.T; FS=float(D['FS']); XS=EL[0]/6.14; FY=lambda q:EYEY+(np.asarray(q)-180.16)*FS; yn=180.16+(y-EYEY)/FS; xn=x/XS; print('face scale',FS,XS); axx=np.abs(x); face=ss(3,9,z)*ss(162,166,yn)
def blend(C,c,k): k=np.clip(k,0,1)[:,None]; return C*(1-k)+c*k
nz=noise3(sv,.30,3); C=SKB*(1+.05*nz)[:,None]; av=rings(sv,sf)
cur=sv.copy()                                                     # soft shading in the folds, light on what sticks out
for _ in range(14): cur=av(cur)
cv=((sv-cur)*sn).sum(1); hd_=ss(163,168,yn); C=blend(C,SKD,np.clip(-cv*np.where(hd_>.5,2.2,3.0),0,.55)); C=blend(C,SKL,np.clip(cv*1.1,0,.30))
C=blend(C,rgb(196,98,70),.42*ss(.25,1.,CHK)*face); C=blend(C,rgb(200,108,80),.20*ss(.3,1.,NOS)); C=blend(C,rgb(190,96,72),.35*ss(.4,1.,EAR)*(axx>9))
C=blend(C,SKL,.35*np.exp(-(xn/3.6)**2-((yn-189.5)/3.)**2)*face+.35*np.exp(-(xn/.7)**2-((yn-179.)/3.2)**2)*face)
C=blend(C,SKD,.45*ss(165.5,162.,yn)*ss(150,156,y)*ss(-2,4,z)+.22*ss(24,12,y))
C=blend(C,rgb(156,86,66),.15*np.exp(-((axx-EL[0])/3.1)**2-((y-EYEY-.3)/2.0)**2)*face)   # round the eyes
MOUTHY=float(y[LIP>.7].mean()); print('mouth y',MOUTHY,mx_ if 0 else '')
lpy=y[LIP>.75]; mx_=np.abs(x[(LIP>.45)&(face>.5)]).max(); seam=np.array([ (lambda k:(lambda zz,yy:yy[np.argmin(zz)])(z[k],y[k]) if k.sum()>4 else np.nan)((np.abs(x-q)<.28)&(np.abs(y-MOUTHY)<1.1*FS)&(sn[:,2]>-.5)&(z>12)) for q in np.linspace(-mx_*.8,mx_*.8,25)]); seam=np.interp(np.arange(25),np.arange(25)[~np.isnan(seam)],seam[~np.isnan(seam)]); seam=np.convolve(np.pad(seam,2,'edge'),np.ones(5)/5,'valid'); MW=3.35*FS; sy=np.interp(x,np.linspace(-mx_*.8,mx_*.8,25),seam); tx=np.clip(1-(x/MW)**2,0,1); dl=y-sy; hu=1.15*FS*tx**.62*(1-.20*np.exp(-(xn/.42)**2)+.06*np.exp(-((np.abs(xn)-.9)/.5)**2)); hl=1.28*FS*tx**.75; sf_=.16*FS; ku=ss(sf_,-sf_,dl-hu)*(dl>0)*(tx>0); kl=ss(sf_,-sf_,-dl-hl)*(dl<=0)*(tx>0)
C=blend(C,rgb(158,86,68),.66*ku*face); C=blend(C,rgb(192,110,88),.62*kl*face); C=blend(C,rgb(224,150,126),.45*kl*np.exp(-(xn/1.5)**2-((dl+.55*hl)/(.45*FS))**2)*face); C=blend(C,SKD,.40*np.exp(-((dl+hl+.55*FS)/(.45*FS))**2)*np.exp(-(xn/2.2)**2)*face); C=blend(C,rgb(84,38,32),.80*np.exp(-((y-np.interp(x,np.linspace(-mx_*.8,mx_*.8,25),seam))/(.17*FS))**2)*ss(MW*1.05,MW*.85,axx)*face)
r=np.random.default_rng(4)                                        # freckles, scars, a little dirt
for _ in range(46):
    s=r.choice([-1,1]); p=np.array([s*r.uniform(.8,7.8),r.normal(176.6,1.0)]); d=np.hypot(xn-p[0],yn-p[1]); C=blend(C,rgb(120,66,42),r.uniform(.16,.38)*np.exp(-(d/r.uniform(.13,.22))**2)*face*(z>12))
def scar(C,a,b,wd=.16,k=.7,rad=3.):
    a,b=np.array(a,float),np.array(b,float); ab=b-a; t=np.clip(((sv-a)@ab)/(ab@ab),0,1); d=np.linalg.norm(sv-a-t[:,None]*ab,axis=1); m=wd*(.4+np.sin(t*math.pi)); return blend(blend(C,SKD*.8,.35*k*np.exp(-(d/(m*2.4))**2)),rgb(226,164,132),k*np.exp(-(d/m)**2))
SB=bvh(sv,sf)
def hit(o,d,far=60): q=SB.ray_cast(Vector(o)+Vector(d)*far,-Vector(d),far*2); return np.array(q[0]) if q[0] else None
def fz(px,py): return hit((px,py,0),(0,0,1))
for a,b in (((6.2,176.6),(8.6,174.2)),((7.2,177.0),(9.0,175.4)),((-6.6,175.4),(-8.4,173.8)),((-7.4,176.4),(-8.8,175.2)),((-.7,186.6),(-.9,184.4))): C=scar(C,fz(a[0]*XS,FY(a[1])),fz(b[0]*XS,FY(b[1])),.13,.75)
for S,xs in ((1,((28,33,1),(31,37,1.6),(36,39,-1.4),(50,53,1.))),(-1,((40,43,1.2),))):
    for a,b,dz in xs: C=scar(C,hit((S*a,h('LeftArm')[1],h('LeftArm')[2]-1),(0,.55,.83)),hit((S*b,h('LeftArm')[1],h('LeftArm')[2]+dz),(0,.55,.83)),.17,.6)
for a,b in (((9.,66.),(12.5,63.)),((13.,40.),(15.,35.)),((-13.,70.),(-9.6,66.5)),((-9.,38.),(-11.,34.))): C=scar(C,fz(*a),fz(*b),.2,.5)
C=blend(C,rgb(96,70,48),np.clip(.55*ss(20,2,y)*(.55+.6*noise3(sv,.8,8)),0,.5)+.22*ss(.55,1.1,noise3(sv,.45,9))*(y<150))
# scalp under the hair
HC=np.array([0,FY(182.),hz+3.5*FS]); phi=np.arctan2(sv[:,0]-HC[0],sv[:,2]-HC[2]); HLY=lambda p:np.interp(np.abs(p),np.radians([0,14,30,44,54,62,72,88,104,120,140,180]),[192.2,192.4,192.0,190.6,187.6,184.0,181.0,180.0,184.5,177.,171.,169.5]); earm=(EAR>.12)&(axx>9.5*XS); scalp=ss(-.6,.8,yn-HLY(phi)+.3*np.sin(phi*37)*ss(0,1,np.abs(phi)))*(~earm)*(yn>165); C=blend(C,rgb(34,24,20),.96*scalp)
nailb=None
for S,s in (('Left',1),('Right',-1)):                            # nails
    for fn in ('Thumb','Index','Middle','Ring','Pinky'):
        a,b=h(f'{S}Hand{fn}3'),h(f'{S}Hand{fn}4'); t=((sv-a)@(b-a))/((b-a)@(b-a)); upv=np.array([0,1.,0]) if fn!='Thumb' else nrm(np.array([-s*.2,.75,.65])); c=a+(b-a)*.80; d=np.linalg.norm((sv-c)*[1,.5,1],axis=1); k=(sn@upv>.62)*ss(1.05,.8,d); C=blend(C,rgb(214,158,128),.6*k)
def browline(t): return EL[0]*(.37+1.22*t), EYEY+FS*6.14*(.372+.108*np.sin(np.clip(t/.74,0,1)*math.pi/2)**1.2-.105*np.clip((t-.70)/.34,0,1)**1.6)     # a gentle bow, not a hook
def browth(t): return FS*.47*(1-ss(.42,1.05,t)*.84)*(.34+.66*ss(-.02,.38,t))                                  # half thickness: soft inner end, thin outer end
lm=ss(MW*1.0,MW*.7,axx)*(z>10)*(np.abs(y-MOUTHY)<2.4*FS); up_=lm*np.where(dl<=0,.17*np.exp(-(dl/(.9*FS))**2),-.15*np.exp(-(dl/(.9*FS))**2))*FS; sv[:,1]+=up_                          # lips meet
for n in EXN: KEYV[n][:,1]+=up_
_f=.11*(KEYV['Frown']-sv); sv=sv-_f; KEYV={n:q-_f for n,q in KEYV.items()}                                  # her resting face does not frown
_m=(.75*np.exp(-((axx-EL[0])/(3.6*FS))**4)*ss(EYEY+1.35*FS,EYEY+2.0*FS,y)*ss(EYEY+4.6*FS,EYEY+3.2*FS,y)*ss(8,12,sv[:,2]))[:,None]; _o=sv.copy()
for _ in range(40): sv=sv+(av(sv)-sv)*_m                           # lighter upper lids, no heavy fold under the brow
KEYV={n:q+sv-_o for n,q in KEYV.items()}
sgx=np.sign(x); fr_=ss(8,12,sv[:,2]); g2=lambda cx,cy,rx,ry:np.exp(-((axx-cx)/rx)**2-((y-cy)/ry)**2)*fr_
# a warm, small smile: corners up in one soft curve, cheeks lifted, lower lids pushed up by them
um=axx/MW; arc=np.where(um<1,um**1.8,np.exp(-((um-1)/.62)**2)); ml=np.exp(-(np.where(y>MOUTHY,(y-MOUTHY)/2.5,(y-MOUTHY)/2.0)/FS)**2)*fr_; dS=np.zeros_like(sv)
dS[:,1]+=FS*(.78*arc-.06*np.exp(-(um/.5)**2))*ml; dS[:,0]+=sgx*FS*.46*arc*ml; dS[:,2]-=FS*.30*arc*ml; dS[:,1]+=FS*.30*np.exp(-(um/.55)**2)*ss(MOUTHY-.1*FS,MOUTHY-1.0*FS,y)*ss(MOUTHY-3.2*FS,MOUTHY-1.4*FS,y)*fr_
ck=g2(EL[0]*.94,FY(173.2),2.9*FS,2.3*FS); dS[:,1]+=.42*FS*ck; dS[:,2]+=.40*FS*ck; dS[:,0]+=sgx*.10*FS*ck
ll=np.exp(-((axx-EL[0])/(2.7*FS))**2)*np.where(y<EYEY-.75*FS,np.exp(-((y-EYEY+.95*FS)/(1.25*FS))**2),ss(EYEY-.1*FS,EYEY-.75*FS,y))*fr_; dS[:,1]+=.36*FS*ll
def offeye(Q):                                                    # lids slide over the eyeball, never into it
    RE_=np.ptp(V0[np.unique(F0[G0=='helper-l-eye'])][:,0])/2
    for c in (EL,ER): d2=(Q[:,0]-c[0])**2+(Q[:,1]-c[1])**2; r_=RE_*1.035; k=(d2<r_**2*.96)&(sv[:,2]>c[2]); zz=c[2]+np.sqrt(np.maximum(r_**2-d2,0)); b2=(sv[:,0]-c[0])**2+(sv[:,1]-c[1])**2; was=sv[:,2]-(c[2]+np.sqrt(np.maximum(r_**2-b2,0))); Q[:,2]=np.where(k&(was>-.25*FS),np.maximum(Q[:,2],zz+np.minimum(was,0)),Q[:,2])
    return Q
KEYV['Smile']=offeye(sv+dS)
# tender: the inner ends of the brows lift a little, the outer ends rest
yb_=EYEY+FS*6.14*.44; dT=np.zeros_like(sv); vb=np.exp(-((y-yb_)/(2.1*FS))**2)*ss(EYEY+1.1*FS,EYEY+2.1*FS,y)*fr_; dT[:,1]+=FS*vb*(.62*np.exp(-((axx-EL[0]*.35)/(2.3*FS))**2)+.12*ss(EL[0]*1.9,EL[0]*1.2,axx)); KEYV['Soft']=sv+dT; dB=np.zeros_like(sv); dB[:,1]=FS*vb*(.55+.40*np.exp(-((axx-EL[0]*1.12)/(2.6*FS))**2))*np.exp(-((axx-EL[0])/(6.*FS))**4); KEYV['Brows']=sv+dB; EXN=EXN+['Soft']
tb=np.clip((np.abs(sv[:,0])/EL[0]-.37)/1.22,-.2,1.2); C=blend(C,rgb(92,58,42),.55*ss(1.4,.4,np.abs(sv[:,1]-browline(tb)[1])/(browth(tb)*1.1+.05))*ss(-.06,.16,tb)*ss(1.03,.85,tb)*face)
sn=normals(sv,sf); SB=bvh(sv,sf)
sbody=obj('Girl_Body',sv,sf,C,sw,skin,sn)
def keyed(o,name,V):
    if not o.data.shape_keys: o.shape_key_add(name='Basis')
    k=o.shape_key_add(name=name); k.data.foreach_set('co',np.asarray(V,np.float32).ravel()); k.slider_min=-.5; k.slider_max=1.5; k.value=0.
for n in EXN: keyed(sbody,n,KEYV[n])
# ---------- eyes ----------
LID={}; eb_=V0[np.unique(F0[G0=='helper-l-eye'])]; RE=(np.ptp(eb_[:,0])/2)*1.0; print('eye radius',RE)
for nm,c in (('L',EL),('R',ER)):
    xs=np.linspace(c[0]-RE*1.15,c[0]+RE*1.15,70); U,Lw=np.full(70,np.nan),np.full(70,np.nan)
    for i,xx in enumerate(xs):
        for yy in np.linspace(c[1]-2.6,c[1]+2.6,90):
            q=SB.ray_cast(Vector((xx,yy,60)),Vector((0,0,-1))); d2=RE**2-(xx-c[0])**2-(yy-c[1])**2; ez=c[2]+math.sqrt(d2) if d2>0 else -99
            if (not q[0]) or q[0][2]<ez+.0: U[i]=np.fmax(U[i],yy); Lw[i]=np.fmin(Lw[i],yy)
    k=~np.isnan(U); xs,U,Lw=xs[k],U[k],Lw[k]; sm=lambda q:np.convolve(np.pad(q,3,'edge'),np.ones(7)/7,'valid'); LID[nm]=(xs,sm(U),sm(Lw)); print('eye',nm,'x',xs[0].round(2),xs[-1].round(2),'open',np.max(U-Lw).round(2),'centre',c.round(2))
for nm,c,b in (('L',EL,'Leye'),('R',ER,'Reye')):
    xs,U,Lw=LID[nm]; w_=(xs[-1]-xs[0])/2; r_=RE*1.0; a,t=np.meshgrid(np.linspace(0,1.9,90),np.linspace(0,2*math.pi,96,endpoint=False),indexing='ij'); d=np.stack([np.sin(a)*np.cos(t),np.sin(a)*np.sin(t),np.cos(a)],-1).reshape(-1,3); IR=w_*.60; A=a.ravel(); T_=t.ravel(); vv=c+d*r_*(1+.035*np.exp(-(A*r_/IR/.8)**4))[:,None]; q=np.sin(A)*r_/IR; q=np.where(A>1.5,9,q); st=.5+.5*np.sin(T_*29+2.4*np.sin(T_*7)); k=np.clip(.15+.35*st*ss(.35,.9,q)+.75*ss(.2,-1,np.sin(T_))*ss(.4,.7,q),0,1)[:,None]
    ir=mix(rgb(40,20,13),rgb(112,66,34),k); ir=mix(ir,rgb(26,14,10),ss(.78,1.,q)[:,None]); ir=mix(ir,rgb(8,6,6),(1-ss(.40,.47,q))[:,None]); wh=mix(rgb(226,214,200),rgb(176,128,112),ss(.5,1.15,A)[:,None]); k=ss(.97,1.06,q)[:,None]; cc=ir*(1-k)+wh*k; yu=np.interp(vv[:,0],xs,U); cc=cc*(1-.62*ss(1.15,-.05,yu-vv[:,1]))[:,None]
    for hx_,hy_,hr,hv in ((.34,.40,.20,1.5),(-.36,-.38,.10,.55)): qd=np.hypot(vv[:,0]-c[0]-hx_*IR,vv[:,1]-c[1]-hy_*IR)/IR; cc=mix(cc,np.full(3,hv),(1-ss(hr*.75,hr*1.1,qd))[:,None])
    obj('Girl_Eye_'+nm,vv,grid(90,96,True),cc,one(len(vv),b),eyem)
    # upper lash band and lower line, thicker towards the outer corner
    s=1 if nm=='L' else -1; e_=(xs-xs[0])/(xs[-1]-xs[0]); e_=e_ if s>0 else 1-e_; bag=Bag(); KB=[]
    def lidz(px,py): q=SB.ray_cast(Vector((px,py,60)),Vector((0,0,-1))); d2=RE**2-(px-c[0])**2-(py-c[1])**2; return max(q[0][2] if q[0] else -99,c[2]+math.sqrt(max(d2,0)))
    for line,th,dy,outw in ((U,(.20+.40*np.sin(np.clip(e_*1.0,0,1)*math.pi*.74))*(.10+.90*ss(1.,.80,e_)),+1,.30),(Lw,.03+.06*e_,-1,.0)):
        rows=[(line+dy*(th*q-.05*(1-q)),.07+.13*math.sin(q*math.pi)) for q in np.linspace(0,1,7)]; R=[]
        for ry,oz in rows: zz=np.array([lidz(a_,b_) for a_,b_ in zip(xs,ry)]); zz=np.convolve(np.pad(zz,3,'edge'),np.ones(7)/7,'valid'); R.append(np.stack([xs+s*outw*ss(.8,1.,e_)*(1 if dy>0 else 0),ry+(outw*.9*ss(.86,1.,e_) if dy>0 else 0),zz+oz],1))
        n_=len(xs); vv=np.concatenate(R); ff=grid(7,n_); ff=outward(vv,ff,c); bag.add(vv,ff,rgb(26,16,14) if dy>0 else rgb(92,52,40),one(len(vv),'Head')); q=vv.copy(); 
        if dy>0: q[:,1]-=np.tile(U-Lw,7)*.96; q[:,2]+=.25
        KB.append(q)
    o=bag.make('Girl_Lash_'+nm,lashm); keyed(o,'Blink',np.concatenate(KB)); _q=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',_q); _q=_q.reshape(-1,3).astype(float); _e=np.where((np.abs(sv[:,0]-c[0])<4.5*FS)&(np.abs(sv[:,1]-c[1])<3.*FS)&(sv[:,2]>c[2]))[0]; keyed(o,'Smile',_q+near(_q,sv[_e],(KEYV['Smile']-sv)[_e],4))
# ---------- brows: strong, dark, slightly drawn down; short overlapping hairs ----------
bv,bf,bc=[],[],[]; KF=[]
for s in (-1,1):
    for i in range(1500):
        t=.97*r.random()**.86; X,Y=browline(t); th=browth(t); off=r.uniform(-1,1); Y+=th*off; an=math.radians(np.interp(t,[0,.12,.4,.75,1],[40,26,14,-8,-26])+r.uniform(-6,6)-off*12); Lh=FS*r.uniform(.6,1.05)*(1-.25*t); n0=len(bv)
        for q in np.linspace(0,1,4):
            for e in (-1,1):
                wd=.023*(1-q)**.6+.003; px=s*(X+math.cos(an)*Lh*q-math.sin(an)*wd*e); py=Y+math.sin(an)*Lh*q+math.cos(an)*wd*e; p=fz(px,py); bv.append([px,py,p[2]+.03+.05*q])
        bf+=[[n0+2*k,n0+2*k+1,n0+2*k+3,n0+2*k+2] for k in range(3)]; bc+=[r.uniform(.7,1.3)]*8
bv=np.array(bv); bf=np.array(bf); q=np.cross(bv[bf[:,2]]-bv[bf[:,0]],bv[bf[:,3]]-bv[bf[:,1]])[:,2]<0; bf[q]=bf[q][:,::-1]; bnn=np.tile([0,.2,1.],(len(bv),1)); brows=obj('Girl_Brows',bv,bf,rgb(64,42,32)*np.array(bc)[:,None],one(len(bv),'Head'),lashm,nrm(bnn))
fs=np.where((z>8)&(yn>178)&(yn<196))[0]
for n in EXN: j=near(bv,sv[fs],(KEYV[n]-sv)[fs],4); keyed(brows,n,bv+j)
C=None
