# hair in painted-looking locks, braids with bone beads, patterned headband, earrings (run inside girl_b_build.py)
def hairshader():
    m=hairm; t=m.node_tree; N=t.nodes.new; L=t.links.new; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); src=b.inputs['Base Color'].links[0].from_socket; r_=N('ShaderNodeAttribute'); r_.attribute_name='rest'; mp=N('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(5.5,.10,1.); L(r_.outputs['Vector'],mp.inputs['Vector']); n=N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1; n.inputs['Detail'].default_value=3; L(mp.outputs[0],n.inputs['Vector']); mr=N('ShaderNodeMapRange'); mr.inputs['From Min'].default_value=.28; mr.inputs['From Max'].default_value=.72; mr.inputs['To Min'].default_value=.45; mr.inputs['To Max'].default_value=1.75; L(n.outputs[0],mr.inputs['Value']); mx=N('ShaderNodeVectorMath'); mx.operation='SCALE'; L(src,mx.inputs[0]); L(mr.outputs[0],mx.inputs['Scale']); L(mx.outputs[0],b.inputs['Base Color']); bu=N('ShaderNodeBump'); bu.inputs['Strength'].default_value=.55; bu.inputs['Distance'].default_value=.25; L(n.outputs[0],bu.inputs['Height']); L(bu.outputs[0],b.inputs['Normal'])
hairshader(); x,y,z=sv.T; rng=np.random.default_rng(12); dg=math.pi/180
hv=sv[scalp>.3]; HR=np.array([np.abs(sv[(yn>186)&(np.abs(z-HC[2])<4)&(~earm)][:,0]).max(),y.max()-HC[1],(sv[(yn>188)&(yn<192)][:,2].max()-sv[(yn>188)&(yn<192)][:,2].min())/2]); HC[2]=(sv[(yn>188)&(yn<192)][:,2].max()+sv[(yn>188)&(yn<192)][:,2].min())/2; print('head radii',HR.round(2),'centre',HC.round(2))
COLV=np.r_[sv,tv]; COL=BVHTree.FromPolygons([Vector(p) for p in COLV],sf.tolist()+(tf+len(sv)).tolist())
def pushout(P,mg,it=1):
    Q=P.reshape(-1,3)
    for i in range(len(Q)):
        q=COL.find_nearest(Vector(Q[i]),9.)
        if q[0] is None: continue
        d=(Q[i]-np.array(q[0]))@np.array(q[1])
        if d<mg[i]: Q[i]+=np.array(q[1])*(mg[i]-d)
    return Q.reshape(P.shape)
def smooth(P,n):
    for _ in range(n): P[:,1:-1]=.5*P[:,1:-1]+.25*(P[:,2:]+P[:,:-2])
    return P
K=30; KH_=13; SH=h('LeftArm')[1]
def resample(P):
    s=np.concatenate([np.zeros((len(P),1)),np.cumsum(np.linalg.norm(np.diff(P,axis=1),axis=2),1)],1); u=np.linspace(0,1,K); return np.stack([np.stack([np.interp(u*s[i,-1],s[i],P[i,:,j]) for j in range(3)],1) for i in range(len(P))]),s[:,-1]
# headband plane: across the forehead, a little lower at the back
BC=np.array([0,FY(188.2)-.22*13.,HC[2]]); BN_=nrm(np.array([0,1.,-.22])); bdist=lambda P:(P-BC)@BN_
BANDL=lambda az:np.interp(np.abs(az)/dg,[0,38,52,75,120,180],[.3,.5,1.5,2.6,2.9,2.6])                       # how thick the hair lies under the band
def press(P,sm=2,extra=0.):
    '''hair pulled in where the band ties it'''
    q=(P-HC)/HR; l=np.linalg.norm(q,axis=-1); az=np.arctan2(q[...,0],q[...,2]); b=np.abs(bdist(P)); lim=1+(BANDL(az)+extra+.45*np.maximum(b-1.6,0)**1.2)/HR.mean(); m=(b<4.5)&(l>lim)&(P[...,1]>FY(181)); return smooth(np.where(m[...,None],HC+q/l[...,None]*HR*lim[...,None],P),sm)
def hairw(Q,front):
    W=np.zeros((len(Q),len(Rig.ALL))); r=np.arange(len(Q)); hd=AI['Head']; nm=['HairF0','HairF1'] if front else [f'HairB{k}' for k in range(5)]; Hs=np.array([HAIRB[n] for n in nm]); ns=Hs.shape[1]-1; ys=Hs[0,:,1]; s=np.interp(-Q[:,1],-ys,np.arange(len(ys)))-.5; s=np.where(Q[:,1]>ys[0],-.5-.5*ss(0,5,Q[:,1]-ys[0]),s); s=np.clip(s,-1,ns-1); xs=Hs[:,1,0]; kx=np.interp(Q[:,0],xs,np.arange(len(xs)))
    if front: kx=np.round(kx)
    c0=np.floor(kx).astype(int).clip(0,len(xs)-2); fx=kx-c0; s0=np.floor(s).astype(int); fs=s-s0; tab=np.array([[hd]+[AI[f'{c}_{k}'] for k in range(ns)] for c in nm])
    for c,wc in ((c0,1-fx),(c0+1,fx)):
        for k,wk in ((s0,1-fs),(np.minimum(s0+1,ns-1),fs)): W[r,tab[c,k+1]]+=wc*wk
    return W
def locks(P,wd,th,tone,front=False,m=10,ref=None):
    """tapered, slightly curved clumps; 'rest' runs along the hair so the shader draws strands"""
    n,k=P.shape[:2]; u=np.linspace(0,1,k); T=nrm(np.gradient(P,axis=1)); c=HC if ref is None else ref; O=P-np.where(P[...,1:2]>HC[1]-4,HC,np.stack([0*P[...,0],P[...,1],0*P[...,0]+2.],-1)); O=nrm(O-T*(O*T).sum(-1,keepdims=True)); S_=np.cross(T,O); a=np.arange(m)/m*2*math.pi; pr=(np.clip(ss(.0,.16,u),.0,1)*.80+.20)*np.clip(1-u**3.2,0,1)**.75+.02; w_=wd[:,None]*pr; t_=th[:,None]*pr**.8; V=(P[:,:,None]+S_[:,:,None]*(np.cos(a)*w_[...,None])[...,None]+O[:,:,None]*((np.where(np.sin(a)>0,1.,.45)*np.sin(a)-.18*np.cos(a)**2)*t_[...,None])[...,None]); ln=np.concatenate([np.zeros((n,1)),np.cumsum(np.linalg.norm(np.diff(P,axis=1),axis=2),1)],1)
    rs=np.stack([np.cos(a)[None,None]*w_[...,None]+0*V[...,0],np.repeat(ln[...,None],m,2),np.arange(n)[:,None,None]*3.7+0*V[...,0]],-1); F=grid(k,m,True); F=(np.arange(n)[:,None,None]*k*m+F).reshape(-1,4); V=V.reshape(-1,3); C=mix(rgb(29,22,20),rgb(74,56,47),np.clip(tone,0,1)[:,None,None,None])*(.80+.38*u[None,:,None,None])*np.where(np.sin(a)>-.1,1,.6)[None,None,:,None]; C=np.broadcast_to(C,(n,k,m,3)).reshape(-1,3); nn=normals(V,F); F=F if (nn*np.repeat(O.reshape(-1,3),m,0)*np.tile(np.sin(a),n*k)[:,None]).sum()>0 else F[:,::-1]; return V,F,C,rs.reshape(-1,3),hairw(V,front)
VS,FS_,CS,RS,WS=[],[],[],[],[]; nv=0
def addl(q):
    global nv; V,F,C,R_,W=q; VS.append(V); FS_.append(F+nv); CS.append(C); RS.append(R_); WS.append(W); nv+=len(V)
# ---- combed from the parting, tied by the band, then loose wavy hair that gathers into pointed locks
r=np.random.default_rng(3); _e=sv[earm&(x>0)]; EZ=(_e[:,2].min()+_e[:,2].max())/2; print('ear x',_e[:,0].max().round(1),'y',_e[:,1].min().round(1),_e[:,1].max().round(1),'z',_e[:,2].min().round(1),_e[:,2].max().round(1),'az',round(math.atan2(_e[:,0].mean()/HR[0],(EZ-HC[2])/HR[2])/dg))
AF=math.asin(np.clip((FY(192.7)-HC[1])/HR[1],0,.99))/dg; BRX=np.array(HAIRB['HairF1'][0]); XT=lambda az:np.interp(az,[70,95,108,125,150,180],[13.0,14.6,15.2,12.6,7.6,0.]); ZT=lambda az:np.interp(az,[70,95,108,125,150,180],[2.,-4.,-7.4,-10.6,-13.0,-13.8])
class Guides:
    """pointed locks: every hair near a guide drifts to its tip and shares its wave"""
    def __init__(s,seed,n,l0,l1):
        g=np.random.default_rng(seed); s.az=np.r_[np.linspace(103,177,n)]+g.normal(0,2.5,n); s.az=np.r_[s.az,-s.az[::-1]+g.normal(0,3,n)]; m=2*n; a=np.abs(s.az); s.L=np.interp(a,[100,125,150,180],[l0*.66,l0*.82,l0,l1])+g.uniform(-5,5,m); s.ph=g.uniform(0,6.28,m); s.lam=g.uniform(20,30,m); s.amp=g.uniform(1.5,2.9,m); s.fl=g.normal(.9,1.3,m); s.tone=g.normal(0,.10,m); s.dx=g.normal(0,1.2,m)
def comb(n,side,lift,seed,gd,q0=0.,q1=1.,conv=.80,wid=0.,KC=13):
    """n hairs on one side; returns paths, thickness, their guide"""
    g=np.random.default_rng(seed); q=q0+(q1-q0)*(np.arange(n)+g.random(n))/n; a0=np.interp(q,[0,.80,1.],[AF,96,122])*dg; pe=np.clip(np.interp(q,[0,.18,.45,.75,1.],[50,68,104,140,179])+g.normal(0,2.2,n),47,181); lay=np.maximum(lift+g.normal(0,.22,n),.25); d0=np.stack([side*(.010+.012*g.random(n)),np.sin(a0),np.cos(a0)],1); d0=nrm(d0)
    yb_=BC[1]+.22*HR[2]*np.cos(pe*dg)*.9; be=np.arcsin(np.clip((yb_-HC[1])/HR[1],-.2,.95)); d1=np.stack([side*np.sin(pe*dg)*np.cos(be),np.sin(be),np.cos(pe*dg)*np.cos(be)],1); om=np.arccos(np.clip((d0*d1).sum(1),-1,1))[:,None]; t=np.linspace(0,1,KC)[None]; D_=(np.sin((1-t)*om)/np.sin(om))[...,None]*d0[:,None]+(np.sin(t*om)/np.sin(om))[...,None]*d1[:,None]; D_=nrm(D_)
    rho=1+((1.0+1.1*ss(0,.22,q))[:,None]*ss(1.05,.25,t)+.5*np.sin(np.clip(t*2.2,0,1)*math.pi)+lay[:,None]*(.88+.12*ss(0,.30,t))+(1.0*np.sin(np.clip(t*1.0,0,1)*math.pi)**1.2)*(.6+.4*ss(1.,.3,q))[:,None])/HR.mean(); A=HC+D_*HR*rho[...,None]
    EX=A[:,-1]; a_=side*pe; gi=np.abs(a_[:,None]-gd.az[None]+g.normal(0,3,(n,1))).argmin(1); front=pe<66; L_=gd.L[gi]*g.uniform(.84,1.04,n); Yend=np.where(front,BRX[1]+.4,EYEY-L_); u=np.linspace(0,1,K-KC+5)[None,1:]; Y=EX[:,1:2]+(Yend-EX[:,1])[:,None]*u; dr=EX[:,1:2]-Y
    aw=pe[:,None]+(np.maximum(pe,113)[:,None]-pe[:,None])*ss(-2.5,4.5,dr); f_=ss(0,24,dr); xs=side*XT(aw)*1.; zs=ZT(aw)-lay[:,None]*.75; cb=np.cos(np.arcsin(np.clip((Y-HC[1])/HR[1],-.6,.95))); kk=1+(lay[:,None]+.6)/HR.mean(); Xs=HC[0]+side*np.sin(aw*dg)*cb*HR[0]*kk; Zs=HC[2]+np.cos(aw*dg)*cb*HR[2]*kk; X_=Xs*(1-f_)+xs*f_; Z_=Zs*(1-f_)+zs*f_
    ga=np.abs(gd.az[gi])[:,None]; gx=np.sign(gd.az[gi])[:,None]*XT(ga)+gd.dx[gi][:,None]; gz=ZT(ga)-lay[:,None]*.7; h=ss(.12,1.,u*1.)*f_; c_=conv*h*(1-.25*g.random((n,1))); X_=X_*(1-c_)+gx*c_; Z_=Z_*(1-c_)+gz*c_; w=6.283*(Y/gd.lam[gi][:,None])+gd.ph[gi][:,None]+g.normal(0,.25,(n,1)); am=(gd.amp[gi][:,None]*(1+wid))*ss(3,26,dr)*(.45+.75*u); out=gd.fl[gi][:,None]*ss(.55,1.,u)**1.5*2.; X_=X_+np.sin(w)*am+np.sign(X_)*out*np.sin(ga*dg); Z_=Z_+np.cos(w*.93)*am*.65+out*np.cos(ga*dg)
    bx=side*BRX[0]; k2=ss(0,1,u); X_=np.where(front[:,None],EX[:,0:1]*(1-k2)+(bx+g.normal(0,.35,(n,1)))*k2,X_); Z_=np.where(front[:,None],EX[:,2:3]*(1-k2)+(BRX[2]+g.normal(0,.35,(n,1)))*k2,Z_)
    P=np.concatenate([A,np.stack([X_,Y,Z_],-1)],1); P,_=resample(P); P=smooth(P,2); mg=np.repeat(lay*.8+.35,K); P=pushout(P,mg); P=smooth(P,3); P=pushout(P,mg*.9); P=press(P); return P,lay,gi,gd.tone[gi]
def shine(P):                                                     # painted light on the crown, between parting and band
    d=nrm((P-HC)/HR); th=np.arccos(np.clip(d[...,1],-1,1)); return (1.05*np.exp(-((th-.80)/.17)**2)*(P[...,1]>BC[1])*(.55+.55*noise3(P*[1,.6,1],.9,33)))+(.60*np.exp(-((P[...,1]-(EYEY-16)-2.5*noise3(P*[1,.2,1],.6,34))/5.)**2))
def addh(P,wd,th,tone,m=10,front=False): q=locks(P,wd,th,tone,front,m); s_=np.repeat(np.clip(shine(P),0,1).reshape(-1),m)[:,None]; addl((q[0],q[1],q[2]*(1+1.2*s_)+rgb(150,132,120)*.30*s_,q[3],q[4]))
MASS=[]
for lyr,(n,lift,wd,ng,l0,l1) in enumerate(((60,.5,2.3,6,46,54),(64,1.5,2.1,7,40,52),(66,2.5,1.9,6,33,47))):
    gd=Guides(40+lyr,ng,l0,l1)
    for side in (-1,1): P,lay,gi,tn=comb(n,side,lift,100+lyr*7+side,gd); MASS.append(P); addh(P,wd*r.uniform(.60,1.15,n),.60*r.uniform(.8,1.2,n),.34+.10*lyr+tn+r.normal(0,.13,n))
    for side in (-1,1): n2=(60,90,130)[lyr]; P,lay,gi,tn=comb(n2,side,lift+.45,200+lyr*7+side,gd,conv=.72,wid=.12); addh(P,r.uniform(.14,.50,n2),r.uniform(.10,.22,n2),.45+.08*lyr+tn+r.normal(0,.22,n2),m=6)
ex_=EL[0]; WP=[]; WW=[]; TT_=[]
q=np.linspace(0,1,K); a_=np.interp(q,[0,.80,1.],[AF+1,96,122])*dg; P=HC+np.stack([0*a_,np.sin(a_),np.cos(a_)],1)*HR*(1+(1.0+1.1*ss(0,.22,q)+1.75)/HR.mean())[:,None]; q=locks(P[None],np.array([1.3]),np.array([.8]),np.array([.5])); addl((q[0],q[1],np.broadcast_to(rgb(92,62,47),q[2].shape),q[3],q[4]))      # the parting line itself
for s in (-1,1):                                                   # hair at the temples, from under the band to the braid; the ear stays free
    e=np.array(HAIRB['HairF0' if s<0 else 'HairF1'][0]); pe_=abs(math.atan2(e[0]/HR[0],(e[2]-HC[2])/HR[2]))
    u=np.linspace(0,1,K); yband=lambda a_:BC[1]+.22*HR[2]*np.cos(a_)*.95
    for i in range(66):
        if i<34: f=i/33.; ph_=(49+22*f)*dg+(pe_*(.97+.05*f)-(49+22*f)*dg)*ss(0,1,u)**.8+r.normal(0,.02); y0=yband(ph_[0])+2.; yy=y0+(e[1]+1.2-y0)*u; k_=ss(.6,1.,u)[:,None]; o_=.9; w_=r.uniform(.8,1.3)*(.45+.55*min(1,f*4))
        else: f=(i-34)/31.; a0,a1=(60+34*f)*dg,(118+9*f)*dg; ph_=a0+(a1-a0)*u**.85+r.normal(0,.02); yy=yband(ph_)+.8-(5.6-4.6*f)*ss(0,.35,u)-7.*ss(.45,1.,u)+r.normal(0,.2); k_=0*u[:,None]; o_=1.0+.9*f; w_=r.uniform(.8,1.25)
        c_=np.clip((yy-HC[1])/HR[1],-1,1); rr=np.sqrt(1-c_**2)*(1+o_/HR.mean()); A=np.stack([rr*np.sin(s*ph_)*HR[0],yy-HC[1],rr*np.cos(ph_)*HR[2]],-1)+HC; A=A*(1-k_)+(e+[0,.6,0]+r.normal(0,.3,3))*k_; WP.append(A); WW.append(w_); TT_.append(.42+r.normal(0,.15))
WP=np.array(WP); WP=pushout(WP,np.full(len(WP)*K,.40)); WP=smooth(WP,3); WP=press(WP); addh(WP,np.array(WW),np.full(len(WP),.42),np.array(TT_))
gd=Guides(77,8,34,50); gd.fl*=.3; gd.amp*=.7                                             # stray ends that lift off the outline
for side in (-1,1):
    P,lay,gi,tn=comb(18,side,2.6,300+side,gd,conv=.5,wid=.3); u=np.linspace(0,1,K)[None,:,None]; o_=nrm(P-np.where(P[...,1:2]>HC[1],HC,np.stack([0*P[...,0],P[...,1],0*P[...,0]-2.],-1))); P=P+o_*(np.sin(np.clip(u*r.uniform(1.0,1.6,(18,1,1)),0,1)*math.pi)*r.uniform(-.3,1.6,(18,1,1)))+np.sin(u*6+r.uniform(0,6,(18,1,1)))*r.normal(0,.6,(18,1,3))*u; addl(locks(P,r.uniform(.05,.11,18),r.uniform(.04,.08,18),np.full(18,.5),m=5))
for i in range(22):                                                # short flyaways on the crown and at the sides
    s=r.choice([-1,1]); d=nrm(np.array([s*r.uniform(.15,1.),r.uniform(.25,1.1),r.uniform(-.9,.15)])); T_=nrm(np.cross(d,[s*.3,.1,1.])*-s+d*r.uniform(.1,.35)); Lh=r.uniform(5,11); u=np.linspace(0,1,K)[:,None]; p=HC+d*HR*(1+2.6/HR.mean())+T_*Lh*u*[1,-.2,1]+d*(3.0*np.sin(u*2.6))*r.uniform(.3,1.)-np.array([0,1,0])*Lh*.55*u**2; addl(locks(p[None],np.array([r.uniform(.05,.10)]),np.array([.06]),np.array([.5]),m=5))
# ---------- braids ----------
gear=Bag(); BONE=rgb(222,198,156)
def braid(path,A,rad,pitch,front,beads=3,tuft=8.,seed=1):
    k0=len(VS); path=np.asarray(path,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]; L_=d[-1]; n=int(L_*5); s=np.linspace(0,L_,n); c=np.stack([np.interp(s,d,path[:,j]) for j in range(3)],1)
    for _ in range(30): c[1:-1]=.5*c[1:-1]+.25*(c[2:]+c[:-2])
    T=nrm(np.gradient(c,axis=0)); O=nrm(c-np.array([0,0,2.])*[1,0,1]-c*[0,1,0]); O=nrm(np.array([0,0,1.])*(1 if front else -1)+.25*O); O=nrm(O-T*(O*T).sum(1,keepdims=True)); S_=np.cross(T,O); tp=(1-.22*s/L_)
    for k in range(3):
        w=s/pitch*6.283+k*2.0944; P=c+S_*(A*tp*np.sin(w))[:,None]+O*(A*.62*tp*np.sin(2*w))[:,None]; Pn=P[None]; q=locks(np.repeat(Pn,1,0),np.array([rad]),np.array([rad*.8]),np.array([.55]),front,m=12); V=q[0].reshape(n,12,3); V=P[:,None]+(V-P[:,None])/np.maximum(np.linalg.norm(V-P[:,None],axis=2).max(1),1e-3)[:,None,None]*(rad*tp*(1+.0*w))[:,None,None]; addl((V.reshape(-1,3),q[1],mix(rgb(34,24,20),rgb(82,58,46),np.full((len(q[2]),1),.5))*(.75+.5*(np.repeat(np.sin(2*w),12)*.5+.5))[:,None],q[3]*[1.6,1,1],q[4]))
    e=c[-1]; t=T[-1]; cx=min((h[1][0] for n_,h in HAIRB.items() if n_.startswith('HairF' if front else 'HairB')),key=lambda x:abs(x-c[:,0].mean()))
    def wf(v): q=np.array(v); q[:,0]=cx; q[:,1]-=16*ss(e[1]+14,e[1]+1.5,v[:,1]); return hairw(q,front)      # one chain per braid; beads and tuft hang stiffly on its last bone
    for i in range(beads): v,f=ball(e-t*(1.2+i*2.0),(1.45*rad/.8,.92,1.45*rad/.8),16,24,.8); gear.add(v,f,BONE*(1+.10*noise3(v,1.5,80+i))[:,None]*(rgb(255,255,255) if i%2==0 else rgb(214,150,110)),wf(v))
    rr=np.random.default_rng(seed); m=22; u=np.linspace(0,1,K); P=e+t*0+(t[None]*(u*tuft)[:,None])[None]*rr.uniform(.65,1.,(m,1,1))+rr.normal(0,1.15,(m,1,3))*[1,.2,1]*(np.sin(u*2.75)[None,:,None]); addh(P,rr.uniform(.25,.6,m),rr.uniform(.18,.35,m),.62+rr.normal(0,.28,m),front=front)
    for i in range(k0,len(VS)): WS[i]=wf(VS[i])
for s,nm in ((-1,'HairF0'),(1,'HairF1')):
    p=np.array(HAIRB[nm]); pp=np.r_[[p[0]+[-s*.5,4.4,-1.2]],p]; dd=np.linspace(0,1,40); q=np.stack([np.interp(dd,np.linspace(0,1,5),pp[:,j]) for j in range(3)],1)
    for _ in range(8): q[1:-1]=.5*q[1:-1]+.25*(q[2:]+q[:-2])
    q=pushout(q[None],np.full(40,1.9))[0]; q=smooth(q[None],6)[0]; braid(q,.66,.66,4.2,True,3,10.5,5+s)
for x0,yb,sd in ((-5.6,-47,21),(5.2,-43,22),(-.4,-54,23)):          # thin braids lying on the hair at the back
    ys_=np.linspace(4.,yb,40)+EYEY; o_=np.interp(ys_,[EYEY-60,EYEY-16,EYEY-6,EYEY+4],[-17.2,-16.2,-14.8,-13.6]); 
    HV=np.concatenate(MASS).reshape(-1,3)-[0,0,.6]; q=np.stack([x0+.5*np.sin(ys_*.12+sd),ys_,o_],1); zmin=[]
    for p in q: k=(np.abs(HV[:,1]-p[1])<1.6)&(np.abs(HV[:,0]-p[0])<1.6); zmin.append(np.quantile(HV[k,2],.06) if k.any() else p[2])
    q[:,2]=np.convolve(np.pad(zmin,4,'edge'),np.ones(9)/9,'valid')-.35; braid(q,.66,.62,4.0,False,2,8.,sd)
# ---------- headband: woven strip with cream diamonds ----------
bandm=mat('Girl_Band',.88,.10,[((9,9,9),.5,2),((30,3,30),.25,1)]); HBV=np.concatenate(VS); HBV=HBV[np.abs(bdist(HBV))<2.6]; hw=2.05*FS
def bandcol(U,vv,sc=1.):
    """U along (units), vv across -1..1"""
    base=mix(rgb(106,56,38),rgb(140,78,50),np.clip(.5+.5*noise3(np.stack([U*2,vv*4,0*U],-1),1.6,90),0,1)[...,None]); p=6.4*sc; f=np.abs(((U/p)%1)-.5)*2; dl=np.abs(np.abs(vv)-.74*(1-f)); C=base; C=mix(C,rgb(214,184,140),(ss(.13,.07,dl))[...,None]); C=mix(C,rgb(190,120,60),(ss(.30,.18,np.abs(vv)/.74+(f))*.8)[...,None]); C=mix(C,rgb(74,38,28),ss(.86,.92,np.abs(vv))[...,None]); return C*(1+.10*np.sin(U*14)*np.sin(vv*24))[...,None]
N_=1100; ph=np.linspace(0,2*math.pi,N_,endpoint=False); e2=np.array([1.,0,0]); e1=nrm(np.cross(e2,BN_)); e1=e1 if e1[2]>0 else -e1; ang=np.arctan2((HBV-BC)@e2,(HBV-BC)@e1); rd=np.linalg.norm((HBV-BC)-np.outer(bdist(HBV),BN_),axis=1); R0=np.array([(lambda k:np.quantile(rd[k],.96) if k.sum()>3 else np.nan)(np.abs((ang-p+math.pi)%(2*math.pi)-math.pi)<.09) for p in ph[::10]]); 
SBR=np.array([(lambda q:np.linalg.norm(q-BC) if q is not None else np.nan)(hit(BC,e1*math.cos(p)+e2*math.sin(p),30)) for p in ph[::10]]); R0=np.fmax(R0,SBR+.55); R0=np.interp(np.arange(len(R0)),np.arange(len(R0))[~np.isnan(R0)],R0[~np.isnan(R0)],period=len(R0)); 
for _ in range(10): R0=.5*R0+.25*(np.roll(R0,1)+np.roll(R0,-1))
R1=np.interp(ph,ph[::10],R0,period=2*math.pi)+.15; ring=BC+(e1*np.cos(ph)[:,None]+e2*np.sin(ph)[:,None])*R1[:,None]; sl_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ring,axis=0),axis=1))]; LT=sl_[-1]+np.linalg.norm(ring[0]-ring[-1]); sc=LT/(6.4*round(LT/6.4)); sl_=(sl_+3.2*sc); q=np.linspace(-1,1,36); Or=nrm(ring-BC); tilt=np.interp(np.abs(((ph+math.pi)%(2*math.pi))-math.pi),[0,1.2,math.pi],[-.16,-.05,.0])
V=(ring[:,None]+BN_*(q*hw)[None,:,None]+Or[:,None]*((q*hw)[None]*tilt[:,None]+.28*(1-np.abs(q)**10)[None])[...,None]).reshape(-1,3); UU,VV=np.meshgrid(sl_,q,indexing='ij'); f=grid(N_+1,36)%len(V); f=outward(V,f,BC); o=obj('Girl_Headband_0',V,f,bandcol(UU,VV,sc).reshape(-1,3),one(len(V),'Head'),bandm); m=o.modifiers.new('Thick','SOLIDIFY'); m.thickness=.4; m.offset=-1
bk=BC-e1*(R1[N_//2]+.9); v,f=ball(bk+[0,-.3,0],(1.7,2.2,1.3),22,30,.75); v=v+normals(v,f)*(.25*noise3(v,1.3,95))[:,None]; b2=Bag(); b2.add(v,f,rgb(120,66,44)*(1+.2*noise3(v,1.2,96))[:,None],one(len(v),'Head'))
for s,Lt in ((-1,21.),(1,24.)):                                 # two tails
    t=np.linspace(0,1,70); c=np.stack([bk[0]+s*(1.0+3.6*t+.8*np.sin(t*5)),bk[1]-1.-Lt*t,bk[2]-.9-1.6*np.sin(t*2.2)-.3*s*t],1); wd=hw*2*(.50+.42*ss(0,.4,t)-.10*ss(.9,1.,t)); q=np.linspace(-1,1,20); T=nrm(np.gradient(c,axis=0)); O=nrm(np.array([.25*s,0,-1.])-T*(T@np.array([.25*s,0,-1.]))[:,None]); S_=np.cross(T,O); V=(c[:,None]+S_[:,None]*(q[None]*wd[:,None]*.5)[...,None]+O[:,None]*(.35*np.sin(q*2.5+t[:,None]*7))[...,None]); V[-1,:,1]-=1.6*np.abs(((q*2.2)%1)-.5)*2; V=V.reshape(-1,3); UU,VV=np.meshgrid(t*Lt,q,indexing='ij'); f=grid(70,20); nn=normals(V,f); f=f if (nn@np.array([0,0,-1.])).sum()>0 else f[:,::-1]; o=obj(f'Girl_HeadbandTail_{(s+1)//2}',V,f,bandcol(UU,VV,.8).reshape(-1,3),hairw(V,False),bandm); m=o.modifiers.new('Thick','SOLIDIFY'); m.thickness=.3
b2.make('Girl_HeadbandKnot',bandm)
# loose strands from the parting that fall over the band and down the face
def front_z(X,Y_):
    z_=np.array([ (lambda p:p[2] if p is not None else np.nan)(hit((a_,b_,0),(0,0,1))) for a_,b_ in zip(X,Y_)]); ok=~np.isnan(z_); z_=np.interp(np.arange(len(z_)),np.arange(len(z_))[ok],z_[ok]); pb=np.arctan2(X,(z_-BC[2])); rb=np.interp(pb%(2*math.pi),ph,R1,period=2*math.pi)+.75; zb=BC[2]+np.sqrt(np.maximum(rb**2-X**2,1.)); k_=ss(3.6*FS,2.5*FS,np.abs(Y_-BC[1]-.22*(z_-BC[2]))); return np.maximum(z_+.35,z_+(zb-z_)*k_)
WP=[]; WW=[]
for s_,n,wd,pts in ((-1,7,.50,((.6,13.6),(2.9,12.6),(4.3,9.8),(6.2,6.6),(7.5,3.6),(8.2,1.4))),(1,7,.50,((.6,13.6),(2.7,12.7),(4.0,10.2),(6.3,6.8),(7.7,3.6),(9.2,.8))),(1,4,.30,((.8,13.6),(3.8,12.2),(6.4,9.0),(8.8,3.6),(10.0,-2.4),(9.7,-7.5))),(-1,4,.28,((.8,13.6),(4.0,12.2),(6.8,8.8),(9.2,3.4),(10.2,-2.),(10.6,-6.)))):
    p_=np.array(pts)*FS; q_=np.linspace(0,1,len(p_)); uu=np.linspace(0,1,K); X_,Y_=[smi(uu*10,q_*10,p_[:,j],.8) for j in (0,1)]
    for i in range(n):
        a=r.normal(0,.55,2); e=r.uniform(.72,1.); g_=(1-.75*uu)*(.4+.6*np.sin(np.clip(uu*2.,0,1)*1.57)); xx=s_*(np.interp(uu*e,uu,X_)+a[0]*g_+.18*np.sin(uu*7+i)); yy=EYEY+np.interp(uu*e,uu,Y_)+a[1]*.5*g_; zz=front_z(xx,yy); zz=np.convolve(np.pad(zz,3,'edge'),np.ones(7)/7,'valid')+.12+.25*r.random(); WP.append(np.stack([xx,yy,zz],1)); WW.append(wd*r.uniform(.5,1.2))
WP=np.array(WP); n=len(WP); addh(WP,np.array(WW),np.array(WW)*.45,.42+r.normal(0,.12,n),m=8)
obj('Girl_Hair',np.concatenate(VS),np.concatenate(FS_),np.concatenate(CS),np.concatenate(WS),hairm,rest=np.concatenate(RS)); print('hair verts',nv)
# ---------- earrings: small carved teeth ----------
for s in (-1,1):
    e=sv[earm&(x*s>0)]; p=e[e[:,1].argmin()]+[s*.5,.2,.2]; t=np.linspace(0,1,22); c=np.stack([p[0]+s*.35*np.sin(t*2),p[1]-.9-4.0*t,p[2]+1.5*t**2],1); v,f=tube(c,.80*np.sin(np.clip(t*.93+.10,0,1)*math.pi)**.6*(1-.45*t)+.03,14); gear.add(v,f,BONE*(1.02-.25*np.repeat(t,14))[:,None],one(len(v),'Head')); a=np.linspace(0,2*math.pi,24,endpoint=False); v,f=tube(np.stack([p[0]+0*a,p[1]-.2+.95*np.cos(a),p[2]+.8*np.sin(a)],1),.17,6,True); gear.add(v,f,rgb(110,78,50),one(len(v),'Head'))
gear.make('Girl_Beads',leather)
i=int(N_*.165); bpy.context.scene['lily_slot']=[float(q) for q in ring[i]+Or[i]*1.2]; bpy.context.scene['lily_dir']=[float(q) for q in Or[i]]
