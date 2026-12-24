# hunting spear: butt at the origin, point at +y (run inside girl_b_build.py)
SL=207.; bag=Bag(); woodm=mat('Girl_SpearMat',.62,.28,[((3.2,.35,3.2),.5,4),((12,1.5,12),.25,2)]); w1=lambda v:one(len(v),'Spine2'); r=np.random.default_rng(8)
y=np.linspace(0,SL-30,150); bend=lambda y:.7*np.sin(y/46); rad=1.28-.16*y/SL+.07*np.sin(y/5.5)*np.sin(y/17); v,f=tube(np.stack([bend(y),y,.4*np.sin(y/33)],1),rad,16,up=(0,.05,1)); n=noise3(v*[1,.10,1],2.2,50); bag.add(v,f,np.clip(1+.5*n,.45,1.7)[:,None]*rgb(94,62,42),w1(v)); v,f=ball((0,.1,0),(1.25,.9,1.25),12,20); bag.add(v,f,rgb(80,54,38),w1(v))
def bind(a,b,c,rr,wd,turn,seed,cross=False):
    n=int(abs(turn)*26); t=np.linspace(0,1,n); an=t*turn*6.283; yy=a+(b-a)*t; P=np.stack([bend(yy)+rr*np.cos(an),yy,.4*np.sin(yy/33)+rr*np.sin(an)],1); O=np.stack([np.cos(an),0*an,np.sin(an)],1); v,f=ribbon(P,O,wd,.32); bag.add(v,f,LE(v,c,seed),w1(v))
bind(92,118,rgb(150,122,86),1.38,2.2,11,60); bind(118,92,rgb(128,100,70),1.60,1.0,-6,61)
for a,b,k,s in ((SL-51,SL-33,8,62),(SL-34,SL-50,-7,63),(SL-46,SL-36,5,64)): bind(a,b,rgb(150,122,88),1.55+.35*(s-62),1.9,k,s)
bind(SL-58,SL-51,rgb(120,88,58),1.42,1.6,4,66)
for s,L_ in ((1,9.),(-1,6.5)): t=np.linspace(0,1,24); v,f=tube(np.stack([s*(1.7+1.6*np.sin(t*2)),SL-49-L_*t,.6+.8*t],1),.26,7); bag.add(v,f,rgb(158,128,90),w1(v))
# knapped stone point: shallow scoops struck in from both edges, sharp ridges where they meet, a chipped outline
h_=35.; pr=lambda u:np.interp(u,[0,.04,.10,.17,.24,.45,.70,.88,.96,1.],[2.0,2.3,3.6,5.3,5.2,4.5,3.1,1.55,.65,.02]); nu,nv=300,71; tipV,tipF,tipC=[],[],[]; stone=mat('Girl_Stone',.50,.42,[((1.6,1.6,1.6),.30,5)])
def cells(n,j): c=np.linspace(-.02,1.02,n+1); c[1:-1]+=r.uniform(-j,j,n-1)/n; return c
EDG={s:cells(6,.55) for s in (-1,1)}
def outline(u,s): c=EDG[s]; i=np.clip(np.searchsorted(c,u)-1,0,len(c)-2); f=(u-c[i])/(c[i+1]-c[i]); return pr(u)*(1-(.17*np.interp(u,[0,.08,.2,.9,1],[0,.4,1,1,.3]))*(1-(2*f-1)**2)*(.7+.3*np.sin(i*2.3+s)))
u=np.linspace(0,1,nu); aa=np.linspace(-1,1,nv); U_,A_=np.meshgrid(u,aa,indexing='ij'); wL,wR=outline(u,-1)[:,None],outline(u,1)[:,None]; X_=np.where(A_<0,A_*wL,A_*wR); Y_=U_*h_; TH=(1.9*np.minimum(1,pr(u)/3.4)**.8*np.interp(u,[0,.12,1],[.8,1.,.9]))[:,None]
for face in (1,-1):
    Z=np.full(U_.shape,9.); ID=np.zeros(U_.shape); k=0
    for row,(cn_,dep,cup,rise) in enumerate(((None,1.,1.15,1.),(15,.42,.9,2.6))):              # big scars, then fine retouch along the edge
        for s in (-1,1):
            c=EDG[s]+(0 if face>0 else r.uniform(-.03,.03,len(EDG[s]))) if cn_ is None else cells(cn_,.6)
            for i in range(len(c)-1):
                k+=1; mid,hl_=(c[i]+c[i+1])/2,(c[i+1]-c[i])/2; w_=np.where(s<0,wL,wR); d=np.maximum(1-A_*s,0); D_=dep*r.uniform(.70,1.35); a_=d/D_; tl=r.uniform(-.03,.14) if row==0 else r.uniform(-.02,.04); bb=(U_-mid-tl*d)/(hl_*(1+.25*a_)); q=.07+rise*.93*np.clip(a_,0,3)**.85*(1 if row==0 else .62)+cup*(.16+.30*a_)*bb**2; Zi=TH*q; m=Zi<Z; Z=np.where(m,Zi,Z); ID=np.where(m,k,ID)
    Z=np.maximum(Z,.03); v=np.stack([X_,SL-h_+Y_,face*Z],-1).reshape(-1,3); f=grid(nu,nv); f=f if face*normals(v,f)[:,2].sum()>0 else f[:,::-1]; tn=r.uniform(.70,1.18,k+1)[ID.astype(int)].ravel(); lapl=Z-(np.roll(Z,3,0)+np.roll(Z,-3,0)+np.roll(Z,3,1)+np.roll(Z,-3,1))/4; lapl[:3]=lapl[-3:]=0; lapl[:,:3]=lapl[:,-3:]=0
    c=rgb(150,150,145)*tn[:,None]*(1+.16*noise3(v,1.3,70)+.08*noise3(v,4.,72))[:,None]; c=blend(c,rgb(224,224,216),np.clip(lapl.ravel()*4,0,.42)); c=blend(c,rgb(92,88,84),np.clip(-lapl.ravel()*5,0,.35)); c=blend(c,rgb(206,204,194),.5*ss(.90,1.,np.abs(A_.ravel()))); c=blend(c,rgb(116,100,84),.35*ss(.2,.95,noise3(v,.6,71))); tipV.append(v); tipF.append(f+len(v)*(len(tipV)-1)); tipC.append(c)
def feather(px,py,pz,L_,wd,s,c,seed):
    t=np.linspace(0,1,40); a=np.linspace(-1,1,15); T,A=np.meshgrid(t,a,indexing='ij'); prf=np.sin(np.clip(T,0,1)**.7*math.pi)**.55*(1-.25*T); notch=1-.35*(np.abs(((T*5.3+np.abs(A)*.6+seed*.3)%1)-.5)<.07)*(np.abs(A)>.35); x_=px+s*(.6+2.2*np.sin(T*1.7))+A*wd*prf*notch; y_=py-L_*T-1.2*np.abs(A)*prf; z_=pz+.7*np.sin(T*2.5)+.5*A*A; v=np.stack([x_,y_,z_],-1).reshape(-1,3); st=(.5+.5*np.sin(T*70+np.abs(A)*14)); C=mix(c*.72,c,st.ravel()[:,None]); C=blend(C,rgb(70,48,34),.8*ss(.72,.92,T).ravel()); C=blend(C,rgb(236,220,190),(np.abs(A)<.08).ravel()*1.); f=grid(40,15); bag.add(np.r_[v,v-[0,0,.05]],np.r_[f,f[:,::-1]+len(v)],np.r_[C,C],w1(np.r_[v,v]))
feather(1.2,SL-52,.8,17,1.9,1,rgb(196,168,128),1); feather(-1.0,SL-53,1.0,14,1.7,-1,rgb(170,138,100),2); feather(.2,SL-54,-1.2,12,1.6,.3,rgb(206,184,148),3)
n0=bag.n; spear=bag.make('Girl_Spear',woodm); tip=obj('Girl_SpearTip',np.concatenate(tipV),np.concatenate(tipF),np.concatenate(tipC),None,stone)
for o in (spear,): o.modifiers.clear(); o.vertex_groups.clear()
tip.parent=spear
for o in (spear,):                                               # rest place: standing beside her right hand
    o.parent=arm; o.location=(-50,0,12)
bpy.context.scene['spear_len']=SL
