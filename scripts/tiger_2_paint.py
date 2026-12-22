"""Repaint the tiger texture in the reference palette + grow fur strands (numpy).
usage: python tiger_2_paint.py <workdir with tiger.npz> <base colour png> <out texture png>"""
import numpy as np,cv2,sys,os
sys.path.insert(0,os.path.dirname(__file__)); from tiger_shape import bulk,weld_normals,lengthen,shifts,HEAD,HP
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
W_,PNG,OUT=sys.argv[1:4]
d=np.load(W_+'/tiger.npz'); st=d['stand']; tri=d['tri']; tl=d['triloop']; uv=d['uv']; W=d['W'].astype(np.float64); names=list(d['names']); M=d['M']
bh=dict(zip(d['bn'],d['bh'])); rng=np.random.default_rng(7)
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
tuv=uv[tl]; cen=tuv.mean(1)                       # png row == v for this file
def box(c,u0,u1,v0,v1): return (c[:,0]>u0)&(c[:,0]<u1)&(c[:,1]>v0)&(c[:,1]<v1)
eye=box(cen,.485,.575,0,.085)
teeth=box(cen,.26,.47,0,.07)|box(cen,.24,.33,.35,.415); tongue=box(cen,.105,.235,.63,.80); claw=box(cen,.215,.305,.875,.985); gum=box(cen,.155,.215,.82,.99)
nofur=eye|teeth|tongue|claw|gum
fp=st[tri].mean(1); NOSE=np.array([-85.,6.1,99.])
print({k:int(v.sum()) for k,v in dict(eye=eye,teeth=teeth,tongue=tongue,claw=claw,gum=gum).items()})
# ---------- texture ----------
N=4096
src=cv2.imread(PNG,-1); bgr=src[...,:3]; al=src[...,3]
sm=cv2.bilateralFilter(bgr,7,28,5)
big=cv2.resize(sm,(N,N),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
lab=cv2.cvtColor(big,cv2.COLOR_BGR2LAB); L=lab[...,0]; ab=lab[...,1:]; ch=np.hypot(ab[...,0],ab[...,1])
small=cv2.resize(L,(512,512),interpolation=cv2.INTER_AREA)
hi=cv2.GaussianBlur(cv2.dilate(small,np.ones((25,25))),(0,0),9); hi=np.maximum(cv2.resize(hi,(N,N)),18)
rel=L/hi
stripe=1-ss(.36,.54,rel); white=(1-ss(17,30,ch))*(1-stripe); 
blur=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
by=slice(int(.755*N),int(.90*N)); bx=slice(int(.38*N),int(.78*N)); bm=np.zeros((N,N),np.float32); bm[by,bx]=1; bm=blur(bm,40)*ss(.55,.8,blur(stripe,45))
stripe=stripe*(1-bm); white=np.maximum(white,bm)           # dark under-belly shadow -> pale belly
w_=lambda *k:W[:,[any(q in n for q in k) for n in names]].sum(1)
v0=np.zeros_like(st)
for k_ in range(3): np.add.at(v0,tri[:,k_],np.cross(st[tri[:,1]]-st[tri[:,0]],st[tri[:,2]]-st[tri[:,0]]))
v0=nrm(v0); throat=ss(.35,.6,-v0[:,2])*ss(-78,-72,st[:,0])*(1-ss(-45,-25,st[:,0]))*(st[:,2]>60)
toe=w_('Finger0','Toe0')*ss(.35,.8,w_('Finger0','Toe0'))
def bake(a):
    r=np.zeros((N//2,N//2),np.float32); f=a[tri].mean(1)
    for i in np.where((f>.02)&~nofur)[0]: cv2.fillConvexPoly(r,np.int32(tuv[i]*N/2),float(f[i]))
    return blur(cv2.resize(r,(N,N)),14)
de0=cKDTree(st[np.unique(tri[eye])]).query(st)[0]; be=bake(1-ss(2.8,4.6,de0)); btl=bake(ss(140,144,st[:,0]))
dm=cKDTree(st[np.unique(tri[teeth|tongue|gum])]).query(st)[0]; throat=throat*ss(2.5,4.5,dm)
bt,bp=bake(throat),bake(toe); stripe=stripe*(1-bt)*(1-.7*bp); white=np.maximum(white,np.maximum(np.maximum(bt,be),.6*bp)); stripe=np.maximum(stripe,btl)
stripe=ss(.2,.8,blur(stripe,4)); white=ss(.05,.95,blur(white,30))
c=lambda r,g,b:np.array([b,g,r],np.float32)/255
det=np.clip(rel/np.maximum(blur(rel,40),.05),.75,1.25)[...,None]
org=c(226,134,62)*(1-.35*(1-ss(.5,.95,rel))[...,None])
pal=org*(1-white[...,None])+c(240,234,224)*white[...,None]
pal=pal*(.55+.45*det); pal=pal*(1-stripe[...,None])+c(34,23,20)*stripe[...,None]
def kuwahara(im,r):                                   # flat brush-like patches with crisp edges
    k=r+1; ker=np.ones((k,k),np.float32)/(k*k); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); best=None
    for ax,ay in ((0,0),(k-1,0),(0,k-1),(k-1,k-1)):
        f=lambda a:cv2.filter2D(a,-1,ker,anchor=(ax,ay),borderType=cv2.BORDER_REFLECT)
        m=f(im); v=f(g*g)-f(g)**2
        if best is None: best,bv=m,v
        else: q=v<bv; best=np.where(q[...,None],m,best); bv=np.minimum(v,bv)
    return best
pal=kuwahara(pal.astype(np.float32),9)
# keep eyes/mouth/nose/whiskers from the original, a little richer
keep=np.zeros((N,N),np.uint8)
for m in (eye,teeth,tongue,claw,gum):
    for t in tuv[m]: cv2.fillConvexPoly(keep,np.int32(t*N),255)
cv2.ellipse(keep,(int(.337*N),int(.282*N)),(int(.03*N),int(.022*N)),20,0,360,255,-1)      # nose leather
cv2.ellipse(keep,(int(.205*N),int(.36*N)),(int(.05*N),int(.03*N)),35,0,360,0,-1)
# ---- face markings taken from the reference painting, warped onto the face by landmarks ----
ref=cv2.imread(os.path.join(os.path.dirname(__file__),'../assets/reference/reference.png'))[280:510,405:625]
ref=cv2.resize(ref,None,fx=4.4,fy=4.4,interpolation=cv2.INTER_CUBIC); ref=cv2.bilateralFilter(ref,9,30,7).astype(np.float32)/255
cv2.ellipse(ref,(568,447),(33,23),-8,0,360,(.07,.08,.10),-1)
LM=np.array([ # model x,y (front view, 60cm = 1000px)   reference x,y
[638,528,568,447],[500,765,425,682],[500,808,425,742],[580,748,497,672],[500,850,425,772],[592,852,535,785],
[500,510,427,420],[500,630,425,550],[500,400,430,300],[500,235,440,160],[500,150,445,95],[625,405,545,255],[690,440,640,320],[700,300,690,190],
[715,420,672,320],[790,470,800,420],[818,540,872,480],[775,650,790,610],[670,725,615,640],[660,790,600,710],[715,820,720,720],[600,320,535,190],
[800,170,826,66],[705,215,650,118],[795,365,822,196]],float)
wrp=RBFInterpolator(LM[:,:2],LM[:,2:],kernel='thin_plate_spline',smoothing=2)
th=np.radians(15); c0=np.array([-60,6.1,102]); fx=500+np.abs(st[:,1]-6.1)*1000/60; fy=500-(st-c0)@np.array([np.sin(th),0,np.cos(th)])*1000/60
ruv=np.full((len(st),2),-1.); hv=w_('Head','Bone0','Ponytail')>.3; ruv[hv]=wrp(np.c_[fx,fy][hv])
fac=v0@np.array([-np.cos(th),0,np.sin(th)]); fw=ss(.12,.42,fac)*ss(.5,.9,w_('Head','Bone0','Ponytail'))*(1-ss(800,850,fy))*(1-ss(668,700,fx)*(1-ss(395,430,fy))*(1-ss(.3,.7,w_('Ponytail'))))
H=N//2; mp=np.zeros((H,H,2),np.float32); mw_=np.zeros((H,H),np.float32)
for i in np.where((fw[tri].max(1)>.01)&~nofur&hv[tri].all(1))[0]:
    q=tuv[i]*H; x0,y0=np.maximum(q.min(0).astype(int)-2,0); x1,y1=np.minimum(q.max(0).astype(int)+3,H)
    if x1<=x0 or y1<=y0: continue
    X,Y=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5); A_=np.array([[*q[0],1],[*q[1],1],[*q[2],1]]).T
    if abs(np.linalg.det(A_))<1e-6: continue
    b_=np.einsum('ij,jyx->yxi',np.linalg.inv(A_),np.stack([X,Y,np.ones_like(X)])); ins=b_.min(-1); pad=2.5/max(np.sqrt(abs(np.linalg.det(A_))),1); ok_=(ins>=-pad)&((mw_[y0:y1,x0:x1]==0)|(ins>=0))
    mp[y0:y1,x0:x1][ok_]=(b_@ruv[tri[i]])[ok_]; mw_[y0:y1,x0:x1][ok_]=np.maximum((b_@fw[tri[i]])[ok_],1e-4)
fc=cv2.remap(ref,cv2.resize(mp[...,0],(N,N)),cv2.resize(mp[...,1],(N,N)),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
hsv=cv2.cvtColor(np.clip(fc,0,1),cv2.COLOR_BGR2HSV); green=((hsv[...,0]>65)&(hsv[...,0]<170)&(hsv[...,1]>.12)).astype(np.float32)
fc=np.clip((fc-.06)*1.13+.03,0,1); fL=fc.max(2); sat=(fL-fc.min(2))/np.maximum(fL,.05); wt=((1-ss(.16,.34,sat))*ss(.34,.52,fL))[...,None]; og=(ss(.35,.6,sat)*ss(.3,.45,fL))[...,None]
fc=fc*(1-.75*wt)+c(238,232,222)*(.75*wt)*(.86+.14*np.clip(fL/.8,0,1))[...,None]; fc=fc*(1-.45*og)+c(226,134,62)*(.45*og)*np.clip(.55+.6*fL,0,1.1)[...,None]; dk=(1-ss(.20,.42,fL))[...,None]; fc=fc*(1-dk)+c(34,23,20)*dk
pal2=kuwahara(fc.astype(np.float32),5); fm=blur(cv2.resize(mw_,(N,N)),7)*(1-blur(green,5)); pal=pal*(1-fm[...,None])+pal2*fm[...,None]
keep[int(.24*N):int(.33*N),int(.29*N):int(.38*N)]=0                            # nose now comes from the painting too
k=blur(keep/255.,8)[...,None]; orig=np.clip(big*1.25,0,1); e_=(slice(0,int(.085*N)),slice(int(.485*N),int(.575*N))); orig[e_]=np.clip(big[e_]*1.6,0,1)
out=pal*(1-k)+orig*k
solid=np.ones((N,N),np.uint8)*255
cv2.imwrite(OUT,np.flipud(np.dstack([np.clip(out,0,1)*255,solid]).astype(np.uint8)))
tex=out
# ---------- fields on the skin (standing pose) ----------
key=np.round(st,3); _,wid=np.unique(key,axis=0,return_inverse=True); wid=wid.ravel(); nw=wid.max()+1
skin=np.ones(len(tri),bool); fn=np.cross(st[tri[:,1]]-st[tri[:,0]],st[tri[:,2]]-st[tri[:,0]]); area=np.linalg.norm(fn,axis=1)/2
vn=np.zeros((nw,3)); 
for k_ in range(3): np.add.at(vn,wid[tri[skin,k_]],fn[skin])
vn=nrm(vn)[wid]
print('normals outward?',(np.einsum('ij,ij->i',vn,st-[30,6.1,85])>0).mean())
B=lambda s:bh[next(k for k in bh if s in k)]
dirs=np.zeros((len(names),3)); D=lambda a,b:nrm((B(b)-B(a))[None])[0]
chain={'L Clavicle':None,'R Clavicle':None}
for i,n in enumerate(names):
    v=np.array([1,0,-.35])
    for s in 'LR':
        for a,b in ((f'{s} UpperArm',f'{s} Forearm'),(f'{s} Forearm',f'{s} Hand'),(f'{s} Hand',f'{s} Finger0_'),(f'{s} Thigh',f'{s} Calf'),(f'{s} Calf',f'{s} HorseLink'),(f'{s} HorseLink',f'{s} Foot'),(f'{s} Foot',f'{s} Toe0_')):
            if a in n: v=D(a,b)+np.array([.25,0,0])
        if f'{s} Clavicle' in n: v=np.array([.7,0,-.8])
        if f'{s} Finger0' in n or f'{s} Toe0' in n: v=np.array([-1,0,-.4])
    if 'Ponytail1' in n: v=D('Ponytail1_','Ponytail1Nub')
    if 'Ponytail2' in n: v=D('Ponytail2_','Ponytail2Nub')
    for a,b in (('Tail_','Tail1'),('Tail1','Tail2'),('Tail2','Tail3')):
        if 'Bip01 '+a in n: v=D('Bip01 '+a,'Bip01 '+b)
    if 'Tail3' in n or 'TailNub' in n: v=D('Bip01 Tail2','Bip01 Tail3')
    dirs[i]=nrm(v[None])[0]
W/=W.sum(1,keepdims=True)
isH=np.array([any(s in n for s in('Head','Bone0')) for n in names]); isJ=np.array([any(s in n for s in('Bone03','Bone04','Bone05')) for n in names])
isE=np.array(['Ponytail' in n for n in names]); isT=np.array(['Tail' in n and 'Pony' not in n for n in names]); isP=np.array([any(s in n for s in('Finger0','Toe0','Hand','Foot')) for n in names]); isLg=np.array([any(s in n for s in('Forearm','Calf','HorseLink')) for n in names])
wH,wJ,wE,wT,wP,wL=[W[:,m].sum(1) for m in (isH,isJ,isE,isT,isP,isLg)]
rad=nrm(st-NOSE); flow=W@dirs*(1-wH[:,None])+rad*wH[:,None]+wJ[:,None]*np.array([.3,0,-.5])
ed=np.concatenate([tri[skin][:,[0,1]],tri[skin][:,[1,2]],tri[skin][:,[2,0]]]); ed=wid[ed]
F=np.zeros((nw,3)); cnt=np.bincount(wid,minlength=nw); np.add.at(F,wid,flow); F/=cnt[:,None]; deg=np.maximum(np.bincount(ed.ravel(),minlength=nw),1)[:,None]
for _ in range(12):
    G=np.zeros_like(F); np.add.at(G,ed[:,0],F[ed[:,1]]); np.add.at(G,ed[:,1],F[ed[:,0]]); F=.4*F+.6*G/deg
flow=F[wid]; flow=nrm(flow-(flow*vn).sum(1,keepdims=True)*vn)
dc=cKDTree(d['tuft']).query(st)[0]
eyv=np.unique(tri[eye]); print('eye bbox',st[eyv].min(0),st[eyv].max(0)); de=cKDTree(st[eyv]).query(st)[0]
dn=np.linalg.norm(st-NOSE,axis=1); lat=np.abs(st[:,1]-6.1)
ruff=(1-ss(1.5,7,dc))*ss(18,28,dn)*(1-wE)*(1-ss(100,109,st[:,2]))*ss(.2,.6,wH+W[:,[i for i,n in enumerate(names) if 'Neck' in n]].sum(1))
ln=np.full(len(st),2.8); ln+=1.6*ss(.3,.9,-vn[:,2])*(1-wL)*(1-wP)
ln=ln*(1-wL)+1.9*wL; ln=ln*(1-wP)+1.3*wP; ln=ln*(1-wT)+2.6*wT; de_=cKDTree(st[wE>.5]).query(st)[0]; earn=(1-ss(2,8,de_))*(1-wE); ln=ln*(1-wE)+1.0*wE
face=.4+1.3*ss(8,30,dn); ln=ln*(1-wH)+face*wH; ln*=.15+.85*ss(1.2,5,de)
chin=wJ*ss(.0,.7,-vn[:,2]); ln+=2.0*chin; ln*=1-.5*earn; ln=ln*(1-ruff)+8.5*ruff
lift=.20+.20*ruff+.12*chin
sn,tone=bulk(st,tri,W,names,bh); s0=sn; sn=sn+lengthen(st,W,names,d['bn'],d['bh'],d['par'])
srest=shifts(d['rh'],d['par'],list(d['bn'])); spose=shifts(d['bh'],d['par'],list(d['bn'])); bi=[list(d['bn']).index(n_) for n_ in names]
Ta,Tb=[np.tile(np.eye(4),(len(names),1,1)) for _ in 'ab']; Ta[:,:3,3]=spose[bi]; Tb[:,:3,3]=-srest[bi]; M=Ta@M@Tb
tl_=W[:,isT].sum(1)>.5; print('nose-rump length %.0f -> %.0f cm'%(np.ptp(s0[~tl_,0]),np.ptp(sn[~tl_,0])),'| tail tip offset %.0f -> %.0f'%tuple(np.linalg.norm(q_[tl_]-bh[next(k_ for k_ in bh if 'Bip01 Tail_' in k_)],axis=1).max() for q_ in (s0,sn)))
vn2,_=weld_normals(sn,tri); fl2=nrm(flow-(flow*vn2).sum(1,keepdims=True)*vn2)
# ---------- strands ----------
NS=int(sys.argv[4]) if len(sys.argv)>4 else 205000
dens=area*(~nofur)*(fp[:,0]>-1e9); fh=wH[tri].mean(1); fr=ruff[tri].mean(1); dens=dens*(1+2.2*fh+2.5*fr)
fi=rng.choice(len(tri),NS,p=dens/dens.sum()); b=rng.random((NS,2)); q=b.sum(1)>1; b[q]=1-b[q]; b=np.c_[1-b.sum(1),b]
I=lambda a:np.einsum('ij,ij...->i...',b,a[tri[fi]])
P0=I(st); P=I(sn); n=nrm(I(vn2)); f=nrm(I(fl2)); L_=I(ln)*rng.uniform(.7,1.25,NS); lf=I(lift)*rng.uniform(.5,1.5,NS); rf=I(ruff); hd=I(wH); suv=np.einsum('ij,ijk->ik',b,tuv[fi])
ok=np.linalg.norm(P0-NOSE,axis=1)>3.6
T=lambda u:tex[np.clip((u[:,1]*N).astype(int),0,N-1),np.clip((u[:,0]*N).astype(int),0,N-1)]
col=T(suv)[:,::-1].copy()
s=nrm(np.cross(n,f)); f=nrm(f+s*rng.normal(0,.13,(NS,1)))
dirv=nrm(f*np.cos(lf)[:,None]+n*np.sin(lf)[:,None])
# tufts: neighbouring tips lean together like a brush stroke
gi=rng.choice(NS,NS//14,replace=False); near=cKDTree(P[gi]).query(P)[1]; g=gi[near]
ts=np.array([0,.4,.75,1.]); wd=np.array([1,.95,.6,0]); w0=(.26+.10*rf-.12*hd*(1-rf))*rng.uniform(.7,1.3,NS)
tw=rng.normal(0,.45,NS); s=nrm(np.cross(n,dirv)); side=s*np.cos(tw)[:,None]+n*np.sin(tw)[:,None]
pts=[]
for t in ts:
    x=P+dirv*(L_*t)[:,None]+np.array([0,0,-1])*(L_*(.06+.20*rf)*t*t)[:,None]
    gx=P[g]+dirv[g]*(L_*t)[:,None]; x+=(gx-x)*((.45+.3*rf)*t*t)[:,None]*(col[:,0]-col[g][:,0]<.35)[:,None]
    x+=n*(.12-.10*t)[...] if False else n*.05; pts.append(x)
V=[]
for j in range(3): V+= [pts[j]-side*(w0*wd[j]/2)[:,None],pts[j]+side*(w0*wd[j]/2)[:,None]]
V=np.stack(V+[pts[3]],1)[ok]                      # n,7,3
# skin weights (top 4) and back to the model's bind space
w=I(W)[ok]; ix=np.argsort(-w,1)[:,:4]; ww=np.take_along_axis(w,ix,1); ww/=ww.sum(1,keepdims=True)
Mb=np.einsum('nk,nkij->nij',ww,M[ix]); Mi=np.linalg.inv(Mb)
raw=np.einsum('nij,nvj->nvi',Mi[:,:3,:3],V)+Mi[:,None,:3,3]; rn=nrm(np.einsum('nij,nj->ni',Mi[:,:3,:3],n[ok]))
tr_=cKDTree(P); cv=[]
for j,t in enumerate(ts):
    cj=col[tr_.query(pts[j]-n*.3,workers=-1)[1]] if j else col
    org_=((cj[:,0]-cj[:,2])>.25)&(rf>.25); cv.append(np.where(org_[:,None],col,cj))   # ruff tips never pick up neck orange
col=np.stack([cv[0],cv[0],cv[1],cv[1],cv[2],cv[2],cv[3]],1)
col=col*(1+I(tone))[:,None,None]
jit=rng.normal(1,.07,(NS,1,1)); warm=rng.normal(0,.02,(NS,1)); col=col*jit; col[...,0]+=warm; col[...,2]-=warm
np.savez(W_+'/fur.npz',v=raw.astype(np.float32),n=rn.astype(np.float32),ix=ix,w=ww.astype(np.float32),col=np.clip(col[ok],0,1).astype(np.float32),names=np.array(names),_=0)
Mv=np.einsum('vb,bij->vij',W,M); Mv=np.linalg.inv(Mv); rb=np.einsum('vij,vj->vi',Mv[:,:3,:3],sn)+Mv[:,:3,3]; rbn=nrm(np.einsum('vij,vj->vi',Mv[:,:3,:3],vn2))
np.savez(W_+'/shape.npz',sn=sn,srest=srest,bn=d['bn'],co=rb,n=rbn,mw=d['wh_mw'],HEAD=HEAD,HP=HP); print('size cm before',np.ptp(st,axis=0).round(),'after',np.ptp(sn,axis=0).round(),'x scale')
print('strands',ok.sum(),'ruff strands',(rf[ok]>.5).sum())

