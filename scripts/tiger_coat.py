"""Coat and fur for the painting's tiger. usage: python tiger_coat.py <workdir with tiger.npz> <base colour png> <out coat png> [texture size] [strands]
Left and right side get their own half of the picture, so the face does not have to be mirrored. The face markings are read off the painting through its own camera."""
import numpy as np,cv2,sys,os,hashlib
H_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H_)
from tiger_pose import *; from tiger_form import form,smooth_field,melt; from tiger_stalk import pose; import shot_cam as C; from tiger_shape import weld_normals,ss,shifts
from scipy.interpolate import RBFInterpolator; from scipy.spatial import cKDTree
WK,PNG,OUT=sys.argv[1:4]; N=int(sys.argv[4]) if len(sys.argv)>4 else 2048; NS=int(sys.argv[5]) if len(sys.argv)>5 else 300000
r=Rig(WK); d=r.d; st=d['stand']; tri=d['tri']; tuv=d['uv'][d['triloop']]; names=r.gn; W=r.W; sn,tone=form(d); PT=r.PT; sn=melt(sn,st,np.r_[tri,PT],PT); rng=np.random.default_rng(7); w_=lambda *k:W[:,[any(q in n for q in k) for n in names]].sum(1)
blur=lambda a,s:cv2.GaussianBlur(np.asarray(a,np.float32),(0,0),s*N/4096); c=lambda R,G,B:np.array([B,G,R],np.float32)/255
cen=tuv.mean(1); box=lambda u0,u1,v0,v1:(cen[:,0]>u0)&(cen[:,0]<u1)&(cen[:,1]>v0)&(cen[:,1]<v1)
eye=box(.485,.575,0,.085); teeth=box(.26,.47,0,.07)|box(.24,.33,.35,.415); tongue=box(.105,.235,.63,.80); claw=box(.215,.305,.875,.985); gum=box(.155,.215,.82,.99); nofur=eye|teeth|tongue|claw|gum
side=(st[tri].mean(1)[:,1]>MID).astype(int)                                   # 0 = its left half, 1 = its right half
n_st,_=weld_normals(sn,tri)
def bake(A,mask=None,grow=2.5):
    """per-corner-smooth values from vertices to both texture halves: (2,N,N,k)"""
    A=np.asarray(A,np.float32); A=A[:,None] if A.ndim==1 else A; k=A.shape[1]; key=hashlib.md5(A.tobytes()+(b"" if mask is None else mask.tobytes())+str((N,grow)).encode()).hexdigest()[:16]; fn=f"{WK}/bake_{key}.npy"
    if os.path.exists(fn): return np.load(fn)
    o=np.zeros((2,N,N,k),np.float32); f=np.zeros((2,N,N),np.uint8)
    for i in (range(len(tri)) if mask is None else np.where(mask)[0]):
        q=tuv[i]*N; x0,y0=np.maximum(q.min(0).astype(int)-3,0); x1,y1=np.minimum(q.max(0).astype(int)+4,N)
        if x1<=x0 or y1<=y0: continue
        a,b,c_=q; D=(b[0]-a[0])*(c_[1]-a[1])-(c_[0]-a[0])*(b[1]-a[1])
        if abs(D)<1e-7: continue
        X,Y=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5); u=((X-a[0])*(c_[1]-a[1])-(c_[0]-a[0])*(Y-a[1]))/D; v=((b[0]-a[0])*(Y-a[1])-(X-a[0])*(b[1]-a[1]))/D; w=1-u-v; m=np.minimum(np.minimum(u,v),w); s=side[i]; F=f[s,y0:y1,x0:x1]; pad=grow/max(np.sqrt(abs(D)),1); inn=m>=0; ok=inn|((m>-pad)&(F==0))
        o[s,y0:y1,x0:x1][ok]=(np.stack([w,u,v],-1)@A[tri[i]])[ok]; F[inn]=1
    np.save(fn,o); return o
# ---------- classes from the model's own texture: stripe, white ----------
src=cv2.imread(PNG,-1); sm=cv2.bilateralFilter(src[...,:3],7,28,5); big=cv2.resize(sm,(N,N),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255; lab=cv2.cvtColor(big,cv2.COLOR_BGR2LAB); L=lab[...,0]; ch=np.hypot(lab[...,1],lab[...,2])
small=cv2.resize(L,(512,512),interpolation=cv2.INTER_AREA); hi=np.maximum(cv2.resize(cv2.GaussianBlur(cv2.dilate(small,np.ones((25,25))),(0,0),9),(N,N)),18); rel=L/hi; stripe=1-ss(.38,.56,rel); white=(1-ss(17,30,ch))*(1-stripe)
by=slice(int(.755*N),int(.90*N)); bx=slice(int(.38*N),int(.78*N)); bm=np.zeros((N,N),np.float32); bm[by,bx]=1; bm=blur(bm,40)*ss(.55,.8,blur(stripe,45)); stripe=stripe*(1-bm); white=np.maximum(white,bm)
stripe=ss(.30,.70,blur(stripe,7)); white=ss(.10,.90,blur(white,34)); stripe,white=[np.stack([a,a]) for a in (stripe,white)]
# ---------- fields ----------
v0=n_st; tl=w_('Bip01 Tail','TailNub'); hd=w_('Head','Bone0'); ear=w_('Ponytail'); legF,legH=w_('Forearm','Hand','Finger'),w_('Calf','HorseLink','Foot','Toe'); X,Y,Z=st.T; U=np.abs(Y-MID)
pawv=ss(.35,.8,w_('Finger0','Toe0','Hand','Foot')); back=ss(-.2,.95,v0[:,2]); under=ss(.25,.85,-v0[:,2])
# along the tail, 0 at the base .. 1 at the tip
P=np.array([r.H(k) for k in ('Tail','Tail1','Tail2','Tail3')]); tv=w_('Tail3','TailNub')>.6; tip=sn[tv][np.argmax((sn[tv]-P[3])@(P[3]-P[2]))]; P=np.r_[P,tip[None]]; sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; best=np.full(len(sn),1e9); ta=np.zeros(len(sn))
for i in range(4): a,b=P[i],P[i+1]; t=np.clip((sn-a)@(b-a)/((b-a)@(b-a)),0,1); e=np.linalg.norm(sn-a-t[:,None]*(b-a),axis=1); m=e<best; best=np.where(m,e,best); ta=np.where(m,sl[i]+t*(sl[i+1]-sl[i]),ta)
ta=smooth_field(ta[:,None]*[1,0,0],st,tri,np.zeros(len(st)),10)[:,0]
Fd=bake(np.c_[back,under,tl,ta,legF,legH,X,Y,Z,hd,ear,tone,pawv]); back,under,tl_,ta_,lF,lH,bX,bY,bZ,bh_,be_,to_,pw_=[Fd[...,i] for i in range(13)]
nz=lambda f,s:sum(np.sin(bX*f*a+bY*f*b+bZ*f*c_+p)*k for a,b,c_,p,k in np.random.default_rng(s).normal(0,1,(9,5)))/3.
warm=.5+.5*np.tanh(1.2*nz(.10,3))
stripe=stripe*(1-ss(.15,.6,pw_)); white=np.maximum(white,ss(.2,.9,pw_)*ss(12,5,bZ)*.85)
hau=ss(.35,.7,w_('Thigh','HorseLink','Calf'))*ss(4,10,U)*ss(.1,.5,np.sign(sn[:,1]-MID)*n_st[:,1]); crs=((q0:=C.project((pose(r),r.skin(sn))[1]@C.tiger_matrix()[:3,:3].T+C.tiger_matrix()[:3,3]))[:,0]>372)*(q0[:,0]<424)*(q0[:,1]>372)*(q0[:,1]<476)*(sn[:,1]>MID)*(w_('UpperArm','Clavicle','Forearm')>.25)
hau,crs=[ (lambda a:a[...,0])(bake(smooth_field(np.asarray(a,float)[:,None]*[1,0,0],st,tri,np.zeros(len(st)),4)[:,0])) for a in (hau,crs)]; white=white*(1-np.clip(.9*hau+2.*crs,0,1))
# ---------- body colour ----------
o1,o2,o3=c(180,114,64),c(204,140,86),c(214,168,124)                        # back, side, low side
orange=o2*(1-back[...,None]*.75)+o1*back[...,None]*.75; lo=(np.clip(ss(88,52,bZ)*(1-back),0,1)*(1-.7*lF))[...,None]*.45; orange=orange*(1-lo)+o3*lo; orange=orange*(.95+.09*warm[...,None])
orange=orange*(1+.09*lF*ss(75,30,bZ))[...,None]
cream,wht=c(224,196,160),c(250,246,238); rim=(ss(.02,.35,white)*(1-ss(.45,.9,white)))[...,None]*.55; orange=orange*(1-rim)+cream*rim
# tail: clean rings, dark tip
T_=sl[-1]; wob=1.6*nz(.16,8); q=ta_+wob; per=10.8+q*.012; ph=np.mod(q,per)/per; ring=ss(.50,.60,ph)*ss(1.0,.92,ph)*ss(9,15,q); tipd=ss(T_-15,T_-12.5,q); tm=ss(.35,.65,tl_)*ss(3,10,ta_)
stripe=stripe*(1-tm)+np.maximum(ring,tipd)*tm; tw=np.clip(.25+.75*ss(T_*.45,T_*.8,q)+.5*under,0,1); white=white*(1-tm)+tw*tm*.8
# a few broken bars on the forelegs, outside and inside
bar=lF*(1-ss(.2,.6,pw_)); u1=bZ+3.2*np.sin(bX*.31+1.)+1.8*np.sin(bY*.55+bX*.2); b1=ss(.80,.93,np.sin(u1*.62)+.10*nz(.35,14)); gate=ss(-.1,.5,np.sin(bX*.23+bY*.30+bZ*.11+2.)+.4*nz(.09,15)); stripe=np.maximum(stripe,bar*b1*gate*.34*ss(4,9,np.abs(bY-MID))); inw=bake(-np.sign(sn[:,1]-MID)*n_st[:,1])[...,0]; inn_=np.maximum(ss(9,3,np.abs(bY-MID)),ss(.30,.72,inw))*bar; white=np.maximum(white,inn_*.85)
chs=ss(-24,-34,bX)*ss(92,82,bZ)*(1-ss(.2,.6,bh_))*(1-ss(.3,.7,lF)); white=np.maximum(white,chs); stripe=stripe*(1-.25*chs)
# stripes a touch thinner on the shoulder and foreleg, like the painting
ink=c(30,21,19); pal=orange*(1-white[...,None])+wht*white[...,None]
ink2=c(24,17,17)
# ---------- face: the painting seen through its own camera ----------
pose(r); pv=r.skin(sn); TM=C.tiger_matrix(); wv=pv@TM[:3,:3].T+TM[:3,3]; q=C.project(wv); nv,_=weld_normals(wv,tri); vd=C.CAM-wv; vd/=np.linalg.norm(vd,axis=1,keepdims=True); fac=(nv*vd).sum(1)
LM=np.array([[470,385,472,383],[536,382,532,384],[478,391,479,395],[526,390,527,394],[461,381,459,379],[546,380,549,379],[481,436,483,436],[519,435,518,436],[500,447,500,450],[500,434,500,434],[500,456,500,458],[475,455,477,456],[526,455,524,457],[462,442,463,441],[540,440,540,441],[503,500,502,499],[503,488,502,482],[484,480,484,480],[524,480,520,480],
    [433,400,433,400],[597,390,594,395],[440,430,440,428],[588,430,586,428],[450,350,452,345],[572,348,566,343],[503,320,504,316],[500,400,500,402],[500,360,503,360],[470,320,474,318],[540,320,538,318]],float)
for sg,pts in ((1,((429,295),(470,308),(438,331),(449,315))),(-1,((593,293),(553,310),(591,323),(575,311)))):
    e_=np.where((ear>.5)&(np.sign(sn[:,1]-MID)==sg))[0]; u_=np.abs(sn[e_,1]-MID); t_=e_[sn[e_,2].argmax()]; lowz=sn[e_,2]<np.quantile(sn[e_,2],.3); i_=e_[np.where(lowz,u_,1e9).argmin()]; o_=e_[np.where(lowz,u_,-1).argmax()]; LM=np.r_[LM,[[*q[t_,:2],*pts[0]],[*q[i_,:2],*pts[1]],[*q[o_,:2],*pts[2]],[*q[e_,:2].mean(0),*pts[3]]]]
wrp=RBFInterpolator(LM[:,:2],LM[:,2:],kernel='thin_plate_spline',smoothing=3)
ruvv=np.full((len(sn),2),-1.); near=np.ones(len(sn),bool); ruvv[near]=wrp(q[near,:2]); EB=np.zeros((len(sn),3))
for sg,row in ((1,LM[-8:-4]),(-1,LM[-4:])):
    M_=np.linalg.solve(np.c_[row[:3,:2],np.ones(3)],row[:3,2:]); ei=(ear>.05)&(np.sign(sn[:,1]-MID)==sg); EB[ei]=np.c_[q[ei,:2],np.ones(ei.sum())]@np.linalg.inv(np.c_[row[:3,:2],np.ones(3)]); e_=ss(.25,.6,ear)*(np.sign(sn[:,1]-MID)==sg); ruvv=ruvv*(1-e_[:,None])+(np.c_[q[:,:2],np.ones(len(q))]@M_)*e_[:,None]
# the ruff: hair rooted on the sides of the head shows what the painting has further out
cx,cy=503,400; rv=ruvv-[cx,cy]; rr=np.maximum(np.linalg.norm(rv,axis=1),1); beh=np.clip(-(sn[:,0]+93.5)*-1-9,0,16); push=ss(.34,-.15,fac)*np.clip(beh/9,0,1)*24; ruvv=np.where(near[:,None],ruvv+rv/rr[:,None]*push[:,None],ruvv)
fw=ss(.10,.34,fac)*np.maximum(ss(.5,.9,hd)*(1-ear),ss(.3,.7,ear)*ss(-.05,.10,fac)*np.sign(ear)); sidew=ss(.5,.9,hd)*(1-ear)*ss(-60,-72,sn[:,0])*ss(135,118,sn[:,2])
hump=ss(.12,.34,fac)*(1-ss(.05,.4,hd+ear))*(w_('Neck','Clavicle','Spine2','Spine1')>.3)*ss(336,322,q[:,1])*ss(272,283,q[:,1])*ss(438,456,q[:,0])*ss(598,578,q[:,0])
chest=ss(.15,.4,fac)*(1-ss(.05,.4,hd+ear))*ss(440,470,q[:,1])*ss(545,520,q[:,1])*ss(440,462,q[:,0])*ss(612,596,q[:,0])*(1-ss(.3,.7,w_('Forearm','Hand','Finger0','Thigh','Calf','Spine_02')))*0
hump=smooth_field(hump[:,None]*[1,0,0],st,tri,np.zeros(len(st)),4)[:,0]; fw=np.maximum(fw,hump)
ref=cv2.imread(os.path.join(H_,'../assets/reference/reference.png')); x0,y0,x1,y1=395,255,650,560; crop=ref[y0:y1,x0:x1]; SC=8
bigr=cv2.resize(crop,None,fx=SC,fy=SC,interpolation=cv2.INTER_CUBIC); bigr=cv2.bilateralFilter(bigr,15,26,9); bigr=cv2.GaussianBlur(bigr,(0,0),2.2).astype(np.float32)/255
hs=cv2.cvtColor(bigr,cv2.COLOR_BGR2HSV); V=bigr.max(2); lum=bigr@np.array([.11,.59,.30],np.float32); loc=np.maximum(cv2.GaussianBlur(cv2.dilate(cv2.resize(lum,None,fx=.125,fy=.125),np.ones((31,31))),(0,0),12),.35); loc=cv2.resize(loc,(lum.shape[1],lum.shape[0]))
sa=hs[...,1]; ln_=np.log(np.maximum(lum,.02)); bg=cv2.resize(cv2.GaussianBlur(cv2.resize(ln_,None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA),(0,0),9),(lum.shape[1],lum.shape[0])); dk=np.maximum(1-ss(.135,.215,lum),(1-ss(.25,.40,lum))*(1-ss(-.56,-.30,ln_-bg))); bl_=cv2.GaussianBlur(lum,(0,0),3.4*SC); dkf=.9*ss(.07,.24,bl_-lum)*ss(.42,.62,bl_); dk=np.maximum(dk,dkf); whm=(1-ss(.26,.42,sa))*(1-dk); yy_=(y0+np.arange(lum.shape[0])/SC)[:,None]; whm=(whm*(1-.72*ss(336,328,yy_))).astype(np.float32); org=bigr/np.maximum(V[...,None],.05); shade=np.clip(lum/.52,.62,1.12)[...,None]
fo=c(132,86,50)*shade; fo=fo*.7+.3*np.clip(bigr*1.05,0,1); fwht=c(255,241,228)*(1-(.12+.11*ss(500,514,x0+np.arange(lum.shape[1])/SC))*ss(386,374,yy_)*(np.abs(x0+np.arange(lum.shape[1])/SC-504)<58))[...,None]*np.clip(.97*(V/np.maximum(cv2.GaussianBlur(V,(0,0),7*SC),.3))**.9,.62,1.02)[...,None]; fcol=fo*(1-whm[...,None])+fwht*whm[...,None]; fcol=fcol*(1-dk[...,None])+c(24,17,17)*dk[...,None]
pk=np.zeros(lum.shape,np.float32); poly=np.array([[482,435],[491,432.5],[500,434.5],[509,432.5],[518.5,435],[514,441],[506,445],[501,449.5],[496,445],[487,441]]); cv2.fillPoly(pk,[np.int32((poly-[x0,y0])*SC)],1.); pk=cv2.GaussianBlur(pk,(0,0),5)[...,None]; nose=np.clip(bigr*1.18+.05,0,1)*c(255,226,228)*.45+c(238,146,140)*.55*np.clip(lum/.40,.30,1.3)[...,None]; fcol=fcol*(1-pk)+nose*pk          # pink nose leather
lip=np.zeros(lum.shape,np.float32); poly=np.array([[477,458],[486,460.5],[497,458.5],[503,458.5],[515,460],[526,457],[533,463],[530,479],[517,485],[500,486.5],[484,485],[476,474]]); cv2.fillPoly(lip,[np.int32((poly-[x0,y0])*SC)],1.); lip=cv2.GaussianBlur(lip,(0,0),6); fcol=fcol*(1-lip[...,None])+c(26,18,18)*lip[...,None]; dk=np.maximum(dk,lip)
A=bake(np.c_[ruvv,fw,sidew],mask=near[tri].all(1)&~nofur); mx,my=(A[...,0]-x0)*SC,(A[...,1]-y0)*SC; fmask=np.stack([blur(A[s,...,2],10) for s in (0,1)]); smask=np.stack([blur(A[s,...,3],14) for s in (0,1)])
Fc=np.stack([cv2.remap(fcol,mx[s].astype(np.float32),my[s].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for s in (0,1)]); Dk=np.stack([cv2.remap(dk,mx[s].astype(np.float32),my[s].astype(np.float32),cv2.INTER_LINEAR) for s in (0,1)])
Pk=np.stack([cv2.remap(pk[...,0] if pk.ndim==3 else pk,mx[s].astype(np.float32),my[s].astype(np.float32),cv2.INTER_LINEAR) for s in (0,1)])*(fmask>.3)
green=np.stack([cv2.remap(((hs[...,0]>62)&(hs[...,0]<200)&(hs[...,1]>.10)).astype(np.float32),mx[s].astype(np.float32),my[s].astype(np.float32),cv2.INTER_LINEAR) for s in (0,1)]); fwd=np.clip(np.maximum(fmask,smask*.98),0,1)
hb=np.stack([blur(bake(hump)[s_,...,0],10) for s_ in (0,1)]); fwd=fwd*(1-green*np.clip(hb*3,0,1)); Fc=Fc*(1-green[...,None])+(wht*(1-ss(.3,.6,be_))[...,None]+(c(26,19,18)*(1-ss(302,307,A[...,1]))[...,None]+wht*.95*ss(302,307,A[...,1])[...,None])*ss(.3,.6,be_)[...,None])*green[...,None]
# ---------- shoulders, chest, forelegs: the painting's own bars, wherever the painter's eye reaches them ----------
bx,by_,bX1,bY1=290,250,668,582; SB=4; zs=1.5; zw,zh=int(C.W*zs),int(C.H*zs); zb=np.full((zh,zw),1e9)
for t_ in tri:
    a,b,c_=q[t_,:2]*zs; lo_=np.maximum(np.floor(np.minimum(np.minimum(a,b),c_)).astype(int),0); hi_=np.minimum(np.ceil(np.maximum(np.maximum(a,b),c_)).astype(int)+1,[zw,zh]); D_=(b[0]-a[0])*(c_[1]-a[1])-(c_[0]-a[0])*(b[1]-a[1])
    if abs(D_)<1e-6 or (hi_<=lo_).any(): continue
    gx_,gy_=np.meshgrid(np.arange(lo_[0],hi_[0])+.5,np.arange(lo_[1],hi_[1])+.5); u=((gx_-a[0])*(c_[1]-a[1])-(c_[0]-a[0])*(gy_-a[1]))/D_; v=((b[0]-a[0])*(gy_-a[1])-(gx_-a[0])*(b[1]-a[1]))/D_; m=(u>-.02)&(v>-.02)&(u+v<1.02); z_=q[t_[0],2]*(1-u-v)+q[t_[1],2]*u+q[t_[2],2]*v; w=zb[lo_[1]:hi_[1],lo_[0]:hi_[0]]; w[m]=np.minimum(w[m],z_[m])
vis=q[:,2]<cv2.erode(zb,np.ones((3,3)))[np.clip((q[:,1]*zs).astype(int),0,zh-1),np.clip((q[:,0]*zs).astype(int),0,zw-1)]+16
LB=np.array([[406.7,463,412.7,463],[443,527,434,527],[493,527,494.5,527],[624,400,621,400],[642,440,633,440],[653,465,643,468],[649,500,640,505],[644,525,628,530],[606,549,608,548],[540,537,552,523],[552,557,547,549],[567,566,559,567],[584,570,579,574],[582,500,585,494],[560,512,565,512],[609,515,607,512],[583,478,588,478],[607.6,339,601,339],[404,353,415,353],[389,410,413,410],[388,445,414,445],[398,470,418,470],[441,296,441,296],[500,266,500,265],[560,290,560,287]],float); wB=RBFInterpolator(LB[:,:2],LB[:,2:],kernel='thin_plate_spline',smoothing=6)(q[:,:2])
def polym(P_,soft): m=np.zeros(((bY1-by_)*SB,(bX1-bx)*SB),np.float32); cv2.fillPoly(m,[np.int32((np.array(P_,float)-[bx,by_])*SB)],1.); return cv2.GaussianBlur(m,(0,0),soft*SB)
inside=polym([(441,296),(416,350),(411,403),(413,463),(424,506),(436,522),(470,524),(494,520),(533,520),(568,508),(548,521),(545,550),(555,570),(582,579),(613,551),(634,524),(646,488),(643,450),(633,403),(607,350),(572,293),(522,267),(483,267)],1.6); headp=polym([(424,288),(440,300),(470,300),(540,300),(575,305),(598,287),(601,320),(595,345),(617,395),(616,432),(598,458),(562,478),(537,503),(500,508),(468,488),(442,458),(408,418),(404,395),(426,345)],1.6); inside=np.clip(inside*2-1,0,1)*(1-np.clip(headp*2,0,1))
rb=ref[by_:bY1,bx:bX1]; rb=cv2.medianBlur(rb,3); rb=cv2.GaussianBlur(cv2.bilateralFilter(cv2.resize(rb,None,fx=SB,fy=SB,interpolation=cv2.INTER_CUBIC),13,30,7),(0,0),1.6).astype(np.float32)/255; hb_=cv2.cvtColor(rb,cv2.COLOR_BGR2HSV); lb=rb@np.array([.11,.59,.30],np.float32); lg=np.log(np.maximum(lb,.03)); wi_=np.clip(inside,0,1)+1e-3; lbg=cv2.GaussianBlur(lg*wi_,(0,0),11*SB)/cv2.GaussianBlur(wi_,(0,0),11*SB); dB=1-ss(-.64,-.32,lg-lbg); dB=cv2.morphologyEx(dB.astype(np.float32),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(6,6))); wBm=(1-ss(.30,.50,hb_[...,1]))*(1-dB)*np.clip(polym([(430,450),(470,440),(560,445),(590,434),(614,440),(628,452),(618,474),(604,488),(590,501),(574,515),(565,524),(559,538),(566,550),(580,562),(590,578),(540,585),(532,520),(500,545),(478,532),(452,492)],3),0,1); wBm=cv2.GaussianBlur(wBm.astype(np.float32),(0,0),2.6*SB)
# the painter's strokes, traced: (x,y) along each bar in painting pixels, half width in the middle
BARS=[([(427,450),(434,471),(451,486),(473,496)],2.3),([(434,446),(448,467),(469,481)],1.9),([(453,454),(459,469),(466,483)],1.6),([(424,466),(421,482),(427,497)],1.1),
      ([(618,410),(607,434),(588,452),(571,466),(564,478)],1.5),([(615,398),(610,415),(604,430)],.9),([(630,436),(626,452),(606,460),(592,472),(576,488),(573,496)],1.8),([(606,474),(617,472),(628,476)],1.0),([(557,529),(570,522),(584,515)],1.1),([(596,340),(603,352),(609,366)],1.3),([(613,372),(620,386),(623,400)],1.2),
      ([(476,269),(462,279),(452,290)],2.0),([(490,284),(474,291),(461,299)],1.9),([(500,279),(511,284),(522,279)],2.4),([(511,281),(511,292),(512,301)],1.8),([(536,281),(545,286),(551,291)],1.6),([(486,295),(512,297),(540,296),(557,302)],1.5)]
sk=np.zeros_like(dB)
for pts_,hw_ in BARS:
    a_=np.array(pts_,float); s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a_,axis=0),axis=1))]; k_=min(len(a_)-1,2); u_=np.linspace(0,s_[-1],int(s_[-1]*3)); xy=np.stack([np.polyval(np.polyfit(s_,a_[:,i],k_+(len(a_)>3)),u_) for i in (0,1)],1); t_=u_/s_[-1]; wd_=hw_*np.clip(np.sin(np.pi*(.06+.88*t_)),0,1)**.55*(1+.16*np.sin(u_*.9+hw_*7))
    for (x_,y_),r_ in zip(xy,wd_): cv2.circle(sk,(int((x_-bx)*SB),int((y_-by_)*SB)),max(int(round(r_*SB)),1),1.,-1)
sk=cv2.GaussianBlur(sk,(0,0),1.6); dB=np.maximum(dB*(q[:,2].min()<0),sk); wBm=wBm*(1-sk)
fB=ss(.12,.36,fac)*vis*(1-ss(.05,.35,hd+ear))*(1-ss(.1,.4,w_('Thigh','Calf','HorseLink','Foot','Toe','Pelvis','Bip01 Tail','TailNub'))); fB=smooth_field(fB[:,None]*[1,0,0],st,tri,np.zeros(len(st)),2)[:,0]; fBv=fB; Ab=bake(np.c_[wB,fB],mask=(fB[tri].max(1)>0)); mx_,my_=((Ab[...,0]-bx)*SB).astype(np.float32),((Ab[...,1]-by_)*SB).astype(np.float32); rm=lambda im_:np.stack([cv2.remap(im_.astype(np.float32),mx_[s_],my_[s_],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0) for s_ in (0,1)])
shd=ss(.3,.65,bake(smooth_field(np.clip(w_('UpperArm','Clavicle','Forearm'),0,1)[:,None]*[1,0,0],st,tri,np.zeros(len(st)),3)[:,0])[...,0]); stripe=stripe*(1-.92*shd)
fB=np.stack([blur(Ab[s_,...,2]*rm(inside)[s_],8) for s_ in (0,1)]); DkB,WhB=rm(dB),rm(wBm); fx_=[sn[w_(f'{q_1} Finger')>.7][:,0].min() for q_1 in 'LR']; tipw=sum(w_(f'{q_1} Finger')*ss(7.5,3.5,sn[:,0]-x_1) for q_1,x_1 in zip('LR',fx_)); WhB=np.maximum(WhB,.92*bake(tipw)[...,0]); orange[0]*=(1-.13*lF[0])[...,None]; np.savez(WK+'/bars.npz',dB=dB,wBm=wBm,inside=inside,q=q[:,:2],wB=wB,fBv=fBv,vis=vis,fac=fac) if os.environ.get('BARS') else None; palB=orange*(1-WhB[...,None])+wht*WhB[...,None]; pal=pal*(1-fB[...,None])+palB*fB[...,None]; stripe=stripe*(1-fB)+DkB*fB*(1-.85*ss(.15,.5,pw_))
pal=pal*(1-stripe[...,None])+ink*stripe[...,None]; pal=pal*(1-fwd[...,None])+Fc*fwd[...,None]; stripe=stripe*(1-fwd)+Dk*fwd
# ---------- ears: black back with a white spot, pale inside; chin ----------
em=ss(.4,.8,be_); erb=bake(np.c_[(n_st*[1,0,0]).sum(1),sn[:,2]],mask=ear[tri].max(1)>.05)      # x-normal: >0 faces back
eb=ss(-.05,.25,erb[...,0]); ez=erb[...,1]; zt=sn[ear>.6][:,2]; z0,z1=zt.min(),zt.max(); spot=eb*np.exp(-((ez-(z0+.52*(z1-z0)))/2.0)**2); inn=c(214,196,176)*.9
Ec=inn*(1-eb[...,None])+c(30,22,20)*eb[...,None]; Ec=Ec*(1-spot[...,None])+wht*spot[...,None]; rimk=ss(z0+.80*(z1-z0),z0+.93*(z1-z0),ez)[...,None]; Ec=Ec*(1-rimk)+c(28,20,18)*rimk; efm=em*(1-fwd); pal=pal*(1-efm[...,None])+Ec*efm[...,None]
eb3=bake(np.c_[EB,ss(-.05,.12,fac)],mask=ear[tri].max(1)>.05); et,ei_,eo=[eb3[...,k_] for k_ in range(3)]; efr=ss(.35,.7,be_)*eb3[...,3]; frg=ss(.30,.16,ei_)*ss(.86,.74,et)*efr; blk=np.maximum(ss(.24,.12,eo),ss(.74,.86,et))*efr*(1-frg); pal=pal*(1-frg[...,None])+wht*.96*frg[...,None]; pal=pal*(1-blk[...,None])+c(26,19,18)*blk[...,None]; tuft=np.exp(-((et-.52)**2+(ei_-.30)**2)/.012)*efr; pal=pal*(1-.85*tuft[...,None])+wht*.9*.85*tuft[...,None]
mo=cKDTree(sn[np.unique(tri[teeth|tongue|gum])]).query(sn)[0]; um_=np.abs(sn[:,1]-MID); lim=2.5+2.0*ss(5,9,um_)*ss(94,90,sn[:,2]); lp=ss(lim,lim-1.0,mo)*ss(.5,.9,hd)*ss(-107,-103.5,sn[:,0])*ss(97,93,sn[:,2])*(1-ss(.0,.35,n_st[:,2]*-1)*ss(83,81,sn[:,2])); mc=np.exp(-((q[:,0]-536)**2+(q[:,1]-463)**2)/42.)+np.exp(-((q[:,0]-477)**2+(q[:,1]-459)**2)/34.); lp=np.maximum(lp,ss(.25,.6,mc)*ss(.4,.8,hd)*ss(-104.5,-102,sn[:,0])); lpv=lp; lp=bake(lp)[...,0]; pal=pal*(1-lp[...,None])+c(24,16,16)*lp[...,None]
jw=bake(ss(.5,.9,w_('Bone01'))*ss(1.5,2.5,mo)*ss(86.5,84.5,sn[:,2])*ss(11.5,8.,um_))[...,0]; pal=pal*(1-jw[...,None])+wht*.97*jw[...,None]; stripe=stripe*(1-jw)
jaw_=ss(.5,.9,w_('Bone01')); blv=jaw_*np.maximum(ss(82.,83.4,sn[:,2]),ss(7.2,9.2,um_)*ss(77.5,79.5,sn[:,2])); blv=smooth_field(blv[:,None]*[1,0,0],st,tri,np.zeros(len(st)),1)[:,0]; bl2=ss(.35,.65,bake(blv)[...,0])[...,None]; pal=pal*(1-bl2)+c(26,18,18)*bl2; stripe=np.maximum(stripe,bl2[...,0])
de_=cKDTree(sn[np.unique(tri[eye])]).query(sn)[0]; el=ss(.22,.40,bake(ss(1.35,.75,de_)*ss(.5,.9,hd))[...,0]); pal=pal*(1-el[...,None])+c(20,14,14)*el[...,None]; stripe=np.maximum(stripe,el)
# ---------- bare parts ----------
yy,xx=np.mgrid[0:N,0:N].astype(np.float32); xx=(xx+.5)/N; yy=(yy+.5)/N
keep=np.zeros((N,N),np.uint8)
for m in (teeth,tongue,claw,gum):
    for t in tuv[m]: cv2.fillConvexPoly(keep,np.int32(t*N),255)
k=blur(keep/255.,6)[...,None]; orig=np.clip(big*1.2,0,1); tg=np.zeros((N,N),np.uint8)
for t in tuv[tongue]: cv2.fillConvexPoly(tg,np.int32(t*N),255)
tg=blur(tg/255.,6)[...,None]; orig=orig*(1-tg)+(np.clip(big*1.0,0,1)*.45+c(168,84,88)*.55)*tg; cl_=np.zeros((N,N),np.uint8); [cv2.fillConvexPoly(cl_,np.int32(t*N),255) for t in tuv[claw]]; cl_=blur(cl_/255.,6)[...,None]; orig=orig*(1-cl_)+c(92,80,68)*cl_; pal=pal*(1-k)+orig*k
ec=np.array([tuv[eye][...,0].min()+tuv[eye][...,0].max(),tuv[eye][...,1].min()+tuv[eye][...,1].max()])/2; eR=np.ptp(tuv[eye][...,0])/2; dx,dy=(xx-ec[0])/eR,(yy-ec[1])/eR; er=np.hypot(dx,dy); ea=np.arctan2(dy,dx); fib=sum(np.sin(ea*f+p)*a for f,p,a in ((23,1.,.5),(41,2.,.35),(67,.3,.25)))
LIDV=float(os.environ.get('LIDV','1')); IR=float(os.environ.get('IRIS','.74')); u=er/IR; iris=c(188,154,88)*(1-ss(.35,.95,u))[...,None]+c(120,92,40)*ss(.35,.95,u)[...,None]; iris=iris*(1+.10*fib*ss(.25,.6,u))[...,None]; iris=iris*(1-ss(.84,1.0,u)*.9)[...,None]; iris=iris*(ss(.34,.40,u))[...,None]+c(8,6,6)*(1-ss(.34,.40,u))[...,None]; scl=c(70,52,42)*(1-ss(1.0,1.5,u)*.7)[...,None]; ey=iris*(1-ss(.97,1.04,u))[...,None]+scl*ss(.97,1.04,u)[...,None]; ey=ey*(1-.55*ss(.05,.55,LIDV*dy))[...,None]; em_=(er<1.08)[...,None]; pal=np.where(em_,ey,pal)
uw=bake(ss(3.2,1.6,de_)*ss(.5,.9,hd)); uw=uw[...,0] if uw.ndim==4 else uw; pal=pal*(1-.24*uw*ss(.55,.8,pal.mean(-1)))[...,None]; pal=np.clip(pal,0,1); skn=pal*(1-.24*shd)[...,None]; cv2.imwrite(OUT,(np.concatenate([skn[0],skn[1]],1)[::-1]*255).astype(np.uint8))      # flipped: png row -> v up
# ================= fur =================
isg=lambda *k:np.array([any(q in n for q in k) for n in names]); bhp=dict(zip(r.bn,r.h)); B=lambda s:bhp[next(k for k in bhp if s in k)]; D=lambda a,b:nrm((B(b)-B(a))[None])[0]; dirs=np.zeros((len(names),3))
for i,n in enumerate(names):
    v=np.array([1,0,-.35])
    for s in 'LR':
        for a,b in ((f'{s} UpperArm',f'{s} Forearm'),(f'{s} Forearm',f'{s} Hand'),(f'{s} Hand',f'{s} Finger0_'),(f'{s} Thigh',f'{s} Calf'),(f'{s} Calf',f'{s} HorseLink'),(f'{s} HorseLink',f'{s} Foot'),(f'{s} Foot',f'{s} Toe0_')):
            if a in n: v=D(a,b)+np.array([.25,0,0])
        if f'{s} Clavicle' in n: v=np.array([.7,0,-.8])
        if f'{s} Finger0' in n or f'{s} Toe0' in n: v=np.array([-1,0,-.4])
    if 'Ponytail1' in n: v=np.array([.3,-.5,1.])
    if 'Ponytail2' in n: v=np.array([.3,.5,1.])
    for a,b in (('Tail_','Tail1'),('Tail1','Tail2'),('Tail2','Tail3')):
        if 'Bip01 '+a in n: v=D('Bip01 '+a,'Bip01 '+b)
    if 'Tail3' in n or 'TailNub' in n: v=nrm((P[4]-P[3])[None])[0]
    dirs[i]=nrm(v[None])[0]
NOSE=np.array([-109.,MID,99.]); wJ=w_('Bone0'); rad=nrm(sn-NOSE+np.array([0,0,0.])); hw=np.clip(hd,0,1); flow=W@dirs*(1-hw[:,None])+rad*hw[:,None]+wJ[:,None]*np.array([.3,0,-.6])
_,wid=np.unique(np.round(st,3),axis=0,return_inverse=True); wid=wid.ravel(); nw=wid.max()+1; ed=wid[np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])]; F=np.zeros((nw,3)); np.add.at(F,wid,flow); F/=np.bincount(wid)[:,None]; deg=np.maximum(np.bincount(ed.ravel(),minlength=nw),1)[:,None]
for _ in range(12): G=np.zeros_like(F); np.add.at(G,ed[:,0],F[ed[:,1]]); np.add.at(G,ed[:,1],F[ed[:,0]]); F=.4*F+.6*G/deg
flow=F[wid]; flow=nrm(flow-(flow*n_st).sum(1,keepdims=True)*n_st)
ex=-(sn[:,0]+93.5); eu=np.abs(sn[:,1]-MID); ez_=sn[:,2]-106                       # head coordinates (forward, sideways, up from the eyes)
ruff=np.clip(hd+w_('Neck')*.9,0,1)*(1-ear)*ss(-6,-13,ex)*ss(-31,-24,ex)*ss(12,18,eu)*ss(16,6,ez_)*ss(-31,-17,ez_)
neckr=np.clip(hd+w_('Neck'),0,1)*(1-ear)*ss(-6,-14,ex)*ss(-10,-16,ez_)
dn=np.linalg.norm(sn-NOSE,axis=1); wL=w_('Forearm','Calf','HorseLink'); wP=w_('Finger0','Toe0','Hand','Foot'); wT=w_('Bip01 Tail','TailNub'); de=cKDTree(sn[np.unique(tri[eye])]).query(sn)[0]
mo=cKDTree(sn[np.unique(tri[teeth|tongue|gum])]).query(sn)[0]; chin=w_('Bone01')*ss(.1,.7,-n_st[:,2])*ss(2,5,mo)
ln=2.5+1.8*ss(.3,.9,-n_st[:,2])
ln=ln*(1-wL)+2.1*wL; ln=ln*(1-wP)+2.3*wP; ln=ln*(1-wT)+3.3*wT; face=.55+1.6*ss(9,34,dn); ln=ln*(1-hw)+face*hw; ln*=.15+.85*ss(1.0,5,de); ln=ln*(1-ear)+(.95+1.3*ss(.30,.10,EB[:,1])*ss(.9,.7,EB[:,0])*ss(-.05,.12,fac))*ear; ln=ln*(1-neckr)+3.2*neckr; ln=ln*(1-ruff)+(3.4+5.2*np.exp(-((ez_+4)/12.)**2))*ruff; ln*=(1-.6*lpv)*(1-.8*np.clip(blv*1.5,0,1)); ln+=5.2*chin
shw=np.clip(w_('UpperArm','Clavicle','Forearm')+.7*w_('Hand'),0,1)*(1-ruff); lift=.13+.30*ruff+.16*chin+.10*neckr+.22*ear+.13*shw; ln*=1-.22*shw      # the shoulder skin stretches as the leg swings out: shorter, steeper hair stays above it
chz=ss(.5,.9,w_('Bone01'))*ss(83.,81.5,sn[:,2]); glv=np.clip(hd+w_('Neck'),0,1)*(1-ear)*ss(5,-7,ez_)*ss(-34,-28,ez_)*ss(9,17,dn)*(.09+.21*ss(-6,10,sn[:,1]-MID))*(.40+.60*ss(11,19,eu)); glv=np.maximum(glv,.26*chz)      # glow: the light the pond throws up under the cheeks and chin
TF=np.r_[tri,PT]; vuv=np.zeros((len(st),2)); vuv[tri.ravel()]=tuv.reshape(-1,2); TUV=np.r_[tuv,vuv[PT]]; vs=(st[:,1]>MID).astype(int); vc=pal[vs,np.clip((vuv[:,1]*N).astype(int),0,N-1),np.clip((vuv[:,0]*N).astype(int),0,N-1)]; fur_c=c(188,120,68); dkv=vc.max(1)<.45; vc[dkv]=fur_c; SD=np.r_[side,(st[PT].mean(1)[:,1]>MID).astype(int)]; NF=np.r_[nofur,np.zeros(len(PT),bool)]
area=np.linalg.norm(np.cross(sn[TF[:,1]]-sn[TF[:,0]],sn[TF[:,2]]-sn[TF[:,0]]),axis=1)/2; fh,fr=hw[TF].mean(1),ruff[TF].mean(1); fore=np.clip(w_('Clavicle','UpperArm','Forearm','Hand','Finger'),0,1)[TF].mean(1); dens=area*(~NF)*(1+2.6*fh+2.2*fr+1.2*ear[TF].mean(1)+1.3*fore)
fi=rng.choice(len(TF),NS,p=dens/dens.sum()); b=rng.random((NS,2)); q_=b.sum(1)>1; b[q_]=1-b[q_]; b=np.c_[1-b.sum(1),b]; I=lambda a:np.einsum('ij,ij...->i...',b,a[TF[fi]])
P_=I(sn); n=nrm(I(n_st)); f=nrm(I(flow)); L_=I(ln)*rng.uniform(.65,1.25,NS); lf=I(lift)*rng.uniform(.5,1.6,NS); rf=I(ruff); hdv=I(hw); suv=np.einsum('ij,ijk->ik',b,TUV[fi]); sd=SD[fi]
ok=((fi>=len(tri))|(Pk[sd,np.clip((suv[:,1]*N).astype(int),0,N-1),np.clip((suv[:,0]*N).astype(int),0,N-1)]<.25))&(np.linalg.norm(P_-NOSE,axis=1)>1.6)&(I(mo)>1.9); T=lambda s_,u:pal[s_,np.clip((u[:,1]*N).astype(int),0,N-1),np.clip((u[:,0]*N).astype(int),0,N-1)]; col=T(sd,suv)[:,::-1].copy(); pm=fi>=len(tri); col[pm]=np.einsum('ij,ijk->ik',b[pm],vc[TF[fi[pm]]])[:,::-1]; isdk=stripe[sd,np.clip((suv[:,1]*N).astype(int),0,N-1),np.clip((suv[:,0]*N).astype(int),0,N-1)]>.5; isdk=isdk&~pm
s=nrm(np.cross(n,f)); f=nrm(f+s*rng.normal(0,.12,(NS,1))); out=nrm(np.c_[.45*np.ones(NS),np.sign(P_[:,1]-MID)*.9,-.10-.22*ss(-4,-20,I(ez_))]); f=nrm(f*(1-.55*rf[:,None])+out*(.55*rf[:,None])); dirv=nrm(f*np.cos(lf)[:,None]+n*np.sin(lf)[:,None])
gi=rng.choice(NS,NS//14,replace=False); g=gi[cKDTree(P_[gi]).query(P_,workers=-1)[1]]; same=(isdk==isdk[g])
ts=np.array([0,.4,.75,1.]); wd=np.array([1,.95,.6,0]); w0=(.25+.12*rf-.11*hdv*(1-rf))*rng.uniform(.7,1.3,NS)*np.sqrt(300000/NS); tw_=rng.normal(0,.45,NS); s=nrm(np.cross(n,dirv)); sdv=s*np.cos(tw_)[:,None]+n*np.sin(tw_)[:,None]; pts=[]
for t in ts:
    x=P_+dirv*(L_*t)[:,None]+np.array([0,0,-1])*(L_*(.05+.05*rf)*t*t)[:,None]; gx=P_[g]+dirv[g]*(L_*t)[:,None]; x+=(gx-x)*((.26+.34*rf)*t*t*same)[:,None]; pts.append(x+n*(.05+.22*I(shw))[:,None])
def look(im_,x_,y_,**k):
    n_=len(x_); m_=-n_%1000; g_=lambda a:np.pad(a,(0,m_)).reshape(-1,1000).astype(np.float32); o_=cv2.remap(im_.astype(np.float32),g_(x_),g_(y_),cv2.INTER_LINEAR,**k); return o_.reshape(-1,*o_.shape[2:])[:n_]
hi_=np.where((hdv>.5)&~pm)[0]; Wh=I(W)[hi_]; cl=np.repeat(col[:,None],4,1); ty,tx=np.clip((suv[hi_,1]*N).astype(int),0,N-1),np.clip((suv[hi_,0]*N).astype(int),0,N-1); wr=np.clip(fwd[sd[hi_],ty,tx],0,1)*(1-ss(.2,.6,I(w_('Bone01'))[hi_])); gimg=((hs[...,0]>62)&(hs[...,0]<200)&(hs[...,1]>.10)).astype(np.float32); gimg=cv2.GaussianBlur(gimg,(0,0),6)
elh=I(ss(1.35,.75,de_)*ss(.5,.9,hd))[hi_]>.4
for j in range(4):
    v_=np.concatenate([r.skin(pts[j][hi_][k:k+40000],Wh[k:k+40000]) for k in range(0,len(hi_),40000)]); q2=C.project(v_@TM[:3,:3].T+TM[:3,3])[:,:2]; q2=np.concatenate([wrp(q2[k:k+40000]) for k in range(0,len(q2),40000)]); mx2,my2=(q2[:,0]-x0)*SC,(q2[:,1]-y0)*SC; smp=look(fcol,mx2,my2,borderMode=cv2.BORDER_REPLICATE); gm=look(gimg,mx2,my2,borderMode=cv2.BORDER_CONSTANT,borderValue=1.); w2=(wr*(1-np.clip(gm*1.5,0,1)))[:,None]; cl[hi_,j]=cl[hi_,j]*(1-w2)+smp[:,::-1]*w2; cl[hi_[elh],j]=(.075,.055,.055)
Vv=[]
for j in range(3): Vv+=[pts[j]-sdv*(w0*wd[j]/2)[:,None],pts[j]+sdv*(w0*wd[j]/2)[:,None]]
Vv=np.stack(Vv+[pts[3]],1)[ok]; w=I(W)[ok]; ix=np.argsort(-w,1)[:,:4]; ww=np.take_along_axis(w,ix,1); ww/=ww.sum(1,keepdims=True)
cv=np.repeat(cl,[2,2,2,1],axis=1); jit=rng.normal(1,.055,(NS,1,1)); cv=cv*jit*(1+np.clip(I(tone),-.35,.12))[:,None,None]
np.savez(WK+'/fur_stalk.npz',v=Vv.astype(np.float32),n=n[ok].astype(np.float32),ix=ix,w=ww.astype(np.float32),col=np.clip(cv[ok],0,1).astype(np.float32),names=np.array(names),glow=I(glv)[ok].astype(np.float32),ruff=rf[ok].astype(np.float32),root=P_[ok].astype(np.float32))
np.savez(WK+'/form.npz',ptri=PT,pcol=vc[:,::-1],sn=sn,n=n_st,side=side,eye=eye,wet=teeth|tongue|gum,h=r.h,bn=np.array(r.bn))
print('strands',ok.sum(),'ruff',int((rf[ok]>.5).sum()),'tail length %.0f'%T_)
