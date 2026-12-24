"""final.py body.glb head.glb out.glb : clean both parts and join them (all in T-pose picture pixels, Y=-row)"""
import sys,numpy as np,trimesh,manifold3d as M,scipy.sparse as sp,time
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import shapely.geometry as sg
from px import *
t0=time.time(); b=body(sys.argv[1]); h=head(sys.argv[2],'fit_A.json')
def adj(F,n):
    E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
    return sp.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr()
def fair(V,F,mask,A):                       # replace the masked skin with the smoothest patch that meets its surroundings
    P=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A; L=(sp.identity(len(V))-P).tocsr(); i=np.where(mask)[0]
    near=np.unique(np.r_[i,(A[i]).indices]); L2=(L[i][:,near]@L[near]).tocsc(); r=-(L2[:,~mask]@V[~mask]); V=V.copy(); V[i]=spsolve(L2[:,i].tocsc(),r); return V
mf=lambda m:M.Manifold(M.Mesh(np.float32(m.vertices),np.uint32(m.faces)))
def grid_solid(X,Y,Zt,Zb):                  # closed block between two height fields on the same grid
    n,k=X.shape; idx=np.arange(n*k).reshape(n,k); T=np.c_[X.ravel(),Y.ravel(),Zt.ravel()]; B=np.c_[X.ravel(),Y.ravel(),Zb.ravel()]
    a,b_,c,d=idx[:-1,:-1].ravel(),idx[:-1,1:].ravel(),idx[1:,1:].ravel(),idx[1:,:-1].ravel(); f=np.r_[np.c_[a,b_,c],np.c_[a,c,d]]
    rim=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]; nx=np.roll(rim,-1); N=n*k
    m=trimesh.Trimesh(np.r_[T,B],np.r_[f,f[:,::-1]+N,np.c_[rim,rim+N,nx],np.c_[nx,rim+N,nx+N]],process=False)
    if m.volume<0: m.faces=m.faces[:,::-1]
    q=mf(m); assert q.volume()>0 and m.is_watertight,('block',q.status(),q.volume()); return q
# ---- body: strap, dents
V=b.vertices; F=b.faces; A=adj(F,len(V)); dx,row=V[:,0],-V[:,1]
dent=((np.hypot(dx-864,row-633)<9)|(np.hypot((dx-858.5)/1.0,(row-649)/1.9)<8))&(V[:,2]>-15)
b.vertices=fair(V,F,dent,A); print('dent verts',dent.sum())
rows=np.array([640,644,648,652,656,660,664,668,672,676,680,684,688,692,696,700,704,712]); L=np.array([15.4,21,26.7,31.2,35.2,38.1,41.3,44,46.8,48.8,50.8,53.1,55,57,59,61,63,67]); R=np.array([17,19,20.7,23.8,26.4,29.2,32,34,35.8,37.4,38.8,39.9,41.1,42.5,43.7,44.8,46,48.5])
xs=np.array([805,808,811,814,817,820,823,826,829,832,835,838]); s652=np.array([34,35.8,35.2,35.1,34.7,34.5,34.1,34.2,34.1,34,32.3,30.4]); s656=np.array([36.9,38,38,37.7,37.5,37.4,37.4,38,37.7,37.3,36.4,34.4])
lin=lambda r,x:np.interp(r,rows,L)+(np.interp(r,rows,R)-np.interp(r,rows,L))*(x-802)/39
bul=np.polyfit(xs,((s652-lin(652,xs))+(s656-lin(656,xs)))/2,3)
S=lambda r,x:lin(r,x)+np.polyval(bul,x)
edge=lambda x:692+(x-808)*.46
def block(x0,x1,r0,fr1,top,bot):
    x=np.linspace(x0,x1,60); t=np.linspace(0,1,80); X,T=np.meshgrid(x,t); Rr=r0+(fr1(X)-r0)*T; return grid_solid(X,-Rr,top(Rr,X),bot(Rr,X))
cut=block(805.3,837,658.5,lambda x:edge(x)-.3,lambda r,x:0*x+200,S); fill=block(805.3,837,650,lambda x:edge(x)+6,lambda r,x:S(r,x)-.05,lambda r,x:S(r,x)-22)
Mb=(mf(b)-cut)+fill; print('body',Mb.status(),'parts',len(Mb.decompose()),round(time.time()-t0,1),'s')
# ---- head: eyeliner spikes
V=h.vertices; F=h.faces; A=adj(F,len(V)); ax=np.abs(V[:,0]-750); row=-V[:,1]
fin=(ax>45.2)&(ax<67)&(row>460)&(row<481)&(V[:,2]>10); lab=connected_components(A[fin][:,fin])[1]; print('spike verts',fin.sum(),'patches',np.bincount(lab)[:6])
h.vertices=V=fair(V,F,fin,A)
# ---- neck: shape the head's neck skin onto the body's own neck
g=Mb.to_mesh(); bt=trimesh.Trimesh(np.array(g.vert_properties)[:,:3],np.array(g.tri_verts),process=False)
ring=lambda v,r,w:v[(np.abs(-v[:,1]-r)<2.5)&(np.abs(v[:,0]-750)<w)]
fz=lambda v:np.percentile(v[np.abs(v[:,0]-750)<12][:,2],97)
dz=fz(ring(bt.vertices,604,55))-fz(ring(V,604,45)); V[:,2]+=dz; print('head moved back %.1f px'%dz)
zc=float(np.median(ring(bt.vertices,606,40)[:,2])); TH=np.linspace(-np.pi,np.pi,181)
def radius(m,r):                            # first way out of the skin from the neck axis, per direction
    s=m.section(plane_origin=[0,-r,0],plane_normal=[0,1,0]); segs=s.vertices[np.vstack([np.c_[e.points[:-1],e.points[1:]] for e in s.entities])][:,:,[0,2]]-[750,zc]
    p,q=segs[:,0],segs[:,1]; d=np.c_[np.sin(TH),np.cos(TH)]; o=np.full(len(TH),np.nan)
    for i,(ux,uz) in enumerate(d):
        a=p[:,0]*uz-p[:,1]*ux; c=q[:,0]*uz-q[:,1]*ux; k=(a*c<0); t=a[k]/(a[k]-c[k]); z=(p[k]+(q[k]-p[k])*t[:,None])@[ux,uz]; z=z[z>3]
        if len(z): o[i]=z.max() if m is hs else z.min()
    return o
low=row>582; lab=np.full(len(V),-1); lab[low]=connected_components(A[low][:,low])[1]
front=np.where(low&(ax<4)&(np.abs(row-600)<3))[0]; front=front[np.argmax(V[front,2])]; skin=lab==lab[front]; print('neck skin verts',skin.sum(),'reach',ax[skin].max(),'z',V[skin,2].min(),V[skin,2].max())
fs=F[skin[F].all(1)]; hs=trimesh.Trimesh(V,fs,process=False)
RR=np.arange(584,626,2.); clean=lambda T:gaussian_filter(np.array([np.interp(np.arange(181),np.where(~np.isnan(x))[0],x[~np.isnan(x)]) for x in T]),(1,3),mode=('nearest','wrap'))
Rh=clean([radius(hs,r) for r in RR]); BR=np.maximum(RR,604); Rb=clean([radius(bt,r) for r in BR])
print('front/side/back head',Rh[10][[90,135,0]].round(1),'body',Rb[10][[90,135,0]].round(1))
iH=RegularGridInterpolator((RR,TH),Rh,bounds_error=False,fill_value=None); iB=RegularGridInterpolator((RR,TH),Rb,bounds_error=False,fill_value=None)
r=row[skin]; X=V[skin,0]-750; Z=V[skin,2]-zc; th=np.arctan2(X,Z); rho=np.hypot(X,Z); rc=np.clip(r,584,624)
SE=608.; t=np.clip((r-583)/(SE-583),0,1); w=t*t*(3-2*t); r2=np.where(r>SE,SE+(r-SE)*.12,r); dep=np.where(r>SE,(r-SE)*.9,0)
Bt=iB(np.c_[np.clip(r2,584,624),th]); k=1+w*(Bt/iH(np.c_[rc,th])-1); n=rho*k; n=np.where(r>SE,np.minimum(n,Bt)-np.minimum(dep,Bt*.5),n)
V[skin]=np.c_[750+n*np.sin(th),-r2,zc+n*np.cos(th)]; h.vertices=V
stub=M.Manifold.cube((104,30,140)).translate((698,-603.5,-70)); Mh=mf(h); print('head',Mh.status(),'parts',len(Mh.decompose()))
pr=np.linspace(573,SE+4,40); pt=np.linspace(-np.pi,np.pi,121)[:-1]; TT,PR=np.meshgrid(pt,pr); q=np.c_[np.clip(PR.ravel(),584,624),TT.ravel()]
tt=np.clip((PR.ravel()-583)/(SE-583),0,1); ww=tt*tt*(3-2*tt); Bq=iB(np.c_[np.clip(PR.ravel(),584,SE),TT.ravel()]); rr=iH(q)*(1-ww)+Bq*ww-.3-6*(PR.ravel()<583)-3*(PR.ravel()>SE); rr=rr.reshape(PR.shape)
pv=np.c_[(750+rr*np.sin(TT)).ravel(),-PR.ravel(),(zc+rr*np.cos(TT)).ravel()]; nr,nt=PR.shape; ii=np.arange(nr*nt).reshape(nr,nt); jj=np.roll(ii,-1,1)
pf=np.r_[np.c_[ii[:-1].ravel(),jj[:-1].ravel(),jj[1:].ravel()],np.c_[ii[:-1].ravel(),jj[1:].ravel(),ii[1:].ravel()]]; c0,c1=len(pv),len(pv)+1; pv=np.r_[pv,[[750,-pr[0],zc],[750,-pr[-1],zc]]]
pf=np.r_[pf,np.c_[jj[0],ii[0],0*ii[0]+c0],np.c_[ii[-1],jj[-1],0*ii[0]+c1]]; pm=trimesh.Trimesh(pv,pf,process=False)
if pm.volume<0: pm.faces=pm.faces[:,::-1]
Mp=mf(pm); print('neck plug',Mp.status(),round(Mp.volume()),pm.is_watertight)

# ================= hair pieces (new) =================
from scipy.interpolate import RBFInterpolator
K=1.62/1550; PX=lambda x,y,z:(750+x/K,y/K-1837,z/K)          # metres -> picture pixels
def quad(X,Y): return X,Y
def fieldsolid(kind,fn,x0,x1,b0,b1,far,n=150):               # kind 'y': solid below y=fn(x,z);  'z': solid behind z=fn(x,y)
    x=np.linspace(x0,x1,n); b=np.linspace(b0,b1,n); X,B=np.meshgrid(x,b); T=fn(X.ravel(),B.ravel()).reshape(X.shape); W=np.full_like(T,far)
    P1=np.c_[X.ravel(),T.ravel(),B.ravel()] if kind=='y' else np.c_[X.ravel(),B.ravel(),T.ravel()]; P2=np.c_[X.ravel(),W.ravel(),B.ravel()] if kind=='y' else np.c_[X.ravel(),B.ravel(),W.ravel()]
    N=n*n; idx=np.arange(N).reshape(n,n); a,b_,c,d=idx[:-1,:-1].ravel(),idx[:-1,1:].ravel(),idx[1:,1:].ravel(),idx[1:,:-1].ravel(); f=np.r_[np.c_[a,b_,c],np.c_[a,c,d]]
    rim=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]; nx=np.roll(rim,-1)
    v=np.r_[P1,P2]; v=np.c_[750+v[:,0]/K,v[:,1]/K-1837,v[:,2]/K]; m=trimesh.Trimesh(v,np.r_[f,f[:,::-1]+N,np.c_[rim,rim+N,nx],np.c_[nx,rim+N,nx+N]],process=False)
    if m.volume<0: m.faces=m.faces[:,::-1]
    q=mf(m); assert m.is_watertight and q.volume()>0; return q
C=np.array([(0,-.043,1.327),(.02,-.036,1.340),(.027,-.034,1.355),(.038,-.031,1.370),(.045,-.028,1.378),(.05,-.026,1.385),(.06,-.025,1.398),(.075,-.028,1.399),(.09,-.028,1.400),
 (0,-.078,1.3805),(.015,-.0765,1.3795),(.03,-.077,1.382),(.045,-.0725,1.3815),(.06,-.063,1.392),(.075,-.045,1.397),(.09,-.045,1.398),(0,-.0605,1.3545),(0,-.13,1.3805),(.045,-.13,1.3815),(.09,-.13,1.395)])
C=np.r_[C,C[C[:,0]>0]*[-1,1,1]]; rbf=RBFInterpolator(C[:,:2],C[:,2],kernel='thin_plate_spline',smoothing=1e-9)
Ycut=lambda x,z:rbf(np.c_[x,np.clip(z,-.13,-.02)])
zy=np.array([1.15,1.28,1.30,1.31,1.325,1.34,1.355,1.37,1.385,1.40,1.45]); zz=np.array([-.052,-.052,-.0505,-.0478,-.0405,-.036,-.033,-.028,-.026,-.0265,-.0265]); Zsep=lambda x,y:np.interp(y,zy,zz)
A_=fieldsolid('y',Ycut,-.12,.12,-.16,-.01,1.10); B_=fieldsolid('z',Zsep,-.12,.12,1.12,1.45,-.2); zone=A_^B_
hb=Mh^zone; pc=sorted(hb.decompose(),key=lambda q:-q.volume()); print('back hair parts',[round(q.volume()) for q in pc[:8]]); pieces={'Hair_Back':pc[0]}
def bx(x0,x1,y0,y1,z0,z1):
    a=PX(x0,y0,z0); return M.Manifold.cube(((x1-x0)/K,(y1-y0)/K,(z1-z0)/K)).translate(a)
RT=1.3725
for sg,nm in((1,'L'),(-1,'R')):
    r=lambda x0,x1:(x0,x1) if sg>0 else (-x1,-x0)
    reg=(bx(*r(.0525,.13),1.3549,RT,-.06,.0112)+bx(*r(.0525,.13),1.33,1.355,-.06,.03)+bx(*r(.0445,.13),1.2,1.33001,-.06,.08))-B_
    q=[p for p in (Mh^reg).decompose() if p.bounding_box()[4]>(RT/K-1837)-.5 and p.volume()>2000]; q.sort(key=lambda p:-p.bounding_box()[5]); print(nm,'braids',[(round(p.volume()),[round(v) for v in p.bounding_box()]) for p in q])
    for p,k in zip(q,('Front','Side')): pieces[f'Braid_{nm}_{k}']=p
hairU=M.Manifold()
for p in pieces.values(): hairU+=p
Mh=Mh-hairU; hp=sorted(Mh.decompose(),key=lambda q:-q.volume());
Mh=hp[0]; pieces['Hair_Back']=pieces['Hair_Back']+M.Manifold.batch_boolean(hp[1:],M.OpType.Add) if len(hp)>1 else pieces['Hair_Back']
print('back hair pieces now',len(pieces['Hair_Back'].decompose())); print('head parts left',[(round(q.volume(),2),[round(v) for v in q.bounding_box()]) for q in hp[:6]])
for n_,p in pieces.items():
    g_=p.to_mesh(); v=np.array(g_.vert_properties)[:,:3].astype(float); np.savez(f'out/pc_{n_}.npz',V=np.c_[v[:,0]-750,v[:,1]+1837,v[:,2]]*1.62/1550,F=np.array(g_.tri_verts))
# =====================================================
yy=np.array([1.284,1.30,1.31,1.325,1.34,1.355,1.37,1.3795]); bz=np.array([.0405,.0457,.0470,.0470,.0525,.0617,.0717,.0778]); ww=np.array([.040,.0425,.0395,.0345,.0325,.0350,.0415,.0475])
yn=np.linspace(yy[0],yy[-1],40); from scipy.interpolate import PchipInterpolator as PI
ph=np.linspace(0,np.pi,60); ring=[]
for y_ in yn:
    w_,b_=PI(yy,ww)(y_),PI(yy,bz)(y_); X_=np.r_[w_*np.cos(ph),-.6*w_,.6*w_]; Z_=np.r_[-.025-(b_-.025)*np.sin(ph),-.012,-.012]; ring.append(np.c_[X_,0*X_+y_,Z_])
nt=len(ring[0]); pv=np.vstack(ring+[[[0,yn[0],-.022]],[[0,yn[-1],-.022]]]); ii=np.arange(40*nt).reshape(40,nt); jj=np.roll(ii,-1,1); c0=40*nt
pf=np.r_[np.c_[ii[:-1].ravel(),jj[:-1].ravel(),jj[1:].ravel()],np.c_[ii[:-1].ravel(),jj[1:].ravel(),ii[1:].ravel()],np.c_[jj[0],ii[0],0*ii[0]+c0],np.c_[ii[-1],jj[-1],0*ii[0]+c0+1]]
nm_=trimesh.Trimesh(np.c_[750+pv[:,0]/K,pv[:,1]/K-1837,pv[:,2]/K],pf,process=False)
if nm_.volume<0: nm_.faces=nm_.faces[:,::-1]
# fine triangles so the blend afterwards has something to work with
Nape=mf(nm_).refine_to_length(1.6); print('nape',Nape.status(),round(Nape.volume())); Mh=(Mh-(bx(-.034,.034,1.297,1.337,-.075,-.031)-Nape))+Nape; Mh=max(Mh.decompose(),key=lambda q:q.volume())
U=(Mb-stub)+Mh+Mp; ps=sorted(U.decompose(),key=lambda q:-q.volume()); print('parts',[round(q.volume(),1) for q in ps[:8]]); g=ps[0].to_mesh()
m=trimesh.Trimesh(np.array(g.vert_properties)[:,:3].astype(float),np.array(g.tri_verts),process=False); print('raw watertight',m.is_watertight)
# hidden pockets inside the neck are thrown away
lab=connected_components(adj(m.faces,len(m.vertices)))[1]; keep=np.bincount(lab).argmax(); print('shells',np.bincount(lab)[:10]); m.update_faces(lab[m.faces[:,0]]==keep); m.remove_unreferenced_vertices()
# ---- soften the joint line and the new strap edges
V=m.vertices.copy(); F=m.faces; A=adj(F,len(V)); P=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A; row=-V[:,1]; rad=np.hypot(V[:,0]-750,V[:,2]-zc)
back=np.interp(V[:,2]-zc,[-26,-16],[0,1]); wt=np.exp(-((row-SE)/11)**2)*(rad<60)*back
sel=(np.hypot(V[:,0]-755,row-593)<7)&(V[:,2]-zc>25); print('speck verts',sel.sum()); V=fair(V,F,sel,A)
st=(V[:,0]>803)&(V[:,0]<839)&(row>654)&(row<edge(V[:,0])+2)&(V[:,2]>20)
for i in range(80): V=V+(wt[:,None]*.5)*(P@V-V)
for i in range(6): V=V+(st[:,None]*.5)*(P@V-V)
mx=(V[:,0]-750)*K; my=(V[:,1]+1837)*K; mz=V[:,2]*K
from scipy.spatial import cKDTree
g_=pieces['Hair_Back'].to_mesh(); hv=np.array(g_.vert_properties)[:,:3]*[K,K,K]+[-750*K,1837*K,0]; capd=np.abs(my-Ycut(mx,mz)); cand=np.where((my>1.300)&(my<1.41)&(mz<-.026)&(np.abs(mx)<.07)&(mz>-.09))[0]
oc=np.load('out/orig_open.npy'); d0=cKDTree(oc).query(np.c_[mx,my,mz][cand])[0]      # distance to skin that shows (is on the finished model and not hidden by hair)
nape=np.zeros(len(V),bool); nape[cand[d0>.0022]]=True; print('hidden nape verts',nape.sum()); V=fair(V,F,nape,A)
V=np.c_[(V[:,0]-750),V[:,1]+1837,V[:,2]]*1.62/1550
m=trimesh.Trimesh(V,F,process=False); _=m.vertex_normals; print('euler',m.euler_number,'final',len(F),'faces watertight',m.is_watertight,'size',m.extents.round(3)); m.export(sys.argv[3]); np.savez(sys.argv[3].replace('.glb','.npz'),V=V,F=F); print(round(time.time()-t0,1),'s')
