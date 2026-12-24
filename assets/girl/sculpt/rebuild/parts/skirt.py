"""skirt.py girl.npz -> out/pc_Skirt.npz, out/girl_noskirt.npz : cut the skirt off under the hip belt, build hips and upper legs"""
import sys,numpy as np,trimesh,manifold3d as M,time
from scipy.ndimage import gaussian_filter,median_filter,binary_dilation,label
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import scipy.sparse as sp
from skimage.measure import marching_cubes
t0=time.time(); T=lambda s:print(f'{time.time()-t0:5.1f}s',s,flush=True)
d=np.load(sys.argv[1]); V,F=d['V'],d['F']; CZ=.02; g=.006; t=.004
mf=lambda v,f:M.Manifold(M.Mesh(np.float32(v),np.uint32(f)))
def tomesh(q): m=q.to_mesh(); return np.array(m.vert_properties)[:,:3].astype(float),np.array(m.tri_verts)
def raster(P,val,n0,n1):              # P: triangles (n,3,2) in cell units; all (cell, interpolated value, sign) hits at integer cell centres
    lo=np.ceil(P.min(1)-1e-9).astype(int); hi=np.floor(P.max(1)+1e-9).astype(int); w=hi-lo+1; ok=(w>0).all(1); P,val,lo,w=P[ok],val[ok],lo[ok],w[ok]; out=[]
    a,b,c=P[:,0],P[:,1],P[:,2]; D=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    for i in range(w[:,0].max()):
        k=np.where(w[:,0]>i)[0]
        if not len(k): break
        for j in range(w[k,1].max()):
            q=k[w[k,1]>j]
            if not len(q): break
            x=lo[q,0]+i; y=lo[q,1]+j; Dq=D[q]
            u=((x-a[q,0])*(c[q,1]-a[q,1])-(y-a[q,1])*(c[q,0]-a[q,0]))/np.where(Dq==0,1,Dq); v=((b[q,0]-a[q,0])*(y-a[q,1])-(b[q,1]-a[q,1])*(x-a[q,0]))/np.where(Dq==0,1,Dq)
            s=(u>=0)&(v>=0)&(u+v<=1)&(Dq!=0)&(x>=0)&(x<n0)&(y>=0)&(y<n1); q=q[s]; out.append(np.c_[x[s],y[s],val[q,0]+u[s]*(val[q,1]-val[q,0])+v[s]*(val[q,2]-val[q,0]),np.sign(D[q])])
    return np.vstack(out)
def inpaint(A,known,wrap):            # smoothest fill of unknown cells
    n0,n1=A.shape; I=np.arange(n0*n1).reshape(n0,n1); R=[];C=[];pairs=[(I[:,:-1],I[:,1:])]+([(I[:-1],I[1:]),(I[-1:],I[:1])] if wrap else [(I[:-1],I[1:])])
    r=np.concatenate([p.ravel() for p,q in pairs]+[q.ravel() for p,q in pairs]); c=np.concatenate([q.ravel() for p,q in pairs]+[p.ravel() for p,q in pairs]); W=sp.coo_matrix((np.ones(len(r)),(r,c)),shape=(n0*n1,)*2).tocsr()
    L=sp.diags(np.asarray(W.sum(1)).ravel())-W; Q=(L@L+1e-6*L).tocsr(); u=np.where(~known.ravel())[0]; k=np.where(known.ravel())[0]; x=A.ravel().copy(); x[u]=spsolve(Q[u][:,u].tocsc(),-(Q[u][:,k]@x[k])); return x.reshape(n0,n1)
# ---- 1. outer skirt shape per direction and height
tri=V[F]; s=(tri[:,:,1].max(1)>.40)&(tri[:,:,1].min(1)<.96)&(np.abs(tri[:,:,0]).max(1)<.30); tr=tri[s]
NA,NZ=1440,520; Y0=.42; th=np.arctan2(tr[:,:,0],tr[:,:,2]-CZ); th=np.where((np.ptp(th,1)>np.pi)[:,None]&(th<0),th+2*np.pi,th); r=np.hypot(tr[:,:,0],tr[:,:,2]-CZ); az=(th+np.pi)/(2*np.pi)*NA; hz=(tr[:,:,1]-Y0)*1000
H=raster(np.stack([az,hz],-1),r,NA*2,NZ); H[:,0]%=NA; key=(H[:,0]*NZ+H[:,1]).astype(int); o=np.lexsort((-H[:,2],key)); key,rr=key[o],H[o,2]
first=np.r_[True,key[1:]!=key[:-1]]; st=np.where(first)[0]; cnt=np.diff(np.r_[st,len(key)]); cell=key[st]; L=6; HR=np.zeros((NA*NZ,L)); 
for l in range(L): k=cnt>l; HR[cell[k],l]=rr[st[k]+l]
HR=HR.reshape(NA,NZ,L); T('ray map')
deg=np.arange(NA)/4-180; zz=Y0+np.arange(NZ)/1000
# belt's lower edge: traced by hand, then snapped to the step in the surface
hd=np.array([-180,-155,-140,-130,-120,-109,-100,-90,-80,-70,-62.5,-50,-42.5,-28,-20,-5,10,20,30,40,55,70,95,120,145,170,180]); he=np.array([.856,.8375,.8215,.8125,.805,.799,.797,.799,.805,.814,.8205,.8255,.8262,.8268,.841,.8475,.855,.861,.869,.877,.885,.89,.8945,.8925,.881,.864,.856])
cut=np.interp(deg,hd,he); Rm=HR[:,:,0]; sn=cut.copy(); hidden=((deg>-113)&(deg<-61))|((deg>-45)&(deg<-25))|((deg>18)&(deg<42))|((deg>48)&(deg<59))|((deg>73)&(deg<83))|((deg>101)&(deg<111))
for i in np.where(~hidden)[0]:
    c=int(round((cut[i]-Y0)*1000)); w=np.arange(c-7,c+8); step=Rm[i,w+1]-Rm[i,w-2]; sn[i]=zz[w[np.argmax(step)]]-.0005
sn[hidden]=np.interp(deg[hidden],np.r_[deg[~hidden]-360,deg[~hidden],deg[~hidden]+360],np.tile(sn[~hidden],3)) ; sn[hidden]=np.where(np.abs(sn[hidden]-cut[hidden])<.006,sn[hidden],cut[hidden])
sn=median_filter(sn,17,mode='wrap'); sn=gaussian_filter(sn,3,mode='wrap')-.0006; np.save('out/belt_edge.npy',sn); T('belt edge, moved from trace by max %.1f mm'%(np.abs(sn-cut).max()*1000))
# teeth and bag lie on the skirt: find the cloth behind them
DD,ZZ=np.meshgrid(deg,zz,indexing='ij'); box=[(-114,-60,.772,.93),(18.5,42,.745,.885),(45,65,.758,.90),(67.5,90,.768,.91),(97.5,120,.762,.91)]; mask=np.zeros((NA,NZ),bool)
for a,b,c,e in box: mask|=(DD>a)&(DD<b)&(ZZ>c)&(ZZ<e)
bel=ZZ<sn[:,None]; win=(ZZ>.70)&(ZZ<sn[:,None]+.004); 
sub=slice(280,NZ); R=Rm.copy(); kn=(Rm>.05)&~mask&bel
gz=slice(300,480); R1=np.full((NA,NZ),np.nan)
def fill(kn,A):
    # coarse grid is enough: cloth is smooth here
    a=A[::4,300:480:3].copy(); k=kn[::4,300:480:3]; return a,k,inpaint(np.where(k,a,0),k,True)
a,k,f0=fill(kn,R); f=RGI((np.arange(-1,361),zz[300:480:3]),np.vstack([f0[-1:],f0,f0[:1]]),bounds_error=False,fill_value=None); P0=f(np.stack([(DD+180),ZZ],-1).reshape(-1,2)).reshape(NA,NZ)
near=np.abs(HR-P0[:,:,None]); near[HR==0]=9; bi=near.argmin(2); bv=np.take_along_axis(HR,bi[:,:,None],2)[:,:,0]; free=mask&bel&(near.min(2)<.0035)&(bi>=2); free&=~binary_dilation(mask&bel&~free&(ZZ>.75),iterations=2)
R=np.where(free,bv,R); kn2=kn|free; a,k,f1=fill(kn2,R); f=RGI((np.arange(-1,361),zz[300:480:3]),np.vstack([f1[-1:],f1,f1[:1]]),bounds_error=False,fill_value=None); P1=f(np.stack([(DD+180),ZZ],-1).reshape(-1,2)).reshape(NA,NZ)
RF=np.where(kn2,R,P1); RF=np.where(ZZ<.72,np.where(Rm>.05,Rm,.17),RF)
thick=HR[:,:,0]-HR[:,:,1]; hem=np.interp(deg,[-75,-67.5,-63.7,-60,-57,-52.5,-50,-43.7,-41],[.55,.65,.67,.687,.690,.687,.6725,.65,.55],left=.0,right=.0); r70=np.median(Rm[:,276:290],1)[:,None]; isleg=((ZZ<.655)&(thick>.013)&(Rm<r70-.001))|(ZZ<hem[:,None]); isleg&=Rm>.05            # cloth surface everywhere below the belt
gapout=np.where(free,np.take_along_axis(HR,np.maximum(bi-1,0)[:,:,None],2)[:,:,0],0); bel2=ZZ<sn[:,None]+.006; SEP=np.where(mask&bel2,np.where(free,(bv+gapout)/2,P1+.0012),.27); ed=(DD>95)&(DD<165)&(ZZ>sn[:,None]-.004)&(ZZ<sn[:,None]+.006); jj_=np.clip(((sn-.007-Y0)*1000).astype(int),0,NZ-1); SEP=np.where(ed,np.minimum(SEP,RF[np.arange(NA),jj_][:,None]+.0012),SEP); T('cloth behind teeth/bag: free %d, touching %d cells'%(free.sum(),(mask&bel&~free&(ZZ>.72)).sum()))
import cv2; vis=cv2.normalize(np.where(ZZ>.72,RF,np.nan_to_num(RF))-gaussian_filter(RF,(40,14)),None,0,255,cv2.NORM_MINMAX).astype('u1'); vis=cv2.cvtColor(vis.T[::-1],cv2.COLOR_GRAY2BGR); ff=(mask&bel&~free).T[::-1]; vis[ff]=vis[ff]//2+[0,0,120]
for i in range(NA): y=NZ-1-int((sn[i]-Y0)*1000); vis[max(0,y-1):y+1,i]=(0,255,255)
cv2.imwrite('look/skirtmap.png',vis)
CL=np.where(isleg,.21,0)
Rsm=gaussian_filter(np.where(ZZ<=sn[:,None],RF,np.nan_to_num(P1)),(8,6),mode=('wrap','nearest'))
wr=lambda A:np.concatenate([A[-1:],A,A[:1]]); ga=np.arange(-1,NA+1)/NA*2*np.pi-np.pi; fsep=RGI((ga,zz),wr(SEP),method='nearest',bounds_error=False,fill_value=None); Rsm=np.where(isleg,.21,Rsm); frf=RGI((ga,zz),wr(Rsm),bounds_error=False,fill_value=None); fcut=lambda a:np.interp(a,ga,np.r_[sn[-1],sn,sn[0]])
# notch in the hem at the right thigh: there the leg runs straight into the cloth, so the split follows that meeting line and the leg dives under the cloth gradually
SX,SY=[-75,-69,-66,-63.7,-60,-57,-52.5,-49,-46,-43,-40,-36,-32],[.55,.652,.662,.671,.6875,.6905,.688,.684,.686,.684,.672,.64,.55]
ss=lambda u:(lambda q:q*q*(3-2*q))(np.clip(u,0,1)); G0=g-.0038*ss((DD+74)/6)*ss((-47-DD)/5)*(1-ss((ZZ-hem[:,None])/.028)); fg=RGI((ga,zz),wr(G0),bounds_error=False,fill_value=None)
# ---- 2. hips and upper legs
ax_=lambda y:np.interp(y,[.42,.50,.58,.66,.95],[.112,.107,.100,.098,.098]); az_=lambda y:np.interp(y,[.42,.54,.66,.95],[-.003,0,.008,.010]); legs={}
nphi=360
for sg in(1,-1):
    k=(tr[:,:,0]*sg>-.005).all(1)&(tr[:,:,1].min(1)<.80); q=tr[k]; lx=q[:,:,0]-sg*ax_(q[:,:,1]); lz=q[:,:,2]-az_(q[:,:,1]); ph=np.arctan2(lx,lz); ph=np.where((np.ptp(ph,1)>np.pi)[:,None]&(ph<0),ph+2*np.pi,ph); rl=np.hypot(lx,lz); kk=rl.min(1)>.02
    h=raster(np.stack([(ph[kk]+np.pi)/(2*np.pi)*nphi,(q[kk][:,:,1]-Y0)*500],-1),rl[kk],nphi*2,200); h[:,0]%=nphi; A=np.full((nphi,200),9.); np.minimum.at(A,(h[:,0].astype(int),h[:,1].astype(int)),h[:,2])
    p=np.arange(nphi)/nphi*2*np.pi-np.pi; y=Y0+np.arange(200)/500; PP,YY=np.meshgrid(p,y,indexing='ij'); x=sg*ax_(YY)+A*np.sin(PP); z=az_(YY)+A*np.cos(PP); rb=np.hypot(x,z-CZ); a=np.arctan2(x,z-CZ); lim=frf(np.stack([a,YY],-1).reshape(-1,2)).reshape(A.shape)
    kn=(A<.12)&((rb<lim-.0065)|(YY<.50))&(YY<.735)&(x*sg>.001); med=median_filter(np.where(kn,A,.075),(9,5),mode='nearest'); kn&=np.abs(A-med)<.004
    ref=np.array([np.median(A[i][(y>.60)&(y<.66)&kn[i]]) if ((y>.60)&(y<.66)&kn[i]).sum()>4 else np.nan for i in range(nphi)]); ok=~np.isnan(ref); ref=np.interp(np.arange(nphi),np.where(ok)[0],ref[ok],period=nphi); ref=gaussian_filter(ref,6,mode='wrap')
    da=np.degrees(a); see=(da>-77)&(da<-25)&(YY<np.interp(da,SX,SY))&(A<.13)&(sg<0)&(np.abs(PP)<1.3); kn|=see; kn&=(YY<.60)|see|(np.abs(A-ref[:,None])<.0045); top=YY>.76; Af=inpaint(np.where(top,ref[:,None],np.where(kn,A,0)),kn|top,True); ex=np.zeros(nphi); yt=np.full(nphi,.70)
    for i in np.where((see&(YY>.64)).any(1))[0]: j=np.where(see[i])[0].max(); ex[i]=A[i,j]-ref[i]; yt[i]=y[j]
    ex_=gaussian_filter(ex,2,mode='wrap')[:,None]*(1-ss((YY-yt[:,None])/.05))*(YY>.64); Af=np.where(kn,Af,np.clip(Af,ref[:,None]-.004+np.minimum(ex_,0),ref[:,None]+.0025)); Af=np.where(~kn&(YY>yt[:,None])&(ex[:,None]!=0),ref[:,None]+ex_,Af); sm=gaussian_filter(Af,(3,4),mode=('wrap','nearest')); Af=np.where(binary_dilation(~kn,iterations=2),sm,Af); legs[sg]=(RGI((np.r_[p[0]-(p[1]-p[0]),p,np.pi],y),np.vstack([Af[-1:],Af,Af[:1]]),bounds_error=False,fill_value=None),); T('leg %+d known %.0f%% below .70, ref radius %.3f-%.3f'%(sg,100*kn[:,y<.70].mean(),ref.min(),ref.max()))
def body(x,y,z):                          # <0 inside the hidden hips and legs
    P=np.stack([np.arctan2(x,z-CZ),y],-1); rb=np.hypot(x,z-CZ); lim=frf(P); ds=[]
    for sg in(1,-1):
        lx=x-sg*ax_(y); lz=z-az_(y); ds.append(np.hypot(lx,lz)-legs[sg][0](np.stack([np.arctan2(lx,lz),y],-1)))
    k=.012*np.clip((y-.66)/.06,0,1)+1e-6; a,b=ds; h=np.clip(.5+.5*(b-a)/k,0,1); dA=b*(1-h)+a*h-k*h*(1-h); u=np.clip((y-.71)/.15,0,1); w=u*u*(3-2*u); dB=rb-(lim-fg(P)); d_=dA*(1-w)+dB*w; return np.where(y>.60,np.maximum(d_,dB),d_)
def grid(x0,x1,y0,y1,z0,z1,h): return [np.arange(a,b+h/2,h) for a,b in((x0,x1),(y0,y1),(z0,z1))]
def solid(fn,G,h,lev=0):
    X=np.stack(np.meshgrid(*G,indexing='ij'),-1).reshape(-1,3); A=np.concatenate([fn(*c.T) for c in np.array_split(X,12)]).reshape([len(a) for a in G]); A[[0,-1]]=A[:,[0,-1]]=np.maximum(A[:,[0,-1]],h); A[[0,-1]]=np.maximum(A[[0,-1]],h); A[:,:,[0,-1]]=np.maximum(A[:,:,[0,-1]],h); return A
def mcs(A,G,h,lev=0):
    v,f,_,_=marching_cubes(A,lev); v=v*h+[a[0] for a in G]; q=mf(v,f[:,::-1]); 
    if q.volume()<0: q=mf(v,f)
    return q
h=.002; G=grid(-.20,.20,.425,.915,-.16,.18,h); X=np.stack(np.meshgrid(*G,indexing='ij'),-1).reshape(-1,3); near_=np.concatenate([body(*c.T) for c in np.array_split(X,16)]); an=np.arctan2(X[:,0],X[:,2]-CZ); topcap=X[:,1]-(fcut(an)+.008); BF=near_.reshape([len(a) for a in G]); TC=topcap.reshape(BF.shape); T('body field')
def lev(o,cap=True):
    A=BF-o; A=np.maximum(A,TC) if cap else A.copy()
    for i in range(3): sl=[slice(None)]*3; sl[i]=[0,-1]; A[tuple(sl)]=np.maximum(A[tuple(sl)],h)
    return mcs(A,G,h)
HB=lev(-.0003); Hp=lev(.0009,False); Hs=lev(.0025,False); wb=M.Manifold.cube((.115,.052,.09)).translate((-.165,.655,.05)); Hs=(Hs-wb)+(lev(.0011,False)^wb); T(('hips',HB.status(),Hp.status(),Hs.status(),[round(q.volume()*1e6) for q in HB.decompose()]))
# ---- 3. the cloth region: below the belt, inside the dividing surface to teeth and bag
na,ny=721,300
def shell_solid(rad,ylow):                 # star-shaped solid around the body axis: radius rad(angle,height), top = belt edge
    a=np.linspace(-np.pi,np.pi,na)[:-1]; u=np.linspace(0,1,ny); A,U=np.meshgrid(a,u); Yt=fcut(A); Yv=ylow+(Yt-ylow)*U; Rv=rad(np.stack([A,Yv],-1).reshape(-1,2)).reshape(A.shape); v=np.c_[(Rv*np.sin(A)).ravel(),Yv.ravel(),(CZ+Rv*np.cos(A)).ravel()]
    n=na-1; ii=np.arange(ny*n).reshape(ny,n); jj=np.roll(ii,-1,1); fr=np.r_[np.c_[ii[:-1].ravel(),jj[:-1].ravel(),jj[1:].ravel()],np.c_[ii[:-1].ravel(),jj[1:].ravel(),ii[1:].ravel()]]
    # top as rings towards the axis (height of the edge kept along each direction)
    rings=[ii[-1]]; vs=[v]; base=len(v)
    for q in(.8,.6,.4,.2): vs.append(np.c_[Rv[-1]*q*np.sin(a),Yt[-1]*1.0,CZ+Rv[-1]*q*np.cos(a)]); rings.append(np.arange(base,base+n)); base+=n
    vs.append([[0,Yt[-1].mean(),CZ],[0,ylow,CZ]]); ct,cb=base,base+1
    for p,q in zip(rings[:-1],rings[1:]): pj,qj=np.roll(p,-1),np.roll(q,-1); fr=np.r_[fr,np.c_[p,pj,qj],np.c_[p,qj,q]]
    q=rings[-1]; fr=np.r_[fr,np.c_[q,np.roll(q,-1),0*q+ct],np.c_[np.roll(ii[0],-1),ii[0],0*q+cb]]; vv=np.vstack(vs); m=trimesh.Trimesh(vv,fr,process=False)
    if m.volume<0: m.faces=m.faces[:,::-1]
    q=mf(m.vertices,m.faces); assert m.is_watertight and q.volume()>0,(q.status(),q.volume()); return q
Zone=shell_solid(fsep,.43); O=mf(V,F); S0=(O^Zone)-Hp; ps=sorted(S0.decompose(),key=lambda q:-q.volume()); T(('zone',Zone.status(),'pieces',[(round(q.volume()*1e6,2),[round(float(v),2) for v in q.bounding_box()]) for q in ps[:10]]))
# keep cloth, give back slivers that belong to the legs
cl=[ps[0]]
Cloth=M.Manifold.batch_boolean(cl,M.OpType.Add) if len(cl)>1 else cl[0]; T(('cloth pieces kept',len(cl),'volume cm3',round(Cloth.volume()*1e6)))
Girl=(O-Cloth)+HB; gp=sorted(Girl.decompose(),key=lambda q:-q.volume())
cr=[q for q in gp if q.volume()<1e-6]; gp=[q for q in gp if q.volume()>=1e-6]; Girl=M.Manifold.batch_boolean(gp,M.OpType.Add); Cloth=M.Manifold.batch_boolean([Cloth]+cr,M.OpType.Add); T(('crumbs moved to the cloth',len(cr),'cm3',round(sum(q.volume() for q in cr)*1e6,3))); T(('girl parts',[(round(q.volume()*1e6,3),[round(float(v),2) for v in q.bounding_box()]) for q in gp[:10]]))
# ---- 4. hollow the cloth where it was solid
Sk=Cloth-Hs; vO=V[(V[:,1]>.42)&(V[:,1]<.95)&(np.abs(V[:,0])<.25)]; m=trimesh.Trimesh(V,F,process=False); nO=m.vertex_normals[(V[:,1]>.42)&(V[:,1]<.95)&(np.abs(V[:,0])<.25)]
a=np.arctan2(vO[:,0],vO[:,2]-CZ); keep=(nO[:,1]>-.35)&(np.hypot(vO[:,0],vO[:,2]-CZ)<=fsep(np.stack([a,vO[:,1]],-1))+.0004)&(body(*vO.T)>.0025); air=vO[keep]
nk=nO[keep]; rd=np.c_[air[:,0],0*air[:,0],air[:,2]-CZ]; rd/=np.linalg.norm(rd,axis=1)[:,None]; outw=(nk*rd).sum(1)>.15; dn=cKDTree(air[outw]).query(air,distance_upper_bound=.02)[0]; air=air[outw|(dn<.0062)]
i,j=np.where(mask&bel&~free&(ZZ>.72)); a=np.radians(deg[i]); air=np.vstack([air,np.c_[P1[i,j]*np.sin(a),zz[j],CZ+P1[i,j]*np.cos(a)]]); T('air points %d'%len(air))
h2=.0015; G2=grid(-.215,.215,.56,.905,-.15,.17,h2); X=np.stack(np.meshgrid(*G2,indexing='ij'),-1).reshape(-1,3).astype(np.float32); an=np.arctan2(X[:,0],X[:,2]-CZ); rb=np.hypot(X[:,0],X[:,2]-CZ); lim=frf(np.stack([an,X[:,1]],-1)); cand=(rb<lim+.002)&(rb>lim-.075); D=np.full(len(X),t-.05,np.float32); D[rb>=lim+.002]=t
dd,_=cKDTree(air).query(X[cand],workers=4,distance_upper_bound=.02); dd=np.minimum(dd,.02); D[cand]=t-dd                                     # <0 = deeper than the cloth is thick
D=D.reshape([len(a) for a in G2]); D=gaussian_filter(D,.8)
for i in range(3): sl=[slice(None)]*3; sl[i]=[0,-1]; D[tuple(sl)]=np.maximum(D[tuple(sl)],h2)
Core=mcs(D,G2,h2); T(('core',Core.status(),round(Core.volume()*1e6)))
Sk=Sk-Core-M.Manifold.cube((.09,.065,.0775)).translate((-.045,.735,.03)); sp_=sorted(Sk.decompose(),key=lambda q:-q.volume()); T(('skirt parts',[(round(q.volume()*1e6,3),[round(float(v),2) for v in q.bounding_box()]) for q in sp_[:12]]))
sp_=[q for q in sp_ if q.volume()>1e-5]; Sk=M.Manifold.batch_boolean(sp_,M.OpType.Add) if len(sp_)>1 else sp_[0]
from scipy.sparse import coo_matrix,diags
kdO=cKDTree(V)
def soften(q,sel,rings,it):               # smooth only newly made surface (and a few points around it), inside the region sel
    v,f=tomesh(q); E=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0); n=len(v); A=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); P=diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    new=kdO.query(v,distance_upper_bound=1e-3)[0]>2e-6; w=(new&sel(v)).astype(float)
    for _ in range(rings): w=np.where(w>0,1,(A@w>0).astype(float))
    w*=sel(v); w=.5*w[:,None]
    for i in range(it): d1=w*(P@v-v); v=v+d1; v=v-1.04*w*(P@v-v)*(i%2)
    return v,f,int((w>0).sum())
def ang(v): return np.degrees(np.arctan2(v[:,0],v[:,2]-CZ))
def hidden_leg(v): a=ang(v); return (v[:,1]>.585)&(v[:,1]<np.interp(np.radians(a),ga,np.r_[sn[-1],sn,sn[0]])-.0015)&~((a>-80)&(a<-32)&(v[:,1]<np.interp(a,SX,SY)-.002)&(np.hypot(v[:,0],v[:,2]-CZ)>.09))&(np.hypot(v[:,0],v[:,2]-CZ)<frf(np.stack([np.radians(a),v[:,1]],-1))-.0035*fg(np.stack([np.radians(a),v[:,1]],-1))/g)
def foot(v):
    a=ang(v); m_=np.zeros(len(v),bool)
    for p,q_,c,e in box[1:]: m_|=(a>p+1)&(a<q_-1)&(v[:,1]>c+.002)&(v[:,1]<e)
    return m_&(np.hypot(v[:,0],v[:,2]-CZ)>frf(np.stack([np.radians(a),v[:,1]],-1))-.0025)&(v[:,1]<np.interp(np.radians(a),ga,np.r_[sn[-1],sn,sn[0]])-.001)
gv,gf,n1=soften(Girl,hidden_leg,10,110); sv,sf,n2=soften(Sk,foot,2,40); T(('smoothed points: hips',n1,'cloth behind teeth',n2)); np.savez('out/pc_Skirt.npz',V=sv,F=sf); np.savez('out/girl_noskirt.npz',V=gv,F=gf); np.savez('out/skirt_aux.npz',sn=sn)
for n,q in()and(('out/pc_Skirt.npz',Sk),('out/girl_noskirt.npz',Girl)): v,f=tomesh(q); np.savez(n,V=v,F=f)
T('saved')
