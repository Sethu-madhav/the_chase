"""two changes to the sculpt, nothing else: the extra finger on each hand goes, the neck gets shorter.   python reshape.py <work> [neck_mm]
reads <work>/{light,full}/shape.npz + Body pictures (shape_dump.py), writes <work>/{light,full}/new.npz + new Body pictures, for shape_apply.py"""
import sys,numpy as np,cv2
from scipy.spatial import cKDTree,Delaunay
from scipy.sparse import coo_matrix,diags,csr_matrix
from scipy.sparse.linalg import splu,spsolve
from scipy.sparse.csgraph import connected_components
W=sys.argv[1]; DROP=float(sys.argv[2])/1000 if len(sys.argv)>2 else .022; ar=np.array; x2=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]; ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
def lap(V,F):                                      # cotangent weights + area per point
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; n=len(V); I=[];J=[];K=[]; A=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    for i,j,k in((0,1,2),(1,2,0),(2,0,1)): u,v=V[F[:,i]]-V[F[:,k]],V[F[:,j]]-V[F[:,k]]; w=np.clip((u*v).sum(1)/np.maximum(np.linalg.norm(np.cross(u,v),axis=1),1e-14),.02,8)/2; I+=[F[:,i],F[:,j]]; J+=[F[:,j],F[:,i]]; K+=[w,w]
    M=coo_matrix((np.concatenate(K),(np.concatenate(I),np.concatenate(J))),shape=(n,n)).tocsr(); m=np.bincount(F.ravel(),np.repeat(A/3,3),n); return diags(ar(M.sum(1)).ravel())-M,np.maximum(m,1e-12)
def fair(V,F,free,it=6):                           # smoothest surface that joins the fixed points with the same slope
    V=V.copy(); f=np.nonzero(free)[0]; g=np.nonzero(~free)[0]
    for _ in range(it): L,m=lap(V,F); B=(L@diags(1/m)@L).tocsr(); V[f]=splu(B[f][:,f].tocsc()).solve(-(B[f][:,g]@V[g]))
    return V
def harm(V,F,known,val):
    L,m=lap(V,F); L=L.tocsr(); f=np.nonzero(~known)[0]; g=np.nonzero(known)[0]; X=np.zeros((len(V),)+val.shape[1:]); X[g]=val[g]; X[f]=splu(L[f][:,f].tocsc()).solve(-(L[f][:,g]@val[g])); return X
def rim(F):                                        # open edges, in order, along the faces' own direction
    e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); S={(a,b) for a,b in e.tolist()}; nx={}
    for a,b in S:
        if (b,a) not in S: assert a not in nx,'rim touches itself'; nx[a]=b
    L=[]
    while nx:
        s=next(iter(nx)); l=[s]; q=nx.pop(s)
        while q!=s: l.append(q); q=nx.pop(q)
        L.append(l)
    return L
CUT=ar([(.581,.0458),(.60,.0484),(.62,.0508),(.64,.0533),(.655,.0562)])   # seen from above: where the outer edge of the hand is cut off (mirrored for the right hand)
def hand(V,F,UV,M,img,sg,ver,ref):
    S=img['color'].shape[0]; X=V[:,0]*sg; Y=V[:,1]; near=(X>.55)&(V[:,2]>1.12)&(V[:,2]<1.28); c=near&(X>CUT[0,0])&(Y>np.interp(X,CUT[:,0],CUT[:,1])+np.maximum(X-.655,0)*.35); kill=c[F].any(1)
    keep=~kill; n,cc=connected_components(coo_matrix((np.ones(keep.sum()*3),(F[keep][:,[0,1,2]].ravel(),F[keep][:,[1,2,0]].ravel())),shape=(len(V),)*2),directed=False)
    big=np.argmax(np.bincount(cc[F[keep][:,0]])); fk=np.nonzero(keep)[0]; small=(cc[F[fk][:,0]]!=big)&near[F[fk][:,0]]; keep[fk[small]]=False
    while True:                                    # no lonely corner faces along the cut
        e=np.sort(np.vstack([F[keep][:,[0,1]],F[keep][:,[1,2]],F[keep][:,[2,0]]]),1); u,i,k=np.unique(e,axis=0,return_inverse=True,return_counts=True); op=(k[i.ravel()]==1).reshape(3,-1).sum(0); bad=(op>=2)&near[F[keep][:,0]]
        if not bad.any(): break
        keep[np.nonzero(keep)[0][bad]]=False
    loc=np.nonzero(keep&near[F].all(1))[0]; e=rimlocal(F,keep,near); loop=max(e,key=len); print(ver,'LR'[sg<0],'faces off',(~keep).sum(),'rim',[len(x) for x in e]); assert len(e)==1
    P=V[loop]; ctr=P.mean(0); U,Sg,Vt=np.linalg.svd(P-ctr); N=Vt[2]; N=N*np.sign(N[1]); E1=Vt[0]; E2=np.cross(N,E1); q=np.c_[(P-ctr)@E1,(P-ctr)@E2]; el=np.linalg.norm(P-np.roll(P,1,0),axis=1).mean()*(1. if ver=='full' else .62)
    if ver=='light': pass
    lo,hi=q.min(0),q.max(0); gx,gy=np.meshgrid(np.arange(lo[0],hi[0],el),np.arange(lo[1],hi[1],el*.866)); gx=gx+(np.arange(len(gx))%2)[:,None]*el/2; g=np.c_[gx.ravel(),gy.ravel()]; poly=(q*1e6).astype(np.float32).reshape(-1,1,2); g=ar([p for p in g if cv2.pointPolygonTest(poly,(float(p[0]*1e6),float(p[1]*1e6)),True)>el*.55e6]).reshape(-1,2)
    al=np.vstack([q,g]); T=Delaunay(al).simplices; cen=al[T].mean(1); T=T[[cv2.pointPolygonTest(poly,(float(p[0]*1e6),float(p[1]*1e6)),False)>0 for p in cen]]
    a2=x2(al[T[:,1]]-al[T[:,0]],al[T[:,2]]-al[T[:,0]]); T=T[np.abs(a2)>1e-14]; nl=len(loop); nv=len(V); ids=np.r_[loop,np.arange(nv,nv+len(g))]; have={(a,b) for a,b in zip(loop,loop[1:]+loop[:1])}; T=ids[T]
    f0=[(a,b) for t in T.tolist() for a,b in((t[0],t[1]),(t[1],t[2]),(t[2],t[0]))]; same=sum(x in have for x in f0); T=T[:,::-1] if same>len(loop)/2 else T
    V=np.vstack([V,ctr+g@ar([E1,E2])]); Fn=np.vstack([F[keep],T]); UVn=np.concatenate([UV[keep],np.zeros((len(T),3,2),UV.dtype)]); Mn=np.r_[M[keep],np.ones(len(T),M.dtype)]; new=np.r_[np.zeros(keep.sum(),bool),np.ones(len(T),bool)]; r=rimlocal(Fn,np.ones(len(Fn),bool),np.r_[near,np.ones(len(g),bool)]); assert not r,('still open',[len(x) for x in r])
    # smooth join: new points and a strip of the old skin around them
    d=cKDTree(V[loop]).query(V)[0]; d[len(near):]=0; wd=.0075-.0050*ss(.630,.655,V[:,0]*sg); free=(d<wd)&(V[:,0]*sg>.577)&np.r_[near,np.ones(len(g),bool)]; z=(d<.03)&np.r_[near,np.ones(len(g),bool)]; fl=np.nonzero(z[Fn].all(1))[0]; u,i=np.unique(Fn[fl],return_inverse=True); f=i.reshape(-1,3); v=fair(V[u],f,free[u])
    if ref is not None: v2,_=closest(ref,v); v=np.where(free[u][:,None],v2,v)
    V[u]=v; print('   strip points',free[u].sum(),'new points',len(g),'edge %.2f mm'%(el*1000))
    # paint: the strip gets its own place in the picture, colours run on from the skin around it
    ff=np.nonzero((d[Fn]<.0085).all(1)&(V[Fn][:,:,0]*sg>.5735).all(1)&np.r_[near,np.ones(len(g),bool)][Fn].all(1)|new)[0]; k_,cc=connected_components(coo_matrix((np.ones(len(ff)*3),(Fn[ff][:,[0,1,2]].ravel(),Fn[ff][:,[1,2,0]].ravel())),shape=(len(V),)*2),directed=False); ff=ff[cc[Fn[ff][:,0]]==np.argmax(np.bincount(cc[Fn[ff][:,0]]))]
    while True:                                    # one clean outer rim
        try: R=rim(Fn[ff]); break
        except AssertionError: e=Fn[ff]; ec=np.vstack([e[:,[0,1]],e[:,[1,2]],e[:,[2,0]]]); s=set(map(tuple,ec.tolist())); o=[a for a,b in s if (b,a) not in s]; o_,k=np.unique(o,return_counts=True); ff=ff[~(np.isin(Fn[ff],o_[k>1]).any(1))|new[ff]]
    u,i=np.unique(Fn[ff],return_inverse=True); f=i.reshape(-1,3); R=sorted(rim(f),key=len); assert len(R)==1,[len(x) for x in R]; R=R[0]; pu=V[u]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pu[R+[R[0]]],axis=0),axis=1))]; an=2*np.pi*s[:-1]/s[-1]; kn=np.zeros(len(u),bool); kn[R]=True; val=np.zeros((len(u),2)); val[R]=np.c_[np.cos(an),np.sin(an)]
    E=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); Ad=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(u),)*2).tocsr(); Ad=((Ad+Ad.T)>0).astype(float); Lu=(diags(ar(Ad.sum(1)).ravel())-Ad).tocsr(); fi,gi=np.nonzero(~kn)[0],np.nonzero(kn)[0]; uv=val.copy(); uv[fi]=splu(Lu[fi][:,fi].tocsc()).solve(-(Lu[fi][:,gi]@val[gi]))
    if x2(uv[f[:,1]]-uv[f[:,0]],uv[f[:,2]]-uv[f[:,0]]).mean()<0: uv[:,0]*=-1
    r_=S//96; pad=max(4,S//512); box=freebox(Fn,UVn,Mn,ff,S,img['taken'],2*(r_+pad)+2); img['taken'].append((*box,2*(r_+pad)+2)); cx=ar(box)+r_+pad+1; px=uv*r_+cx
    out={}
    old=(~new[ff]); co=np.full((len(u),2),-1.); ow=u[f[old]]; co[f[old].ravel()]=(UVn[ff][old].reshape(-1,2)*[S,-S]+[0,S])
    for nm_ in('color','rough'):
        I=img[nm_]; q=I.shape[0]/S; c_=np.zeros((len(u),3)); smp=cv2.GaussianBlur(I,(0,0),1.2*max(1,q*S/4096)) if nm_=='color' else I; xy=np.clip((co[R]*q).astype(int),0,I.shape[0]-1)
        c0=smp[xy[:,1],xy[:,0]].astype(float); o_=co[R][:,0]>=0; i_=np.nonzero(o_)[0]; c0=np.stack([np.interp(np.arange(len(R)),np.r_[i_-len(R),i_,i_+len(R)],np.tile(c0[i_,j],3)) for j in range(3)],1); assert o_.mean()>.8,o_.mean(); k=max(1,len(R)//40); w=np.exp(-.5*(np.arange(-3*k,3*k+1)/k)**2); w/=w.sum(); cm=np.stack([np.convolve(np.r_[c0[-3*k:,j],c0[:,j],c0[:3*k,j]],w,'valid') for j in range(3)],1); c_[R]=c0; C1=harm(pu,f,kn,c_); out[nm_]=C1; paint(I,px*q,f,C1,int(cx[0]*q),int(cx[1]*q),int((r_+pad)*q))
    G=img['gold']; b=ar(box); w_=2*(r_+pad)+2; G[b[1]:b[1]+w_,b[0]:b[0]+w_]=0
    UVn[ff]=((px[f]-[0,S])/[S,-S]).astype(np.float32); print('   paint place',box,'size',w_,'colour',out['color'].mean(0).round()); return V,Fn,UVn,Mn,new,u[~kn]
def rimlocal(F,keep,near):
    f=F[keep]; f=f[near[f].any(1)]; e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); s=set(map(tuple,e.tolist())); nx={}
    for a,b in s:
        if (b,a) not in s and near[a] and near[b]: assert a not in nx,'cut touches itself'; nx[a]=b
    L=[]
    while nx:
        a=next(iter(nx)); l=[a]; q=nx.pop(a); ok=True
        while q!=a:
            if q not in nx: ok=False; break
            l.append(q); q=nx.pop(q)
        if ok: L.append(l)
    return L
def freebox(F,UV,M,skip,S,taken,w):                # an empty square in the Body picture
    occ=np.zeros((S//2,S//2),np.uint8); k=M==1; k[skip]=False; T=np.round((UV[k]*[S,-S]+[0,S])/2*16).astype(np.int32); cv2.fillPoly(occ,[t for t in T[:0]],1)
    for t in T: cv2.fillConvexPoly(occ,t,1,shift=4)
    for x,y,s in taken: occ[y//2:(y+s)//2+1,x//2:(x+s)//2+1]=1
    occ=cv2.dilate(occ,np.ones((9,9),np.uint8)); occ[:4]=occ[-4:]=1; occ[:,:4]=occ[:,-4:]=1; I=cv2.integral(occ); h=w//2+2; sm=I[h:,h:]-I[:-h,h:]-I[h:,:-h]+I[:-h,:-h]; y,x=np.nonzero(sm==0); assert len(y),'no room'; j=len(y)//2; return int(x[j]*2),int(y[j]*2)
def paint(I,px,f,C,cx,cy,r):
    x0,y0=cx-r,cy-r; n=2*r; gx,gy=np.meshgrid(np.arange(n)+x0+.5,np.arange(n)+y0+.5); G=np.c_[gx.ravel(),gy.ravel()]; best=np.full(len(G),-9.); col=np.zeros((len(G),3)); ct=px[f].mean(1); _,J=cKDTree(ct).query(G,k=min(12,len(ct)),workers=8)
    for k in range(J.shape[1]):                    # inside its triangle, or the closest one
        t=px[f[J[:,k]]]; a,b,c=t[:,0],t[:,1],t[:,2]; D=x2(b-a,c-a); D=np.where(np.abs(D)<1e-9,1e-9,D); w1=x2(G-a,c-a)/D; w2=x2(b-a,G-a)/D; w=np.c_[1-w1-w2,w1,w2]; s=w.min(1); m=s>best; best[m]=s[m]; ww=np.clip(w,0,1); ww/=ww.sum(1,keepdims=True); col[m]=np.einsum('ij,ijk->ik',ww[m],C[f[J[m,k]]])
    I[y0:y0+n,x0:x0+n]=np.clip(np.round(col),0,255).astype(np.uint8).reshape(n,n,3)
def closest(ref,p):
    import trimesh
    V,F=ref; k=(np.abs(V[F][:,:,0])>.52).all(1)&(V[F][:,:,2]>1.1).all(1); q,d,i=trimesh.proximity.closest_point(trimesh.Trimesh(V,F[k],process=False),p); return q,d
AX=ar([0,-.14,.99]); AX/=np.linalg.norm(AX); D=-AX*DROP          # the head slides down along the neck
def neck_share(V,F,skin):                          # 0 = body, 1 = head, in between along the neck
    x,y,z=V.T; top=1.326+.35*(y+.03); bot=1.243+.33*(y+.04); one=(z>top)&(z>1.27)&(np.abs(x)<.13); one&=(np.abs(x)<.0635)|(z>1.36)
    box=(np.abs(x)<.062)&(z>bot)&(z<top)&(y>-.075)&(y<.075)&skin; f=box[F].any(1); return one,box
def neck(full):
    V,F,skin,head=full; one,box=neck_share(V,F,skin); f=F[box[F].any(1)]; u,i=np.unique(f,return_inverse=True); f=i.reshape(-1,3); fx=~box[u]; v=V[u]; L,m=lap(v,f); L=L.tocsr(); g=np.nonzero(fx)[0]; q=np.nonzero(~fx)[0]; val=one[u].astype(float)
    B=(L@diags(1/m)@L).tocsr()*4e-5+L                # mostly even squeeze, soft at both ends
    X=val.copy(); X[q]=splu(B[q][:,q].tocsc()).solve(-(B[q][:,g]@val[g])); t=one.astype(float); t[u]=np.clip(X,0,1)
    z=np.nonzero((V[:,2]>1.22)&(V[:,2]<1.40)&(np.abs(V[:,0])<.10))[0]; return even(V[z],t[z],V,t)
def even(P,tp,V,t,sig=.004):                       # the same move for everything in one place, so that skins lying on each other stay in order
    T=cKDTree(P); k=np.nonzero((V[:,2]>1.225)&(V[:,2]<1.395)&(np.abs(V[:,0])<.09))[0]; out=t.copy(); dd,j=T.query(V[k],k=400,distance_upper_bound=3*sig,workers=8); ok=np.isfinite(dd); w=np.where(ok,np.exp(-.5*(np.where(ok,dd,0)/sig)**2),0); out[k]=(w*tp[np.where(ok,j,0)]).sum(1)/w.sum(1); return out
if __name__=='__main__':
    lab=np.load(f'{W}/rig/lab0.npz'); nm=[str(x) for x in lab['names']]; R={}; ref=None; LV=None
    d0=np.load(f'{W}/light/shape.npz')['V_Girl']
    for ver in('full','light'):
        d=np.load(f'{W}/{ver}/shape.npz'); V,F,UV,M=d['V_Girl'].copy(),d['F_Girl'],d['UV'],d['M']; n0=len(V); img={k:cv2.imread(f'{W}/{ver}/Body_{k}.'+('png' if k=='gold' else 'jpg'),cv2.IMREAD_UNCHANGED) for k in('color','rough','gold')}; img['taken']=[]; print(ver,{k:i.shape for k,i in img.items() if k!='taken'}); L=lab['L'][cKDTree(d0).query(V,workers=8)[1]] if ver=='full' else lab['L'].copy(); V0=V.copy()
        for sg in(1,-1): V,F,UV,M,new,strip=hand(V,F,UV,M,img,sg,ver,ref)
        if ver=='full': ref=(V.copy(),F.copy())
        L=np.r_[L,np.full(len(V)-n0,nm.index('skin'))]; used=np.zeros(len(V),bool); used[F]=True; gone=~used; print('   loose points before',(np.bincount(d['F_Girl'].ravel(),minlength=n0)==0).sum(),'dropped',gone.sum()); m=np.cumsum(used)-1; F=m[F]; Vh=V[used]; L=L[used]; src=np.r_[np.arange(n0),np.full(len(V)-n0,-1)][used]
        if ver=='full': skin=(L==nm.index('skin')); t=neck((Vh,F,skin,None)); T=cKDTree(Vh); tf=t
        else: dd,j=T.query(Vh,k=6,workers=8); w=1/(dd+2e-4); t=(tf[j]*w).sum(1)/w.sum(1)
        Vn=Vh+t[:,None]*D; out=dict(V=Vn,F=F,UV=UV,M=M,L=L,t=t,V0=Vh,src=src,D=D); np.savez(f'{W}/{ver}/new.npz',**out)
        if ver=='light': np.savez(f'{W}/rig/lab.npz',L=L,names=lab['names'])
        cv2.imwrite(f'{W}/{ver}/new_color.jpg',img['color'],[cv2.IMWRITE_JPEG_QUALITY,95]); cv2.imwrite(f'{W}/{ver}/new_rough.jpg',img['rough'],[cv2.IMWRITE_JPEG_QUALITY,95]); cv2.imwrite(f'{W}/{ver}/new_gold.png',img['gold']); mv=np.abs(Vh-V0[np.maximum(src,0)]).max(1)*(src>=0); print('   points',n0,'->',len(Vn),'moved by hand repair',(mv>1e-6).sum(),'share in neck',((t>.001)&(t<.999)).sum())
