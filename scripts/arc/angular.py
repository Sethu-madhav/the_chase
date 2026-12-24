"""Which parts of the girl get which planes. sculpt(name,rest,posed,triangles) -> new points, plane direction per triangle, plane number per triangle (or None = leave as it is)."""
import numpy as np, planes as PL
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
# the planes of the face as portrait artists teach them (right half, mirrored): x sideways, y up, z forward, in cm of the resting head
FACE=[(.2,187,21),(5.2,187,19),(10.4,184,10),(4.2,182.2,20.5),(.2,181,21.5),(.1,176.8,22.5),(1.9,176.2,20.8),(.1,173.3,24.2),(1.7,172.7,22.3),(.5,171.2,23),(2.7,179.2,18.8),(8.8,180.2,15.8),(5.4,174.4,18.8),(4.4,171.6,20),(8.7,173.2,15),(10.6,172,8),(7.9,168.2,14),(1.2,170,21.8),(3.9,168.8,19.4),(.2,164.9,20.3),(.6,162,20.8),(3.2,162.4,18),(6.2,164.4,13.8),(9.2,167,5.5),(1.,159.6,16),(5.,161.,8.),(11,178,4)]
eye=lambda P:np.hypot((np.abs(P[:,0])-5.6)/4.3,(P[:,1]-177.5)/3.1)
def body_k(P):
    x,y,z=P.T; k=np.full(len(P),.95); f=z>11; k*=np.where(f,ss(.80,1.35,eye(P)),1); k*=np.where(f,1-.80*np.exp(-(x/3.9)**4-((y-167.6)/1.9)**4),1); k*=np.where(f,1-.55*np.exp(-(x/2.2)**4-((y-171.6)/.9)**4),1)
    ear=(np.abs(x)>9.3)&(y>168)&(y<184)&(z>-7)&(z<7); k*=np.where(ear,.35,1); k*=np.where(np.abs(x)>73,.75,1); return k
def parts(name,R,T):
    """plane number per triangle and how strongly each point follows (None = leave as it is)"""
    if name=='Girl_Body':
        sz=lambda P:np.where(np.abs(P[:,0])>73,.34,np.where((P[:,1]>157)&(np.abs(P[:,0])<15),.62,1.)); no=lambda P:1.-((P[:,1]>158.5)&(P[:,2]>1)&(np.abs(P[:,0])<12.5)); return PL.groups(R,T,5.6,FACE,True,40,sz,no,near=2.0,most=10**9)[0],body_k(R)
    if name=='Girl_Top' or 'Skirt' in name or name=='Girl_Shorts': return PL.groups(R,T,4.6,(),False,24 if len(T)>9000 else 3,near=1.7)[0],.92
    if 'Wrap' in name or name in('Girl_Strap','Girl_Pouch','Girl_PouchSmall','Girl_Sandals'): return PL.groups(R,T,2.2,(),False,3,near=2.)[0],.85
    if 'SpearTip' in name: return PL.groups(R,T,2.4,(),False,8,near=3.)[0],.95
    if name=='Girl_Beads': return PL.groups(R,T,.75,(),False,2,near=2.)[0],.9
def sculpt(name,R,V,T):
    q=parts(name,R,T)
    if q is None: return None
    Vn,N=PL.cut(R,V,T,q[0],q[1]); return Vn,N,q[0]
def hair(V,T,R,size=5.2,keep=.42):
    """hair as big cut shapes: every strand turns towards the flat plane of its part of the head, a little of its own roundness stays"""
    c,n,a=PL.tris(V.astype(float),T); q=np.floor(c/2.2).astype(np.int64); key=(q[:,0]+500)*1000000+(q[:,1]+500)*1000+q[:,2]+500; u,i=np.unique(key,return_inverse=True); m=np.stack([np.bincount(i,n[:,e]*a) for e in range(3)],1); mid=np.stack([np.bincount(i,c[:,e]*a)/np.bincount(i,a) for e in range(3)],1); A=np.bincount(i,a)
    from_=PL.nrm(m); d=np.linalg.norm(mid[:,None,:]-mid[None],axis=2) if len(u)<6000 else None
    if d is not None: w=np.exp(-(d/3.2)**2)*A[None]; from_=PL.nrm(w@from_)
    X=np.concatenate([from_,mid/(size*2.2)],1).astype(np.float32); w=(A/size**2).astype(np.float32); k=int(np.clip(len(u)/9,20,260)); rng=np.random.default_rng(6); C=np.ascontiguousarray(X[rng.choice(len(X),k,replace=False)]); L=np.empty(len(X),np.int32); X=np.ascontiguousarray(X); PL.LIB.km(len(X),6,PL.p_(X),PL.p_(w),k,PL.p_(C),10,PL.p_(L))
    # one lock keeps one plane for a stretch of its length, so the borders follow the hair and never look like a grid
    r=R[T].mean(1); lock=np.floor(r[:,2]).astype(np.int64)*64+np.floor(r[:,1]/12.+np.modf(np.floor(r[:,2])*.618)[0]).astype(np.int64); _,j=np.unique(lock,return_inverse=True); g=np.stack([np.bincount(j,c[:,e]*a)/np.maximum(np.bincount(j,a),1e-9) for e in range(3)],1); m2=PL.nrm(np.stack([np.bincount(j,from_[i][:,e]*a) for e in range(3)],1)); Y=np.ascontiguousarray(np.concatenate([m2,g/(size*2.2)],1).astype(np.float32)); W=np.ones(len(Y),np.float32); L2=np.empty(len(Y),np.int32); PL.LIB.km(len(Y),6,PL.p_(Y),PL.p_(W),k,PL.p_(C),0,PL.p_(L2)); P=C[:,:3][L2][j]; braid=r[:,2]<.5; ke=np.where(braid,1.,keep)[:,None]
    return PL.nrm(P*(1-ke)+n*ke).astype(np.float32),np.where(braid,0,L2[j]+1)
def apply(me,V,T,N,lab):
    """writes new points (or None), flat normals and the plane number into a Blender mesh; T must be its loop triangles"""
    import bpy
    if V is not None: me.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); me.update()
    n=len(me.loop_triangles); lo=np.empty(n*3,np.int32); me.loop_triangles.foreach_get('loops',lo); po=np.empty(n,np.int32); me.loop_triangles.foreach_get('polygon_index',po); ln=np.zeros((len(me.loops),3),np.float32); ln[lo]=np.repeat(N,3,0); me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool)); me.normals_split_custom_set(ln); pl=np.zeros(len(me.polygons),np.float32); pl[po]=lab+1; q=me.attributes.new('plane','FLOAT','FACE'); q.data.foreach_set('value',pl)
def tri(me): me.calc_loop_triangles(); T=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',T); return T.reshape(-1,3)
def edges(V,T,N,L,least=14):
    """borders between planes that meet at a clear angle: point pairs, the two directions, convex or not"""
    nb=PL.neighbours(T); f,j=np.nonzero((nb>=0)&(nb>np.arange(len(T))[:,None])); g=nb[f,j]; k=(L[f]!=L[g])&((N[f]*N[g]).sum(1)<np.cos(np.radians(least))); f,j,g=f[k],j[k],g[k]; a,b=T[f,j],T[f,(j+1)%3]; c=V[T].mean(1); return dict(a=a.astype(np.int32),b=b.astype(np.int32),pa=V[a],pb=V[b],n1=N[f],n2=N[g],cvx=(((c[g]-c[f])*N[f]).sum(1)<0))
