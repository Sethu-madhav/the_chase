"""small tools for building the girl (body space: x = her left, y = up, z = front, 200 units tall)"""
import bpy,math,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); lin=lambda c:np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4); rgb=lambda *c:lin(np.array(c)/255.); mix=lambda a,b,t:a*(1-t)+b*t
_PT=np.random.default_rng(1).permutation(512); _GR=nrm(np.random.default_rng(2).normal(size=(512,3)))
def _perlin(P):
    i=np.floor(P).astype(np.int64); f=P-i; u=f*f*f*(f*(f*6-15)+10); r=np.zeros(P.shape[:-1])
    for a in (0,1):
        for b in (0,1):
            for c in (0,1): h=_PT[(_PT[(_PT[(i[...,0]+a)&511]+i[...,1]+b)&511]+i[...,2]+c)&511]; d=f-[a,b,c]; r+=(_GR[h]*d).sum(-1)*np.where(a,u[...,0],1-u[...,0])*np.where(b,u[...,1],1-u[...,1])*np.where(c,u[...,2],1-u[...,2])
    return r
def noise3(P,f,seed):
    """cloudy noise, about -1..1; f = how fine"""
    P=np.asarray(P,float)*f*.30+seed*17.31; return 1.9*(_perlin(P)+.5*_perlin(P*2.03+5.1)+.25*_perlin(P*4.1+9.7))
def grid(nu,nv,wrap=False): k=np.arange(nv if wrap else nv-1); a=np.arange(nu-1)[:,None]*nv; j=(k+1)%nv; return np.stack([a+k,a+j,a+nv+j,a+nv+k],-1).reshape(-1,4)
def normals(V,F):
    V=np.asarray(V,float); fn=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); return nrm(np.stack([sum(np.bincount(F[:,k],fn[:,j],len(V)) for k in range(4)) for j in range(3)],1))
class Rig: arm=None; ALL=[]; AI={}; P='mixamorig:'
def one(n,b): w=np.zeros((n,len(Rig.ALL))); w[:,Rig.AI[b]]=1; return w
MATS={}
def mat(name,rough,spec=.3,bump=None,sub=0.,sheen=0.,aniso=0.):
    """colour from the 'col' attribute; bump = [(scale xyz, strength, detail)...] in the mesh's own rest space ('rest' attribute)"""
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; N=t.nodes.new; L=t.links.new; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); a=N('ShaderNodeAttribute'); a.attribute_name='col'; L(a.outputs['Color'],b.inputs['Base Color']); b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec
    if sub: b.inputs['Subsurface Weight'].default_value=sub; b.inputs['Subsurface Radius'].default_value=(1.,.32,.18); b.inputs['Subsurface Scale'].default_value=.7
    if sheen: b.inputs['Sheen Weight'].default_value=sheen; b.inputs['Sheen Roughness'].default_value=.6
    if aniso: b.inputs['Anisotropic'].default_value=aniso
    if bump:
        r=N('ShaderNodeAttribute'); r.attribute_name='rest'; prev=None
        for sc,k,dt in bump:
            mp=N('ShaderNodeMapping'); mp.inputs['Scale'].default_value=sc; L(r.outputs['Vector'],mp.inputs['Vector']); n=N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1.; n.inputs['Detail'].default_value=dt; L(mp.outputs[0],n.inputs['Vector']); u=N('ShaderNodeBump'); u.inputs['Strength'].default_value=k; u.inputs['Distance'].default_value=.12; L(n.outputs[0],u.inputs['Height'])
            if prev: L(prev.outputs[0],u.inputs['Normal'])
            prev=u
        L(prev.outputs[0],b.inputs['Normal'])
    MATS[name]=m; return m
def obj(name,V,F,C,W,m,N=None,rest=None,attrs=None,rig=True):
    me=bpy.data.meshes.new(name); Fs=F if isinstance(F,list) else [F]; V=np.asarray(V,np.float32); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); li=np.concatenate([np.asarray(f).ravel() for f in Fs]).astype(np.int32); sz=np.concatenate([np.full(len(f),np.asarray(f).shape[1]) for f in Fs]); me.loops.add(len(li)); me.loops.foreach_set('vertex_index',li); me.polygons.add(len(sz)); me.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(sz)[:-1]].astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(sz),bool)); me.update(calc_edges=True); c=np.ones((len(V),4),np.float32); c[:,:3]=np.clip(C,0,4); a=me.color_attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel()); a=me.attributes.new('rest','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',np.asarray(V if rest is None else rest,np.float32).ravel())
    for k,v in (attrs or {}).items(): a=me.attributes.new(k,'FLOAT','POINT'); a.data.foreach_set('value',np.asarray(v,np.float32))
    if N is not None: me.normals_split_custom_set_from_vertices(np.asarray(N,np.float32))
    me.materials.append(m); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); o.parent=Rig.arm
    if W is not None:
        W=np.where(W<.008,0,W); W=W/np.maximum(W.sum(1,keepdims=True),1e-9)
        for b in np.where(W.sum(0)>0)[0]:
            g=o.vertex_groups.new(name=Rig.ALL[b]); w=np.round(W[:,b],2)
            for val in np.unique(w[w>0]): g.add(np.where(w==val)[0].tolist(),float(val),'REPLACE')
        md=o.modifiers.new('Armature','ARMATURE'); md.object=Rig.arm
    return o
def subdiv(V,F,W,lv,extra=None):
    """Catmull-Clark; returns verts, quads, weights, extra (all as arrays)"""
    me=bpy.data.meshes.new('t'); Fl=[list(dict.fromkeys(f)) for f in F.tolist()]; me.from_pydata(V.tolist(),[],Fl); cols=[W[:,b] for b in np.where(W.sum(0)>0)[0]]; ub=np.where(W.sum(0)>0)[0]; ex=np.zeros((len(V),0)) if extra is None else extra; A=np.c_[W[:,ub],ex]
    for k in range(A.shape[1]): a=me.attributes.new(f'w{k}','FLOAT','POINT'); a.data.foreach_set('value',A[:,k].astype(np.float32))
    o=bpy.data.objects.new('t',me); bpy.context.scene.collection.objects.link(o); m=o.modifiers.new('s','SUBSURF'); m.levels=m.render_levels=lv; m.boundary_smooth='PRESERVE_CORNERS'; bpy.context.view_layer.update(); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); n=len(e.vertices); v=np.empty(n*3,np.float32); e.vertices.foreach_get('co',v); li=np.empty(len(e.loops),int); e.loops.foreach_get('vertex_index',li); B=np.zeros((n,A.shape[1]))
    for k in range(A.shape[1]): x=np.empty(n,np.float32); e.attributes[f'w{k}'].data.foreach_get('value',x); B[:,k]=x
    bpy.data.objects.remove(o,do_unlink=True); bpy.data.meshes.remove(me); w=np.zeros((n,W.shape[1])); w[:,ub]=B[:,:len(ub)]; return v.reshape(-1,3).astype(float),li.reshape(-1,4),w,B[:,len(ub):]
def take(V,F,W,keep):
    f=F[keep]; u=np.unique(f); m=-np.ones(len(V),int); m[u]=np.arange(len(u)); return V[u].copy(),m[f],W[u].copy(),u
def rings(V,F):
    """neighbour averaging matrix as edge list"""
    e=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1),axis=0); e=e[e[:,0]!=e[:,1]]; c=np.bincount(e.ravel(),minlength=len(V)).clip(1)
    def av(X): X=np.asarray(X,float); s=np.zeros_like(X); np.add.at(s,e[:,0],X[e[:,1]]); np.add.at(s,e[:,1],X[e[:,0]]); return s/(c[:,None] if X.ndim>1 else c)
    return av
def border(F): e=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); e=e[e[:,0]!=e[:,1]]; u,c=np.unique(e,axis=0,return_counts=True); return u[c==1]
def bvh(V,F): return BVHTree.FromPolygons([Vector(p) for p in V],np.asarray(F).tolist())
_KD={}
def near(V,sV,sW,k=6):
    """weights copied from the k closest points"""
    from mathutils.kdtree import KDTree
    key=(len(sV),float(sV[0,0]),float(sV[-1,1]))
    if key not in _KD:
        t=KDTree(len(sV)); [t.insert(p,i) for i,p in enumerate(np.asarray(sV,float).tolist())]; t.balance(); _KD[key]=t
    t=_KD[key]; J=np.empty((len(V),k),int); DD=np.empty((len(V),k))
    for i,p in enumerate(np.asarray(V,float).tolist()):
        for m,(_,j,d) in enumerate(t.find_n(p,k)): J[i,m]=j; DD[i,m]=d
    w=1/(DD**2+.2); w/=w.sum(1,keepdims=True); ub=np.where(np.abs(sW).sum(0)>0)[0]; O=np.zeros((len(V),sW.shape[1])); O[:,ub]=(sW[:,ub][J]*w[...,None]).sum(1); return O
def tube(P,r,n=8,closed=False,flat=1.,up=(.13,.21,.97)):
    P=np.asarray(P,float); T=nrm(np.roll(P,-1,0)-np.roll(P,1,0)) if closed else nrm(np.gradient(P,axis=0)); U=nrm(np.cross(T,up)); w=np.cross(T,U); a=np.arange(n)/n*2*math.pi; r=np.broadcast_to(r,(len(P),))[:,None,None]; V=(P[:,None]+(U[:,None]*np.cos(a)[:,None]+w[:,None]*np.sin(a)[:,None]*flat)*r).reshape(-1,3); f=grid(len(P)+closed,n,True)%len(V); return V,f[:,::-1]
def ball(c,r,n=24,m=36,p=1.): a,t=np.meshgrid(np.linspace(0,math.pi,n),np.linspace(0,2*math.pi,m,endpoint=False),indexing='ij'); sg=lambda x:np.sign(x)*np.abs(x)**p; d=np.stack([sg(np.sin(a))*sg(np.cos(t)),sg(np.cos(a)),sg(np.sin(a))*sg(np.sin(t))],-1); return (np.array(c)+d*np.array(r)).reshape(-1,3),grid(n,m,True)
def smi(v,xs,ys,s=.45): g=np.arange(xs[0]-3,xs[-1]+3,.05); k=np.exp(-(np.arange(-60,61)*.05/s)**2/2); y=np.interp(g,xs,ys); y=np.convolve(np.pad(y,60,'edge'),k/k.sum(),'valid'); return np.interp(v,g,y)
def outward(V,F,c):
    n=normals(V,F); return F if (n*(V-np.asarray(c))).sum()>0 else F[:,::-1]
class Bag:
    """many small pieces in one object"""
    def __init__(s): s.V,s.F,s.C,s.W,s.n=[],[],[],[],0
    def add(s,v,f,c,w): s.V.append(np.asarray(v,float)); s.F.append(np.asarray(f)+s.n); s.C.append(np.broadcast_to(c,(len(v),3))); s.W.append(w); s.n+=len(v)
    def make(s,name,m,**k): return obj(name,np.concatenate(s.V),[f for f in s.F],np.concatenate(s.C),np.concatenate(s.W),m,**k)
