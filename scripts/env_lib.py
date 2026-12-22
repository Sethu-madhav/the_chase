"""Shared helpers for the environment builders (units: cm)."""
import bpy,math,numpy as np
from mathutils import Matrix,Vector
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
lin=lambda c:np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4)
rgb=lambda *c:lin(np.array(c)/255.)
def coll(name):
    c=bpy.data.collections.get(name)
    if not c: c=bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c)
    return c
def mesh(name,V,F,col,m,glow=None,sway=None,normals=None):
    """F: (n,3) or (n,4) indices, or a list of such arrays"""
    V=np.asarray(V,np.float32); Fs=F if isinstance(F,list) else [F]; me=bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel())
    li=np.concatenate([np.asarray(f).ravel() for f in Fs]).astype(np.int32); sz=np.concatenate([np.full(len(f),np.asarray(f).shape[1]) for f in Fs]); st=np.r_[0,np.cumsum(sz)[:-1]].astype(np.int32)
    me.loops.add(len(li)); me.loops.foreach_set('vertex_index',li); me.polygons.add(len(sz)); me.polygons.foreach_set('loop_start',st); me.polygons.foreach_set('use_smooth',np.ones(len(sz),bool)); me.update(calc_edges=True)
    c=np.ones((len(V),4),np.float32); c[:,:3]=col; a=me.color_attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel())
    for n,x in (('glow',glow),('sway',sway)):
        if x is not None: a=me.attributes.new(n,'FLOAT','POINT'); a.data.foreach_set('value',np.broadcast_to(np.asarray(x,np.float32),(len(V),)).copy())
    if normals is not None: me.normals_split_custom_set_from_vertices(np.asarray(normals,np.float32))
    me.materials.append(m); return me
def put(me,c,loc=(0,0,0),rot=0.,s=1.,tilt=(0,0),name=None):
    o=bpy.data.objects.new(name or me.name,me); o.location=loc; o.rotation_euler=(tilt[0],tilt[1],rot); o.scale=(s,)*3; coll(c).objects.link(o); return o
def grid(nu,nv,off=0,wrap=False):
    i=np.arange(nu-1)[:,None]*nv+np.arange(nv if wrap else nv-1); j=np.arange(nv if wrap else nv-1); k=(j+1)%nv; a=np.arange(nu-1)[:,None]*nv
    return (np.stack([a+j,a+nv+j,a+nv+k,a+k],-1)+off).reshape(-1,4)
class Build:
    """collects parts, then makes one mesh"""
    def __init__(s): s.V,s.F,s.C,s.G,s.S,s.n=[],[],[],[],[],0
    def add(s,V,F,C,G=0.,S=0.):
        k=len(V); s.V.append(V); s.F.append(np.asarray(F)+s.n); s.C.append(np.broadcast_to(C,(k,3))); s.G.append(np.broadcast_to(G,(k,))); s.S.append(np.broadcast_to(S,(k,))); s.n+=k
    def mesh(s,name,m): return mesh(name,np.concatenate(s.V),s.F,np.concatenate(s.C),m,np.concatenate(s.G),np.concatenate(s.S))
def tube(P,R,sides=8):
    P=np.asarray(P,float); T=nrm(np.gradient(P,axis=0)); u=nrm(np.cross(T,[.31,.95,.05])); w=np.cross(T,u); a=np.arange(sides)/sides*2*np.pi
    return (P[:,None]+(u[:,None]*np.cos(a)[:,None]+w[:,None]*np.sin(a)[:,None])*np.asarray(R)[:,None,None]).reshape(-1,3),grid(len(P),sides,0,True)
shore=lambda x:22*np.sin(x/210.)+14*np.sin(x/83.+1.3)+9*np.sin(x/37.)
def height(x,y):                                        # same ground as swamp_1_build
    e=y-shore(x); h=-45+53*ss(-70,28,e); h+=5*np.sin(x/140.)*np.sin(y/170.)*ss(150,400,e)
    far=ss(760,860,y+.12*x)*(1-ss(1250,1400,y+.12*x))*(1-ss(150,700,x)); h=h*(1-far)-30*far; return h+26*ss(1500,3500,y)
