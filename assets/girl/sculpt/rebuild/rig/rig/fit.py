"""live fit: the skirt never sits inside the legs. Adds a hidden leg shape and a Shrinkwrap on the skirt; the rest pose stays exactly as it was.
blender -b rig.blend -P rig/fit.py -- light|full out.blend"""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
ver,out=sys.argv[sys.argv.index('--')+1:][:2]; OFF,LOW=.0045,.015
A=bpy.data.objects['GirlRig']; G,S=bpy.data.objects['Girl'],bpy.data.objects['Skirt']; l=np.load('rig/lab.npz'); nm=[str(x) for x in l['names']]; L=l['L']; lv=np.load('rig/light.npz')['V_Girl']
def W(o): m=o.data; c=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',c); M=np.array(o.matrix_world); return c.reshape(-1,3)@M[:3,:3].T+M[:3,3]
g=W(G)
if len(g)!=len(lv):
    from mathutils.kdtree import KDTree
    kd=KDTree(len(lv)); [kd.insert(p,i) for i,p in enumerate(lv)]; kd.balance(); low=np.nonzero(g[:,2]<.95)[0]; LL=np.zeros(len(g),int); LL[low]=[L[kd.find(g[i])[1]] for i in low]; L=LL
ok=np.isin(L,[nm.index(k) for k in('trouser','khaki','wrap')])&(g[:,2]<.90)&(g[:,2]>.30)
C=G.copy(); C.data=G.data.copy(); C.name=C.data.name='LegShape'; G.users_collection[0].objects.link(C); C.modifiers.clear(); C.data.materials.clear()
bpy.context.view_layer.objects.active=C; [o.select_set(False) for o in bpy.data.objects]; C.select_set(True)
import bmesh
bm=bmesh.new(); bm.from_mesh(C.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm,geom=[v for v in bm.verts if not ok[v.index]],context='VERTS')
seen=set(); drop=[]                                # small loose bits away
for v in bm.verts:
    if v in seen: continue
    st=[v]; seen.add(v); grp=[]
    while st:
        q=st.pop(); grp.append(q)
        for e in q.link_edges:
            o=e.other_vert(q)
            if o not in seen: seen.add(o); st.append(o)
    if len(grp)<len(g)*.004: drop+=grp
bmesh.ops.delete(bm,geom=drop,context='VERTS'); bm.to_mesh(C.data); bm.free()
d=C.modifiers.new('d','DECIMATE'); d.ratio=min(1,10000/len(C.data.polygons)); bpy.ops.object.modifier_apply(modifier='d')
s=W(S); near=s[:,2]>.30; sv=s; Mi=np.linalg.inv(np.array(C.matrix_world))
F=np.zeros(len(C.data.loop_triangles)*3,int) if False else np.array([[v for v in p.vertices] for p in C.data.polygons if len(p.vertices)==3]); c=W(C)
t=BVHTree.FromPolygons(c.tolist(),F.tolist()); r=[t.find_nearest(Vector(p),.08) for p in s]; D=np.array([9 if h[0] is None else h[3]*(1 if (Vector(p)-h[0]).dot(h[1])>=0 else -1) for p,h in zip(s,r)])
sf=[tuple(p.vertices) for p in S.data.polygons]; ts=BVHTree.FromPolygons(s.tolist(),sf)
def layer(p,h):                                    # how many sheets of cloth lie between this place and the leg
    if h[0] is None: return 0
    q=Vector(p); d=h[0]-q; L=d.length
    if L<1e-5: return 0
    d/=L; n=0; o=q+d*.0004; L-=.0004
    while n<6:
        x,_,_,e=ts.ray_cast(o,d,L)
        if x is None: break
        n+=1; o=x+d*.0004; L-=e+.0004
    return n
def under(p,h):                                    # the cloth point right below this one (towards the leg) and how far away it is
    if h[0] is None: return -1,0.
    q=Vector(p); d=h[0]-q; L=d.length
    if L<.001: return -1,0.
    d/=L; x,_,k,e=ts.ray_cast(q+d*.0004,d,L-.0004)
    return (-1,0.) if x is None or e<.0004 else (min(sf[k],key=lambda v:(Vector(s[v])-x).length),e+.0004)
UN=[under(p,h) for p,h in zip(s,r)]
nv=np.zeros(len(s)*3); S.data.vertices.foreach_get('normal',nv); nv=nv.reshape(-1,3)@np.array(S.matrix_world)[:3,:3].T; nv/=np.linalg.norm(nv,axis=1,keepdims=True)
side=np.array([0 if u[0]<0 or u[1]<.0004 else np.dot(n,(Vector(q)-h[0]).normalized()) for u,n,q,h in zip(UN,nv,s,r)]); side=np.where(np.abs(side)>.45,np.sign(side),0)   # which side of the cloth looks away from the layer below
N=np.array([layer(p,h) for p,h in zip(s,r)]); ed=np.array([e.vertices[:] for e in S.data.edges]); ed=np.vstack([ed,ed[:,::-1]]); dg_=np.bincount(ed[:,0],minlength=len(s)).clip(1); X=N.astype(float)
for _ in range(3): y=np.zeros(len(s)); np.add.at(y,ed[:,0],X[ed[:,1]]); X=.4*X+.6*y/dg_
N=np.clip(np.round(X),0,4).astype(int); use=D>-LOW+.001; print('ROW sheets',np.bincount(N).tolist(),'left out %.2f%%'%(100*(~use).mean()))
m=C.modifiers.new('Skeleton','ARMATURE'); m.object=A; C.hide_render=True; C.hide_set(True); C.display_type='WIRE'
for nm_,val in(('fit_sheet',N.astype(np.float32)),('fit_on',use.astype(np.float32))): at=S.data.attributes.new(nm_,'FLOAT','POINT'); at.data.foreach_set('value',val)
at=S.data.attributes.new('fit_under','INT','POINT'); at.data.foreach_set('value',np.array([u[0] for u in UN],np.int32)); at=S.data.attributes.new('fit_gap','FLOAT','POINT'); at.data.foreach_set('value',np.array([u[1] for u in UN],np.float32)); at=S.data.attributes.new('fit_side','FLOAT','POINT'); at.data.foreach_set('value',side.astype(np.float32))
NG=bpy.data.node_groups.new('Fit over legs','GeometryNodeTree'); NG.is_modifier=True; it_=NG.interface; it_.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); it_.new_socket('Leg shape',in_out='INPUT',socket_type='NodeSocketObject'); li=it_.new_socket('Lift',in_out='INPUT',socket_type='NodeSocketFloat'); li.min_value,li.max_value=0,1; it_.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
nd=NG.nodes; lk=NG.links.new; gi=nd.new('NodeGroupInput'); go=nd.new('NodeGroupOutput')
def M(op,a,b=None,c=None,kind='ShaderNodeMath'):
    n=nd.new(kind); n.operation=op; k=0
    for v in(a,b,c):
        if v is not None:
            if isinstance(v,(int,float)): n.inputs[k].default_value=v
            elif isinstance(v,tuple): n.inputs[k].default_value=v
            else: lk(v,n.inputs[k])
        k+=1
    return n.outputs['Value'] if kind=='ShaderNodeMath' or op in('DOT_PRODUCT','LENGTH') else n.outputs['Vector']
VM=lambda op,a,b=None: M(op,a,b,None,'ShaderNodeVectorMath')
def scale(v,f): n=nd.new('ShaderNodeVectorMath'); n.operation='SCALE'; lk(v,n.inputs[0]); lk(f,n.inputs['Scale']); return n.outputs['Vector']
oi=nd.new('GeometryNodeObjectInfo'); oi.transform_space='RELATIVE'; lk(gi.outputs['Leg shape'],oi.inputs['Object'])
def attr(n_,ty='FLOAT'): a=nd.new('GeometryNodeInputNamedAttribute'); a.data_type=ty; a.inputs['Name'].default_value=n_; return [o for o in a.outputs if o.enabled and o.name=='Attribute'][0]
sh,on=attr('fit_sheet'),attr('fit_on'); pos=nd.new('GeometryNodeInputPosition').outputs[0]; nor=nd.new('GeometryNodeInputNormal').outputs[0]
def sample(f): n=nd.new('GeometryNodeSampleNearestSurface'); n.data_type='FLOAT_VECTOR'; lk(oi.outputs['Geometry'],n.inputs[0]); lk(f,[x for x in n.inputs if x.name=='Value' and x.enabled][0]); return [o for o in n.outputs if o.name=='Value' and o.enabled][0]
off=M('ADD',-LOW,M('MULTIPLY',gi.outputs['Lift'],M('ADD',LOW+OFF,M('MULTIPLY',sh,.0035))))
geo=gi.outputs['Geometry']
for blur,deep in((8,.045),(2,.025),(0,.02)):       # rough push first, then two finer ones
    P_,N_=sample(pos),VM('NORMALIZE',sample(nor)); sd=VM('DOT_PRODUCT',VM('SUBTRACT',pos,P_),N_); a_=M('MAXIMUM',0.,M('SUBTRACT',off,sd)); ok_=M('GREATER_THAN',sd,-deep); a_=M('MULTIPLY',M('MULTIPLY',a_,ok_),on); d_=scale(N_,a_)
    b=nd.new('GeometryNodeBlurAttribute'); b.data_type='FLOAT_VECTOR'; lk(d_,[x for x in b.inputs if x.name=='Value' and x.enabled][0]); b.inputs['Iterations'].default_value=blur; bo=[o for o in b.outputs if o.enabled][0]
    hit=nd.new('GeometryNodeBlurAttribute'); hit.data_type='FLOAT'; lk(M('GREATER_THAN',a_,0.),[x for x in hit.inputs if x.name=='Value' and x.enabled][0]); hit.inputs['Iterations'].default_value=blur; ho=[o for o in hit.outputs if o.enabled][0]
    full=scale(bo,M('DIVIDE',1.,M('MAXIMUM',ho,.35)))   # average push of the points that need one
    st=nd.new('GeometryNodeSetPosition'); lk(geo,st.inputs['Geometry']); lk(scale(full,M('MINIMUM',1.,M('MULTIPLY',ho,2.2))),st.inputs['Offset']); geo=st.outputs[0]
ui,ug,us=attr('fit_under','INT'),attr('fit_gap'),attr('fit_side'); has=M('MULTIPLY',M('GREATER_THAN',M('ABSOLUTE',us),.5),gi.outputs['Lift'])
for blur in(3,1,0,0):                              # layers keep their order: each one stays above the cloth below it
    si=nd.new('GeometryNodeSampleIndex'); si.data_type='FLOAT_VECTOR'; si.domain='POINT'; lk(geo,si.inputs[0]); lk(pos,[x for x in si.inputs if x.name=='Value' and x.enabled][0]); lk(ui,[x for x in si.inputs if x.name=='Index'][0]); low=[o for o in si.outputs if o.enabled][0]
    N_=scale(nor,us); a_=M('MAXIMUM',0.,M('SUBTRACT',M('MINIMUM',ug,.0035),VM('DOT_PRODUCT',VM('SUBTRACT',pos,low),N_))); a_=M('MINIMUM',M('MULTIPLY',a_,has),.03)
    b=nd.new('GeometryNodeBlurAttribute'); b.data_type='FLOAT_VECTOR'; lk(scale(N_,a_),[x for x in b.inputs if x.name=='Value' and x.enabled][0]); b.inputs['Iterations'].default_value=blur; st=nd.new('GeometryNodeSetPosition'); lk(geo,st.inputs['Geometry']); lk([o for o in b.outputs if o.enabled][0],st.inputs['Offset']); geo=st.outputs[0]
lk(geo,go.inputs[0])
w=S.modifiers.new('Fit over legs','NODES'); w.node_group=NG; id_={x.name:x.identifier for x in it_.items_tree if x.in_out=='INPUT'}
bpy.context.view_layer.update(); ip=w.properties.inputs; getattr(ip,id_['Leg shape']).value=C; lf=getattr(ip,id_['Lift']); lf.value=0.; dr=S.driver_add(f'modifiers["{w.name}"].properties.inputs.{id_["Lift"]}.value').driver
dr.type='SCRIPTED'                                 # 0 while she stands as sculpted, 1 once a thigh is lifted by about 20 degrees
for v,b in(('a','Thigh.L'),('b','Thigh.R')): q=dr.variables.new(); q.name=v; q.type='TRANSFORMS'; q.targets[0].id=A; q.targets[0].bone_target=b; q.targets[0].transform_space='LOCAL_SPACE'; q.targets[0].transform_type='ROT_W'; q.targets[0].rotation_mode='SWING_TWIST_Y'
dr.expression='min(1,max(abs(a),abs(b))/.35)'
dg=bpy.context.evaluated_depsgraph_get(); dg.update(); e=S.evaluated_get(dg).to_mesh(); q=np.zeros(len(e.vertices)*3); e.vertices.foreach_get('co',q); q0=np.zeros_like(q); S.data.vertices.foreach_get('co',q0); print('ROW rest pose moved %.4f mm, leg shape %d faces'%(np.abs(q-q0).max()*1000,len(C.data.polygons)))
bpy.ops.wm.save_as_mainfile(filepath=out,compress=True)
