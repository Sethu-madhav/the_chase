"""blender -b --factory-startup --python tiger_3_build.py -- <glb> <workdir> <texture> <out.blend>"""
import bpy,sys,bmesh,numpy as np
glb,WK,TEX,OUT=sys.argv[-4:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
body=bpy.data.objects['Object_63.001']; arm=body.parent; body.name='Tiger_Body'; arm.name='Tiger_Rig'
bpy.data.objects.remove(bpy.data.objects['Icosphere'])
# spiky tuft cards out, whiskers stay
wh=bpy.data.objects['Tiger_body_geo']; wh.name='Tiger_Whiskers'; bm=bmesh.new(); bm.from_mesh(wh.data); u=bm.loops.layers.uv.active
mw=wh.matrix_world.copy()   # brow whiskers out too: the reference has none
bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.loops[0][u].uv.y>.7 or (mw@f.calc_center_median()).z>154],context='FACES'); bm.to_mesh(wh.data); bm.free()
def mat(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); return m,t,b
m,t,b=mat('Whisker'); b.inputs['Base Color'].default_value=(.85,.82,.76,1); b.inputs['Roughness'].default_value=.8; wh.data.materials.clear(); wh.data.materials.append(m)
m,t,b=mat('Tiger_Skin'); im=bpy.data.images.load(TEX); im.pack(); n=t.nodes.new('ShaderNodeTexImage'); n.image=im; t.links.new(n.outputs[0],b.inputs['Base Color']); b.inputs['Roughness'].default_value=.75; b.inputs['Specular IOR Level'].default_value=.2
body.data.materials.clear(); body.data.materials.append(m)
z=np.load(WK+'/shape.npz'); bm_=body.data; bm_.vertices.foreach_set('co',z['co'].astype(np.float32).ravel()); bm_.update(); bm_.normals_split_custom_set_from_vertices(z['n'].astype(np.float32))
# lengthen the skeleton to match, and scale any animated offsets of those bones
sys.path.insert(0,__import__('os').path.dirname(__file__)); from tiger_shape import factor
bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT'); eb=arm.data.edit_bones
for b_ in eb: b_.use_connect=False
old={b_.name:(b_.head.copy(),b_.tail.copy()) for b_ in eb}
from mathutils import Vector
for n_,s_ in zip(z['bn'],z['srest']): h_,t_=old[str(n_)]; eb[str(n_)].head=h_+Vector(s_); eb[str(n_)].tail=t_+Vector(s_)
bpy.ops.object.mode_set(mode='OBJECT'); nf=0
for ac in bpy.data.actions:
    for ly in ac.layers:
        for sp in ly.strips:
            for cb in sp.channelbags:
                for fc in cb.fcurves:
                    if not fc.data_path.endswith('.location'): continue
                    f_=factor(fc.data_path.split('"')[1])
                    if f_==1: continue
                    nf+=1
                    for kp in fc.keyframe_points: kp.co.y*=f_; kp.handle_left.y*=f_; kp.handle_right.y*=f_
print('scaled location curves',nf)
wc=np.array([v.co[:] for v in wh.data.vertices]); A,Ai=z['mw'],np.linalg.inv(z['mw']); wc=wc@A[:3,:3].T+A[:3,3]; wc=z['HP']+(wc-z['HP'])*z['HEAD']; wc=wc@Ai[:3,:3].T+Ai[:3,3]; wh.data.vertices.foreach_set('co',wc.astype(np.float32).ravel()); wh.data.update()
d=np.load(WK+'/fur.npz'); V=d['v']; ns=len(V); v=V.reshape(-1,3); nv=len(v)
o=np.arange(ns)[:,None]*7
q=np.concatenate([o+[0,1,3,2],o+[2,3,5,4],o+[4,5,6]],1)       # per strand: quad quad tri
me=bpy.data.meshes.new('Tiger_Fur'); me.vertices.add(nv); me.vertices.foreach_set('co',v.ravel())
me.loops.add(ns*11); me.loops.foreach_set('vertex_index',q.ravel().astype(np.int32)); me.polygons.add(ns*3)
ls=(np.arange(ns)[:,None]*11+[0,4,8]).ravel(); me.polygons.foreach_set('loop_start',ls.astype(np.int32))
me.polygons.foreach_set('use_smooth',np.ones(ns*3,bool)); me.update(calc_edges=True)
fur=bpy.data.objects.new('Tiger_Fur',me); bpy.context.scene.collection.objects.link(fur); fur.parent=arm
lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
c=np.ones((ns,7,4),np.float32); c[...,:3]=lin(d['col']); a=me.color_attributes.new('furcol','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel())
a=me.attributes.new('tip','FLOAT','POINT'); a.data.foreach_set('value',np.tile(np.array([0,0,.4,.4,.75,.75,1],np.float32),ns))
me.normals_split_custom_set_from_vertices(np.repeat(d['n'],7,0))
ix,w=d['ix'],np.round(d['w']*128).astype(int)
for k,nm in enumerate(d['names']):
    g=fur.vertex_groups.new(name=str(nm)); r,cn=np.where((ix==k)&(w>0))
    ww=w[r,cn]
    for lv in np.unique(ww): g.add((r[ww==lv][:,None]*7+np.arange(7)).ravel().tolist(),lv/128,'REPLACE')
md=fur.modifiers.new('Rig','ARMATURE'); md.object=arm
m,t,b=mat('Tiger_Fur'); N=t.nodes.new; at=N('ShaderNodeAttribute'); at.attribute_name='furcol'; tp=N('ShaderNodeAttribute'); tp.attribute_name='tip'
mr=N('ShaderNodeMapRange'); mr.inputs['To Min'].default_value=.70; mr.inputs['To Max'].default_value=1.08; t.links.new(tp.outputs['Fac'],mr.inputs['Value'])
vm=N('ShaderNodeVectorMath'); vm.operation='SCALE'; t.links.new(at.outputs['Color'],vm.inputs[0]); t.links.new(mr.outputs[0],vm.inputs['Scale']); t.links.new(vm.outputs[0],b.inputs['Base Color'])
ge=N('ShaderNodeNewGeometry'); mm=N('ShaderNodeMath'); mm.operation='MULTIPLY_ADD'; mm.inputs[1].default_value=-2; mm.inputs[2].default_value=1; t.links.new(ge.outputs['Backfacing'],mm.inputs[0])
vn=N('ShaderNodeVectorMath'); vn.operation='SCALE'; t.links.new(ge.outputs['Normal'],vn.inputs[0]); t.links.new(mm.outputs[0],vn.inputs['Scale']); t.links.new(vn.outputs[0],b.inputs['Normal'])
b.inputs['Roughness'].default_value=1; b.inputs['Specular IOR Level'].default_value=.05
me.materials.append(m)
arm.scale=(1.15,)*3                               # bigger animal overall
for tr in arm.animation_data.nla_tracks: tr.mute=True
for a in bpy.data.actions: a.use_fake_user=True
ac=bpy.data.actions['Howl']; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]; bpy.context.scene.frame_set(0); bpy.context.view_layer.update()
e_=body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); q_=np.empty(len(e_.vertices)*3); e_.vertices.foreach_get('co',q_); print('rig check: max error %.4f cm'%np.abs(q_.reshape(-1,3)-z['sn']).max())
from tiger_ground import ground; ground(arm,body,fur)
bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved',ns,'strands',nv,'verts')
