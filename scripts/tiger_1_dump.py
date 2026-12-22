import bpy,sys,numpy as np
p,S=sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=p)
o=bpy.data.objects['Object_63.001']; m=o.data; arm=o.parent
print("body mw",o.matrix_world); print("arm mw",arm.matrix_world)
n=len(m.vertices); co=np.empty(n*3); m.vertices.foreach_get('co',co); co=co.reshape(-1,3)
print("raw",co.min(0),co.max(0))
m.calc_loop_triangles(); t=np.array([x.vertices[:] for x in m.loop_triangles]); tl=np.array([x.loops[:] for x in m.loop_triangles])
uv=np.empty(len(m.loops)*2); m.uv_layers['UVMap'].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
uv1=np.empty(len(m.loops)*2); m.uv_layers['UVMap.001'].data.foreach_get('uv',uv1); print("uv1",uv1.reshape(-1,2).min(0),uv1.reshape(-1,2).max(0))
names=[g.name for g in o.vertex_groups]; W=np.zeros((n,len(names)),np.float32)
for v in m.vertices:
    for g in v.groups: W[v.index,g.group]=g.weight
for tr in arm.animation_data.nla_tracks: tr.mute=True
def ev(): 
    dg=bpy.context.evaluated_depsgraph_get(); e=o.evaluated_get(dg); me=e.to_mesh(); a=np.empty(n*3); me.vertices.foreach_get('co',a); e.to_mesh_clear(); return a.reshape(-1,3)
arm.animation_data.action=None
for b in arm.pose.bones: b.matrix_basis.identity()
bpy.context.view_layer.update(); rest=ev(); print("rest",rest.min(0),rest.max(0))
a=bpy.data.actions['Howl']; arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]; bpy.context.scene.frame_set(0); bpy.context.view_layer.update()
st=ev(); print("stand",st.min(0),st.max(0))
M=np.array([np.array(arm.pose.bones[k].matrix@arm.data.bones[k].matrix_local.inverted()) for k in names])
h=np.c_[co,np.ones(n)]; sk=np.einsum('vb,bij,vj->vi',W/W.sum(1,keepdims=True),M,h)[:,:3]; print("skin err",np.abs(sk-st).max(),"wsum",W.sum(1).min())
mo=bpy.data.objects['Tiger_body_geo']; mu=mo.data.uv_layers[0].data
tuft=sorted({mo.data.loops[l].vertex_index for f in mo.data.polygons for l in f.loop_indices if mu[l].uv.y>.7})
tuft=np.array([(mo.matrix_world@mo.data.vertices[i].co)[:] for i in tuft]); print('tuft',len(tuft),tuft.min(0),tuft.max(0))
bh={b.name:np.array(b.head) for b in arm.pose.bones}
np.savez(S+'/tiger.npz',co=co,stand=st,tri=t,triloop=tl,uv=uv,W=W,tuft=tuft,wh_mw=np.array(mo.matrix_world),names=names,M=M,bh=np.array(list(bh.values())),bn=list(bh),rh=np.array([arm.data.bones[k].head_local[:] for k in bh]),par=np.array([list(bh).index(arm.data.bones[k].parent.name) if arm.data.bones[k].parent else -1 for k in bh]))
