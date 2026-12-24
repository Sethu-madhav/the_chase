# first pass of skin weights: Blender's bone heat on a clean stand-in (voxel copy of the body) -> rig/heat.npz
import bpy,json,numpy as np,sys,time
J=json.load(open('rig/skel.json')); d=np.load('rig/light.npz'); bpy.ops.wm.read_factory_settings(use_empty=True); vx=float(sys.argv[sys.argv.index('--')+1]); t0=time.time()
me=bpy.data.meshes.new('g'); me.from_pydata((d['V_Girl']*10).tolist(),[],d['F_Girl'].tolist()); o=bpy.data.objects.new('g',me); bpy.context.collection.objects.link(o); bpy.context.view_layer.objects.active=o; o.select_set(True)
m=o.modifiers.new('r','REMESH'); m.mode='VOXEL'; m.voxel_size=vx*10; m.adaptivity=0; bpy.ops.object.modifier_apply(modifier='r')
# keep the biggest piece only (outer skin), drop inner bubbles
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT'); ob=sorted([x for x in bpy.data.objects if x.type=='MESH'],key=lambda x:-len(x.data.vertices)); print('ROW pieces',[len(x.data.vertices) for x in ob][:10],round(time.time()-t0,1)); o=ob[0]
bpy.ops.object.select_all(action='DESELECT'); a=bpy.data.armatures.new('a'); A=bpy.data.objects.new('a',a); bpy.context.collection.objects.link(A); bpy.context.view_layer.objects.active=A; bpy.ops.object.mode_set(mode='EDIT')
for n,(h,t,p) in J.items(): b=a.edit_bones.new(n); b.head,b.tail=[x*10 for x in h],[x*10 for x in t]; b.use_deform=not n.startswith(('Root','Eye'))
for n,(h,t,p) in J.items():
    if p: a.edit_bones[n].parent=a.edit_bones[p]
bpy.ops.object.mode_set(mode='OBJECT'); o.select_set(True); A.select_set(True); print('ROW',bpy.ops.object.parent_set(type='ARMATURE_AUTO'),round(time.time()-t0,1))
me=o.data; names=[g.name for g in o.vertex_groups]; W=np.zeros((len(me.vertices),len(names)),np.float32)
for v in me.vertices:
    for g in v.groups: W[v.index,g.group]=g.weight
co=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',co); print('ROW empty points',(W.sum(1)==0).sum(),'of',len(W)); me.calc_loop_triangles(); f=np.empty(len(me.loop_triangles)*3,int); me.loop_triangles.foreach_get('vertices',f)
np.savez('rig/heat.npz',W=W,names=names,V=co.reshape(-1,3)/10,F=f.reshape(-1,3))
