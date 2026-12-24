"""saved rig file against the painted model: rest pose, materials, actions. blender -b rig.blend -P verify.py -- light|full"""
import bpy,sys,numpy as np
ver=sys.argv[sys.argv.index('--')+1]; D=np.load(f'rig/{ver}.npz'); A=bpy.data.objects['GirlRig']; A.data.pose_position='REST'; dg=bpy.context.evaluated_depsgraph_get(); dg.update(); w=0
for k in D.files:
    if not k.startswith('V_'): continue
    o=bpy.data.objects[k[2:]]; m=o.evaluated_get(dg).data; c=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',c); M=np.array(o.matrix_world); c=c.reshape(-1,3)@M[:3,:3].T+M[:3,3]; d=np.abs(c-D[k]).max()*1000; f=np.zeros(len(m.polygons)*3,int); m.polygons.foreach_get('vertices',f); w=max(w,d); print('V',o.name,len(c),'moved %.4f mm'%d,'faces same',np.array_equal(f.reshape(-1,3),D['F_'+k[2:]]),'materials',[x.name for x in o.data.materials])
print('V worst %.4f mm'%w,'| actions',[(a.name,int(a.frame_end)) for a in bpy.data.actions],'| missing pictures',[i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file],'| bones',len(A.data.bones),'| objects',[o.name for o in bpy.data.objects])
A.data.pose_position='POSE'; a=bpy.data.actions['Run']; A.animation_data.action=a; A.animation_data.action_slot=a.slots[0]; s=bpy.context.scene; r=[]
for f in(1,5,9): s.frame_set(f); r.append(tuple(round(x,3) for x in A.pose.bones['Foot.L'].head))
print('V plays',r)
