# world matrices of every bone for each picture of the Mixamo files -> rig/src_<name>.npz
import bpy,sys,numpy as np
for f,n in (('girl_Idle','idle'),('Fast Run','run'),('Run Look Back','lookback'),('Change Direction','change')):
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=sys.argv[-1]+f'/assets/girl/{f}.fbx'); a=next(o for o in bpy.data.objects if o.type=='ARMATURE'); sc=bpy.context.scene; r=a.animation_data.action.frame_range; B=[b for b in a.data.bones if 'Bow' not in b.name]; W=np.array(a.matrix_world)
    rest=np.array([W@np.array(b.matrix_local) for b in B]); T=[]
    for i in range(int(r[0]),int(r[1])+1): sc.frame_set(i); T.append([np.array(a.matrix_world@a.pose.bones[b.name].matrix) for b in B])
    nm=[b.name.split(':')[1] for b in B]; np.savez(f'rig/src_{n}.npz',names=nm,rest=rest,M=np.array(T),fps=30); print('ROW',n,np.array(T).shape)
