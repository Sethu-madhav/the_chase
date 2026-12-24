# samples every move of both skeletons: joint places and turns per frame, in cm, nose/face along -y, up = z, feet near z 0
import bpy,sys,numpy as np
out=sys.argv[-1]; arm=next(o for o in bpy.data.objects if o.type=='ARMATURE'); sc=bpy.context.scene; n=[b.name for b in arm.pose.bones if not b.name.startswith(('Hair','Skirt'))]; D={'names':np.array(n)}
D['rest']=np.array([np.array(arm.matrix_world@arm.data.bones[k].matrix_local) for k in n]); D['tail']=np.array([list(arm.matrix_world@arm.data.bones[k].tail_local) for k in n]); D['W']=np.array(arm.matrix_world); D['par']=np.array([n.index(arm.data.bones[k].parent.name) if arm.data.bones[k].parent and arm.data.bones[k].parent.name in n else -1 for k in n])
ad=arm.animation_data or arm.animation_data_create()
for a in list(bpy.data.actions):
    ad.action=a; ad.action_slot=a.slots[0]; f0,f1=[int(round(q)) for q in a.frame_range]; M=[]
    for f in range(f0,f1+1): sc.frame_set(f); M.append([np.array(arm.matrix_world@arm.pose.bones[k].matrix) for k in n])
    D['A_'+a.name.replace(' ','')]=np.array(M,np.float32); print(a.name,np.array(M).shape)
np.savez_compressed(out,**D)
