"""puts skeleton + skin weights on the painted model: blender -b girl_painted_X.blend -P rig/build.py -- light|full out.blend"""
import bpy,json,sys,numpy as np,math
from mathutils import Vector,Matrix
ver,out=sys.argv[sys.argv.index('--')+1:][:2]; J=json.load(open('rig/rig.json')); W=np.load(f'rig/w_{ver}.npz'); BN=[str(x) for x in W['bones']]; sc=bpy.context.scene
arm=bpy.data.armatures.new('GirlRig'); A=bpy.data.objects.new('GirlRig',arm); sc.collection.objects.link(A); bpy.context.view_layer.objects.active=A; bpy.ops.object.mode_set(mode='EDIT')
for n,(h,t,p) in J.items(): b=arm.edit_bones.new(n); b.head,b.tail=h,t; b.use_deform=n not in('Root',)
for n,(h,t,p) in J.items():
    b=arm.edit_bones[n]; b.parent=arm.edit_bones[p] if p else None
    z=Vector((0,-1,0)) if n.split('.')[0].rstrip('123') in('Hips','Spine','Chest','UpperChest','Neck','Head','Thigh','Shin','Skirt','Bag','Fang','Spear') or n.startswith(('Skirt','Hair','Braid')) else Vector((0,0,1)); b.align_roll(z)
bpy.ops.object.mode_set(mode='OBJECT'); A.show_in_front=True; arm.display_type='OCTAHEDRAL'
def con(b,ty,**k):
    c=A.pose.bones[b].constraints.new(ty); c.target=A
    for a,v in k.items(): setattr(c,a,v)
    return c
for s in 'LR':
    con('UpperArmSwing.'+s,'DAMPED_TRACK',subtarget='ForeArm.'+s,track_axis='TRACK_Y'); con('ForeArmTwist.'+s,'COPY_ROTATION',subtarget='Hand.'+s,use_x=False,use_z=False,owner_space='LOCAL',target_space='LOCAL',influence=.6)
con('Pauldron.R','COPY_ROTATION',subtarget='UpperArmSwing.R',influence=.45)
for pb in A.pose.bones: pb.rotation_mode='QUATERNION'
col={}
for n in J:
    g='Skirt' if n.startswith('Skirt') else 'Hair' if n.startswith(('Hair','Braid')) else 'Fingers' if n.startswith(('Thumb','Index','Middle','Ring','Pinky')) else 'Helpers' if n.startswith(('UpperArmSwing','ForeArmTwist','Pauldron')) else 'Props' if n.startswith(('Bag','Fang','Spear')) else 'Body'
    if g not in col: col[g]=arm.collections.new(g)
    col[g].assign(arm.bones[n])
for o in [o for o in bpy.data.objects if o.type=='MESH']:
    i,w=W['i_'+o.name],W['w_'+o.name]; assert len(i)==len(o.data.vertices); q=np.round(w*400).astype(int)
    for b in np.unique(i[q>0]):
        vg=o.vertex_groups.new(name=BN[b]); r,c=np.where((i==b)&(q>0)); l=q[r,c]; od=np.argsort(l,kind='stable'); r,l=r[od],l[od]; cut=np.flatnonzero(np.diff(l))+1
        for rr,ll in zip(np.split(r,cut),np.split(l,cut)): vg.add(rr.tolist(),float(ll[0])/400,'REPLACE')
    M=o.matrix_world.copy(); o.parent=A; o.matrix_world=M; m=o.modifiers.new('Skeleton','ARMATURE'); m.object=A
np.savez('rig/rest.npz',names=list(J),M=np.array([np.array(arm.bones[n].matrix_local) for n in J]),par=[(list(J).index(J[n][2]) if J[n][2] else -1) for n in J],len=[arm.bones[n].length for n in J])
bpy.ops.wm.save_as_mainfile(filepath=out,compress=True); print('ROW saved',len(arm.bones))
