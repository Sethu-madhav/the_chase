"""moves -> actions in the rig file: blender -b rig.blend -P rig/bake.py -- out.blend"""
import bpy,sys,glob,os,numpy as np
from bpy_extras import anim_utils
out=sys.argv[sys.argv.index('--')+1]; A=bpy.data.objects['GirlRig']; sc=bpy.context.scene; sc.render.fps=30; BN=[str(x) for x in np.load('rig/rest.npz')['names']]; A.animation_data_create(); AUTO=('UpperArmSwing','ForeArmTwist','Pauldron')
for f in sorted(glob.glob('rig/moves_out/*.npz')):
    n=os.path.basename(f)[:-4]; d=np.load(f); Q=d['Q']; T=len(Q); act=bpy.data.actions.new(n); act.use_fake_user=True; sl=act.slots.new(id_type='OBJECT',name='GirlRig'); cb=anim_utils.action_ensure_channelbag_for_slot(act,sl); fr=np.arange(1,T+1)
    def curve(path,i,v,g):
        c=cb.fcurves.new(path,index=i,group_name=g); c.keyframe_points.add(T); c.keyframe_points.foreach_set('co',np.c_[fr,v].ravel().astype(np.float32)); c.keyframe_points.foreach_set('interpolation',[1]*T); c.update()
    for j,b in enumerate(BN):
        if b.startswith(AUTO) or b=='Root' or b.startswith('Eye'): continue
        for i in range(4): curve(f'pose.bones["{b}"].rotation_quaternion',i,Q[:,j,i],b)
    for b,v in(('Hips',d['hip']),('Spear',d['spear'])):
        for i in range(3): curve(f'pose.bones["{b}"].location',i,v[:,i],b)
    act['loop']=int(d['loop']); act['step']=[float(x) for x in d['step']]; act.use_frame_range=True; act.frame_start,act.frame_end=1,T; act.use_cyclic=bool(d['loop']); print('ROW',n,T)
a=bpy.data.actions.get('Idle') or bpy.data.actions[0]; A.animation_data.action=a; A.animation_data.action_slot=a.slots[0]; sc.frame_start,sc.frame_end=1,int(a.frame_end); bpy.ops.wm.save_as_mainfile(filepath=out,compress=True)
