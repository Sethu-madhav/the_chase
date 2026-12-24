"""blender -b far_bank.blend --python portraits.py -- <outdir> <samples> <size %> girl|face|tiger ...   the characters standing on the far bank"""
import bpy,sys,os,math
from mathutils import Vector as V
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); a=sys.argv[sys.argv.index('--')+1:]; out,sp,pc=a[0],int(a[1]),int(a[2]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.camera=cam
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.eevee.use_raytracing=True; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1280,720,pc; cam.data.clip_end=20000
def bring(p,pre,act):
    with bpy.data.libraries.load(os.path.join(H,'..',p)) as (f,t): t.objects=[o for o in f.objects if o.startswith(pre)]; t.actions=[act]
    for o in t.objects: sc.collection.objects.link(o)
    return t.actions[0]
def look(c,t,l,f): cam.location=c; cam.rotation_euler=(V(t)-V(c)).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l; cam.data.dof.use_dof=True; cam.data.dof.focus_distance=(V(t)-V(c)).length; cam.data.dof.aperture_fstop=f
def girl():
    from girl_sim import simulate,play
    if not bpy.data.objects.get('Girl_Rig'):
        bring('assets/girl/girl.blend','Girl','Idle'); g=bpy.data.objects['Girl_Rig']; play(g,'Idle'); g.rotation_mode='XYZ'; g.rotation_euler=(math.pi/2,0,-.35); g.location=sc['girl_spot']; simulate(1,12,g)
        for o in bpy.data.objects:
            if o.type=='MESH' and o.name.startswith('Girl') and o.data.shape_keys: o.data.shape_keys.key_blocks['Smile'].value=.55
    sc.frame_set(12); g=bpy.data.objects['Girl_Rig']; return g.matrix_world@g.pose.bones['mixamorig:Head'].head
def tiger():
    ac=bring('assets/tiger/tiger.blend','Tiger','Howl'); t=bpy.data.objects['Tiger_Rig']; t.animation_data.action=ac; t.animation_data.action_slot=ac.slots[0]; t.rotation_mode='XYZ'; t.rotation_euler=(0,0,math.pi/2-.62); t.location=sc['tiger_spot']; sc.frame_set(38); return V(sc['tiger_spot'])
for n in a[3:]:
    if n=='tiger': p=tiger(); look(p+V((-30,-470,62)),p+V((-6,0,84)),44,.5)
    else:
        h=girl(); look(h+V((-20,-330,-30)),h+V((8,0,-52)),42,.35) if n=='girl' else look(h+V((-22,-118,2)),h+V((3,0,3)),58,.12)
    sc.render.filepath=f'{out}/{n}.png'; bpy.ops.render.render(write_still=True)
