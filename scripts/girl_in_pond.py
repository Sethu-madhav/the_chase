"""blender -b assets/environment/pond.blend --python scripts/girl_in_pond.py -- <girl.blend> <outdir> <samples> view...   views: bloom (the lily by the first pad), pick (she has just picked it), worn (lily in her headband)"""
import bpy,sys,os,math
from mathutils import Vector as V
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); a=sys.argv[sys.argv.index('--')+1:]; girl,out,sp=a[0],a[1],int(a[2]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; SPOT=V((-209,-427,3.4)); D=bpy.data.objects
with bpy.data.libraries.load(os.path.abspath(girl)) as (f,t): t.objects=[o for o in f.objects if o.startswith(('Girl','Spear_','Lily_'))]+[o for o in f.objects if not o.startswith(('Girl','Spear_','Lily_')) and 'Arm' in o]; t.scenes=f.scenes[:1]
for o in t.objects:
    if o and o.name not in sc.collection.objects: sc.collection.objects.link(o)
for k in t.scenes[0].keys():
    if k in ('lily_slot','lily_dir','spear_len'): sc[k]=t.scenes[0][k]
import girl_props as GP
arm=next(o for o in sc.objects if o.type=='ARMATURE' and 'mixamorig:Hips' in o.data.bones); hers=[o for o in t.objects if o and o.type=='MESH']
for o in sc.objects:                                              # her flower takes the place of the pink one there
    if o.name.startswith('SmallLily_Pink') and (o.location-V((-226,-428,1.1))).length<3: o.hide_render=True
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x=1280; sc.render.resolution_y=720; sc.render.resolution_percentage=100; sc.eevee.use_raytracing=True; sc.eevee.shadow_pool_size='1024'
VW=dict(bloom=(V((-240,-512,34)),V((-212,-404,5)),50,.03),pick=(V((-282,-560,92)),V((-214,-372,72)),42,.02),worn=(V((-150,-560,84)),V((-206,-372,76)),44,.02)); KEYS=dict(pick=dict(Smile=.9,Soft=.9,Brows=.3),worn=dict(Smile=1.,Soft=.45,Brows=.6))
for n in a[3:]:
    p,t_,l,fs=VW[n]
    for o in hers: o.hide_render=n=='bloom' and o.name!='Girl_Lily'
    if n=='bloom': GP.spear('back'); [setattr(o,'hide_render',True) for o in hers if o.name.startswith('Girl_Spear')]; GP.lily_at(SPOT)
    else:
        import girl_pose; arm.location=(0,0,0)
        for o in hers:
            if o.data.shape_keys:
                for k_ in o.data.shape_keys.key_blocks[1:]: k_.slider_min=-1; k_.value=KEYS[n].get(k_.name,0)
        girl_pose.pose({'worn':'carry'}.get(n,n)); arm.location=V((-212,-372,-46)); 
    cam.location=p; cam.rotation_euler=(t_-p).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l; cam.data.dof.use_dof=fs>0; cam.data.dof.aperture_fstop=max(fs,.01); cam.data.dof.focus_distance=(t_-p).length; bpy.context.view_layer.update(); sc.render.filepath=f'{out}/pond_{n}.png'; bpy.ops.render.render(write_still=True); print('done',n,flush=True)
