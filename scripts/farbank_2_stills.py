"""blender -b far_bank.blend --python farbank_2_stills.py -- <outdir> <samples> <size %> view[:cast] ...   cast = the girl and the tiger stand where the painting has them"""
import bpy,sys,os,math
from mathutils import Vector as V
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); a=sys.argv[sys.argv.index('--')+1:]; out,sp,pc=a[0],int(a[1]),int(a[2]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.camera=cam
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.eevee.use_raytracing=True; sc.eevee.shadow_pool_size='1024'; sc.eevee.ray_tracing_options.resolution_scale='2'; sc.render.resolution_percentage=pc; cam.data.clip_end=20000; cam.data.dof.use_dof=False
VW={'painting':((14,-560,172),(20,40,78),36,(1280,720)),'portrait':((14,-640,186),(14,30,92),40,(860,1184)),'wide':((-300,-620,120),(60,150,95),24,(1280,720)),'arrive':((-250,-210,42),(30,60,70),24,(1280,720)),'lookback':((70,190,150),(-40,-900,70),26,(1280,720)),'shore':((-210,-150,34),(-40,30,30),30,(1280,720)),'right':((120,-120,60),(420,220,140),26,(1280,720)),'left':((-60,-160,70),(-420,140,110),26,(1280,720)),'leap':((-20,-330,24),(40,140,130),26,(1280,720)),'front':((150,-560,60),(270,-400,22),34,(1280,720))}
def cast():
    if bpy.data.objects.get('Girl_Rig'): return
    from girl_sim import simulate,play
    for p,pre,acts in (('assets/girl/girl.blend','Girl',['Idle']),('assets/tiger/tiger.blend','Tiger',['Walk'])):
        with bpy.data.libraries.load(os.path.join(H,'..',p)) as (f,t): t.objects=[o for o in f.objects if o.startswith(pre)]; t.actions=acts
        for o in t.objects: sc.collection.objects.link(o)
        if pre=='Tiger': r=bpy.data.objects['Tiger_Rig']; ac=t.actions[0]; r.animation_data.action=ac; r.animation_data.action_slot=ac.slots[0]; r.rotation_mode='XYZ'; r.rotation_euler=(0,0,math.pi/2+.16); r.location=sc['tiger_spot']; r.location.y+=20
        else: g=bpy.data.objects['Girl_Rig']; play(g,'Idle'); g.rotation_mode='XYZ'; g.rotation_euler=(math.pi/2,0,math.pi-.1); g.location=sc['girl_spot']; simulate(1,12,g)
for v in sorted(a[3:],key=lambda v:':' in v):
    n,_,k=v.partition(':')
    if k: cast()
    bpy.data.objects['Sunbeams'].hide_render=n=='lookback'      # that camera stands inside the beams: they would fog the lens
    sc.frame_set(12); c,t,l,(rx,ry)=VW[n]; cam.location=c; cam.rotation_euler=(V(t)-V(c)).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l; sc.render.resolution_x,sc.render.resolution_y=rx,ry; sc.render.filepath=f'{out}/{n}{k}.png'; bpy.ops.render.render(write_still=True)
