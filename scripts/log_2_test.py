"""blender -b environment.blend --python log_2_test.py -- <outdir> <samples> <first> <last> <step> : the tiger bursts through the log, speed drops to slow motion at the hit (96 frames)."""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as V
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from env_lib import height; from log_burst import burst
out,sp,f0,f1,st=sys.argv[-5],*map(int,sys.argv[-4:]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1280,720,100; sc.eevee.use_raytracing=True; sc.eevee.ray_tracing_options.resolution_scale='2'; sc.eevee.shadow_pool_size='1024'; sc.render.use_persistent_data=True
with bpy.data.libraries.load(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../assets/tiger/tiger.blend'))) as (f,t): t.objects=[o for o in f.objects if o.startswith('Tiger')]; t.actions=['Run']
for o in t.objects: sc.collection.objects.link(o)
arm=bpy.data.objects['Tiger_Rig']; ac=t.actions[0]; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]
for l in ac.layers:
    for s in l.strips:
        for cb in s.channelbags:
            for c in cb.fcurves: c.modifiers.new('CYCLES')
d=np.array([-.97,.23]); d/=np.linalg.norm(d); hit=np.array([-150.,440.]); arm.rotation_mode='XYZ'; arm.rotation_euler=(0,0,math.atan2(-d[1],-d[0])); arm.location=(0,0,0); sc.frame_set(1); bpy.context.view_layer.update(); b=bpy.data.objects['Tiger_Body'].evaluated_get(bpy.context.evaluated_depsgraph_get()); nose=max((b.matrix_world@v.co).to_2d()@V(d) for v in b.data.vertices); top=max((b.matrix_world@v.co).z for v in b.data.vertices); print('tiger nose %.0f cm ahead, back/ears %.0f cm high'%(nose,top))
burst(14,power=1.)
rate=np.interp(np.arange(97),[0,12,17,46,54,96],[1,1,.26,.26,1,1]); T=np.r_[0,np.cumsum(rate)[:-1]]; T0=14.
c0,a0=V((-436,318,68)),V((-178,452,86)); cam.data.lens=21; cam.data.dof.use_dof=False
for i in range(f0,min(f1,96),st):
    t=T[i]; p=hit+d*(34.4*(t-T0)-nose+20); arm.location=(p[0],p[1],float(height(p[0],p[1]))+.5); sc.frame_set(int(t),subframe=float(t-int(t))); k=max(0,t-T0); sh=2.6*math.exp(-k/7)*(k>0); cam.location=c0+V((0,math.sin(t*2.9)*sh,math.sin(t*3.7+1)*sh)); fol=float(np.interp(t,[T0+4,T0+12,T0+24],[0,1,1])); q=a0+V((-10,10,-22))*fol; cam.rotation_euler=(q-cam.location).to_track_quat('-Z','Y').to_euler()
    for m in ('Grass','Foliage'): bpy.data.materials[m].node_tree.nodes['Wind'].inputs['W'].default_value=t*.022
    sc.render.filepath=f'{out}/b_{i:04d}.png'; bpy.ops.render.render(write_still=True)
