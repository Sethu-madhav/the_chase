"""blender -b environment.blend --python girl_4_forest.py -- <outdir> <samples> <first> <last> <step> : the girl runs through the forest with the tiger behind her (48 frames)."""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as V
an,ax,ay,side=[float(x) for x in os.environ.get('LANE','184,-1180,470,-110').split(',')]; LANE=(V((math.cos(math.radians(an)),math.sin(math.radians(an)))),V((ax,ay)))   # a clear lane between the trees
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from env_lib import height; from girl_sim import simulate,play
out,sp,f0,f1,st=sys.argv[-5],*map(int,sys.argv[-4:]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=1280,720,100; sc.eevee.use_raytracing=True; sc.eevee.ray_tracing_options.resolution_scale='2'; sc.eevee.shadow_pool_size='1024'; sc.render.use_persistent_data=True
def bring(p,pre,acts):
    with bpy.data.libraries.load(os.path.join(H,'..',p)) as (f,t): t.objects=[o for o in f.objects if o.startswith(pre)]; t.actions=acts
    for o in t.objects: sc.collection.objects.link(o)
    return t.actions
bring('assets/girl/girl.blend','Girl',['FastRun']); N=48; g=bpy.data.objects['Girl_Rig']; d,A=LANE; g.rotation_mode='XYZ'; g.rotation_euler=(math.pi/2,0,math.atan2(d.x,-d.y)); play(g,'FastRun',1); hip=lambda:g.matrix_world@g.pose.bones['mixamorig:Hips'].matrix.translation
g.location=(0,0,0); sc.frame_set(1); h=hip(); g.location=(A.x-h.x,A.y-h.y,0); hp=[]
for i in range(1,N+1): sc.frame_set(i); h=hip(); hp.append((h.x,h.y))
hp=np.array(hp); z=np.array([float(height(*p)) for p in hp]); z=np.convolve(np.pad(z,4,'edge'),np.ones(9)/9,'valid')
for i in range(N): g.location.z=z[i]; g.keyframe_insert('location',index=2,frame=i+1)
simulate(1,N,g)
ac=bring('assets/tiger/tiger.blend','Tiger',['Run'])[0]; t=bpy.data.objects['Tiger_Rig']; t.animation_data.action=ac; t.animation_data.action_slot=ac.slots[0]; t.rotation_mode='XYZ'; t.rotation_euler=(0,0,math.atan2(-d.y,-d.x))
for l in ac.layers:
    for s in l.strips:
        for cb in s.channelbags:
            for c in cb.fcurves: c.modifiers.new('CYCLES')
for o in bpy.data.objects:
    if o.type=='MESH' and o.name.startswith('Girl') and o.data.shape_keys: o.data.shape_keys.key_blocks['Smile'].value=.25
cam.data.dof.use_dof=False; cam.data.lens=30
for i in range(f0,min(f1,N),st):
    sc.frame_set(i+1); G=V(hp[i]); p=G-d*(385-2.2*i)+V((0,-5)); t.location=(p.x,p.y,float(height(p.x,p.y))+.5); a=G+d*(330-1.0*i)+V((d.y,-d.x))*side; cam.location=(a.x,a.y,float(height(a.x,a.y))+62+1.5*math.sin(i*1.3)); q=G-d*70; cam.rotation_euler=(V((q.x,q.y,z[i]+92))-cam.location).to_track_quat('-Z','Y').to_euler()
    for m in ('Grass','Foliage'): bpy.data.materials[m].node_tree.nodes['Wind'].inputs['W'].default_value=i*.022
    sc.render.filepath=f'{out}/f_{i:04d}.png'; bpy.ops.render.render(write_still=True)
