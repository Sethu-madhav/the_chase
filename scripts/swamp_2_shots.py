"""blender -b swamp.blend --python swamp_2_shots.py -- <outdir> <scale%> shot:a-b[:step] ..."""
import bpy,sys,math
from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; out,pct=a[0],int(a[1]); sc=bpy.context.scene; arm=bpy.data.objects['Tiger_Rig']; cam=bpy.data.objects['Cam']
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=12; sc.view_settings.view_transform='Standard'; sc.render.resolution_x=1280; sc.render.resolution_y=720; sc.render.resolution_percentage=pct; sc.render.use_persistent_data=True; sc.render.image_settings.compression=5
sc.eevee.use_raytracing=True; sc.eevee.ray_tracing_options.resolution_scale='2'
rip=bpy.data.materials['Water'].node_tree.nodes['Ripple']; V=Vector; mix=lambda a,b,t:a+(b-a)*t; ez=lambda t:t*t*(3-2*t)
#  action, loop length (0 = play once), cm per frame, frames, start xy, heading deg (0 = -x, 90 = towards camera), camera from/to, aim from/to (relative to tiger), lens
SH={'stalk':('Walk',40,3.05,96,(70,520),84,(V((-170,-760,120)),V((-60,-640,95))),(V((-60,0,60)),V((-20,0,85))),38,0),
    'run':('Run',13,34.4,66,(1080,78),0,(V((330,-560,105)),V((-250,-560,95))),(V((-40,0,72)),V((-80,0,72))),32,1),
    'roar':('Howl',0,0,60,(10,95),72,(V((-60,-520,120)),V((-50,-400,125))),(V((-15,-40,95)),V((-15,-60,115))),42,0)}
G=9.0                                                     # bank height under the tiger
for s in a[2:]:
    q=s.split(':'); act,loop,v,n,st,hd,cp,am,lens,track=SH[q[0]]; r=list(map(int,q[1].split('-'))) if len(q)>1 and q[1] else [0,n]; step=int(q[2]) if len(q)>2 else 1
    ac=bpy.data.actions[act]; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]; h=math.radians(hd); fwd=V((-math.cos(h),-math.sin(h),0))
    for i in range(r[0],min(r[1],n),step):
        arm.rotation_euler=(0,0,h) if arm.rotation_mode!='QUATERNION' else arm.rotation_euler
        if arm.rotation_mode=='QUATERNION': arm.rotation_quaternion=(math.cos(h/2),0,0,math.sin(h/2))
        arm.location=V((st[0],st[1],G))+fwd*v*i; sc.frame_set(i%loop if loop else i); u=i/(n-1); e=u if track else ez(u)
        cam.location=mix(cp[0],cp[1],e); t=V((arm.location.x,arm.location.y,0))+mix(am[0],am[1],e); cam.rotation_euler=(t-cam.location).to_track_quat('-Z','Y').to_euler(); cam.data.lens=lens
        for m_ in ('Grass','Foliage'): bpy.data.materials[m_].node_tree.nodes['Wind'].inputs['W'].default_value=i*.022
        rip.inputs['W'].default_value={'stalk':0,'run':7,'roar':14}[q[0]]+i*.018
        sc.render.filepath=f'{out}/{q[0]}_{i:04d}.png'; bpy.ops.render.render(write_still=True)
