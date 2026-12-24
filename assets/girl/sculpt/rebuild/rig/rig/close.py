# close pictures: blender -b anim.blend -P rig/close.py -- out.png-prefix  Name:frame:angle:height:zoom ...
import bpy,sys,math,os
from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; A=bpy.data.objects['GirlRig']; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.75,.82,.92,1); w.node_tree.nodes['Background'].inputs[1].default_value=.8
L=[]
for rx,rz,e in((42,-35,3.4),(60,120,1.)): l=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); l.data.energy=e; sc.collection.objects.link(l); L.append((l,rx,rz))
c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera=c; r=sc.render; r.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'; sc.eevee.taa_render_samples=16; r.resolution_x=r.resolution_y=480; r.image_settings.color_mode='RGB'
for i,q in enumerate(a[1:]):
    n,f,an,h,z=q.split(':'); act=bpy.data.actions[n]; A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; sc.frame_set(int(f)); H=A.matrix_world@A.pose.bones['Hips'].head; Q=A.pose.bones['Hips']; fw=(A.matrix_world.to_3x3()@Q.matrix.to_3x3()@Q.bone.matrix_local.to_3x3().inverted()@Vector((0,-1,0))); hd=math.atan2(fw.x,-fw.y); s=math.radians(float(an))+hd
    t=Vector((H.x,H.y,H.z+float(h))); c.location=t+Vector((math.sin(s)*4,-math.cos(s)*4,.3)); c.rotation_euler=(t-c.location).to_track_quat('-Z','Y').to_euler(); c.data.lens=50*float(z)
    for l,rx,rz in L: l.rotation_euler=(math.radians(rx),0,s+math.radians(rz))
    r.filepath=f'{a[0]}_{i:02d}.png'; bpy.ops.render.render(write_still=True)
