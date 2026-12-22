"""blender -b tiger.blend --python tiger_5_showreel.py -- <outdir> clip[,clip..]   (turn, run, leap, roar)"""
import bpy,sys,math
from mathutils import Vector
out,clips=sys.argv[-2:]; sc=bpy.context.scene; arm=bpy.data.objects['Tiger_Rig']
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=12; sc.view_settings.view_transform='Standard'
sc.render.resolution_x=1280; sc.render.resolution_y=720; sc.render.use_persistent_data=True
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; g=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND'); g.inputs[0].default_value=(.46,.52,.47,1); g.inputs[1].default_value=.75
for nm,e,r,a in (('key',2.6,(.75,-.55,0),.5),('rim',1.2,(-1.0,.5,0),.4)):
    l=bpy.data.lights.new(nm,'SUN'); l.energy=e; l.angle=a; o=bpy.data.objects.new(nm,l); o.rotation_euler=r; sc.collection.objects.link(o)
bpy.ops.mesh.primitive_plane_add(size=20000,location=(0,0,0)); fl=bpy.context.object; m=bpy.data.materials.new('floor'); m.use_nodes=True
b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(.20,.25,.19,1); b.inputs['Roughness'].default_value=1; b.inputs['Specular IOR Level'].default_value=0; fl.data.materials.append(m)
cam=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=1e5
K=arm.scale[0]
sc.render.image_settings.compression=5
def bone(s): return arm.matrix_world@next(b for b in arm.pose.bones if s in b.name).head
def look(t,d,dist,lens): d=Vector(d).normalized(); cam.location=t+d*dist*K; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); cam.data.lens=lens
for c in clips.split(','):
    c,_,rg=c.partition(':')   # e.g. turn:0-39 renders part of a clip
    act,n={'turn':('Walk',78),'run':('Run',12),'leap':('Attack',60),'roar':('Howl',60)}[c]; L=39 if c=='turn' else 10**6
    a=bpy.data.actions[act]; arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]
    sc.frame_set(30 if c=='roar' else 0); bpy.context.view_layer.update(); h=bone('Bip01 Head_').copy(); p=bone('Bip01 Spine1').copy(); p.z=72*K
    for i in (range(*map(int,rg.split('-'))) if rg else range(n)):
        sc.frame_set(i%L); u=i/n
        if c=='turn': an=math.radians(200+360*u); look(p,(math.cos(an),math.sin(an),.16),430,45)
        if c=='run': look(p,(-.5,-1,.12),430,45)
        if c=='leap': look(p+Vector((-25,0,10)),(-1,-.75,.12),460,42)
        if c=='roar': look(h+Vector((-8,0,-10)),(-1,-.45,.03),235-45*u,50)
        sc.render.filepath=f'{out}/{c}_{i:04d}.png'; bpy.ops.render.render(write_still=True)
