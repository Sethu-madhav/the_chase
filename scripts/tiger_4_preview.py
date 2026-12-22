"""blender -b tiger.blend --python tiger_4_preview.py -- <outdir> view[,view..]"""
import bpy,sys
from mathutils import Vector
out,views=sys.argv[-2:]; sc=bpy.context.scene; arm=bpy.data.objects['Tiger_Rig']
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=24; sc.view_settings.view_transform='Standard'
sc.render.resolution_x=900; sc.render.resolution_y=700
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; g=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND'); g.inputs[0].default_value=(.48,.51,.48,1); g.inputs[1].default_value=.75
for nm,e,r,a in (('key',2.6,(.75,-.55,0),.6),('rim',1.2,(-1.0,.5,0),.4)):
    l=bpy.data.lights.new(nm,'SUN'); l.energy=e; l.angle=a; o=bpy.data.objects.new(nm,l); o.rotation_euler=r; sc.collection.objects.link(o)
cam=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=1e5
V={ # action, frame, direction, distance, lens, aim(head/body)
 'front':('Howl',12,(-1,-.18,.12),330,60,'mid'),'face':('Howl',4,(-1,-.3,.05),150,60,'head'),'side':('Howl',0,(-.25,-1,.1),420,50,'body'),
 'threeq':('Attack',20,(-1,-.75,.15),380,55,'body'),'run':('Run',6,(-.55,-1,.12),420,50,'body'),'leap':('Attack',0,(-.8,-.8,-.05),420,50,'body'),'roar':('Howl',30,(-1,.4,.0),170,60,'head'),'shoulder':('Walk',14,(-.55,-1,.15),250,55,'body'),'ref':('Attack',20,(-1,-.22,.06),300,60,'mid'),'top':('Walk',10,(.4,-.8,.7),420,50,'body')}
CL={'runclip':('Run',0,12,(-.55,-1,.12),50),'attackclip':('Attack',0,48,(-1,-.8,.1),42)}
for v in views.split(','):
    if v in CL:
        a,f0,f1,d,lens=CL[v]; act=bpy.data.actions[a]; arm.animation_data.action=act; arm.animation_data.action_slot=act.slots[0]; sc.frame_set(f0); bpy.context.view_layer.update()
        d=Vector(d).normalized(); t=arm.matrix_world@next(b for b in arm.pose.bones if 'Bip01 Spine1' in b.name).head+Vector((0,0,-12)); cam.location=t+d*506; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); cam.data.lens=lens; sc.eevee.taa_render_samples=16; sc.render.resolution_y=560
        sc.frame_start=f0; sc.frame_end=f1-1; sc.render.filepath=f'{out}/{v}_'; bpy.ops.render.render(animation=True); continue
    a,f,d,dist,lens,aim=V[v]; act=bpy.data.actions[a]; arm.animation_data.action=act; arm.animation_data.action_slot=act.slots[0]; sc.frame_set(f); bpy.context.view_layer.update()
    P=lambda s:arm.matrix_world@next(b for b in arm.pose.bones if s in b.name).head
    h,p=P('Bip01 Head_'),P('Bip01 Spine1'); t={'head':h+Vector((-12,0,-1)),'mid':h*.6+p*.4+Vector((0,0,-14)),'body':p+Vector((0,0,-18))}[aim]
    d=Vector(d).normalized(); cam.location=t+d*dist*1.15; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); cam.data.lens=lens
    sc.render.filepath=f'{out}/{v}.png'; bpy.ops.render.render(write_still=True)
