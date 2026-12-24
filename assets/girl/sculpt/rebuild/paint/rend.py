# blender -b -P rend.py -- file outprefix hide "name:clay|paint|nogold:W:H:x,z,scale,rot;..."
import bpy,sys,math
a=sys.argv[sys.argv.index('--')+1:]
if a[0].endswith('.glb'): bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
else: bpy.ops.wm.open_mainfile(filepath=a[0])
sc=bpy.context.scene
for o in sc.objects:
    if o.type=='MESH' and any(o.name.startswith(h) for h in a[2].split(',') if h): o.hide_render=True
clay=bpy.data.materials.new('clayview'); clay.use_nodes=True; clay.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.55,.55,.55,1); clay.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.7
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.92,.94,1,1); w.node_tree.nodes['Background'].inputs[1].default_value=.42
rig=bpy.data.objects.new('r',None); sc.collection.objects.link(rig)
for rx,rz,e,col in((48,-42,2.75,(1,.97,.92)),(70,65,.7,(.85,.92,1)),(60,170,1.2,(1,.95,.85))):
    l=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); l.data.energy=e; l.data.color=col; l.data.angle=.12; l.rotation_euler=(math.radians(rx),0,math.radians(rz)); l.parent=rig; sc.collection.objects.link(l)
c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(c); c.parent=rig; c.rotation_euler=(math.pi/2,0,0); c.location=(0,-4,0); c.data.type='ORTHO'; sc.camera=c; c.data.clip_end=99
sc.render.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'; sc.eevee.taa_render_samples=24; sc.render.film_transparent=True; sc.render.image_settings.color_mode='RGBA'
try: sc.eevee.use_raytracing=False; sc.eevee.use_fast_gi=False
except Exception: pass
g=bpy.data.objects.get('Girl')
for t in a[3].split(';'):
    n,mode,W,H,p=t.split(':'); x,z,s,r=map(float,p.split(',')); bpy.context.view_layer.material_override=clay if mode=='clay' else None
    if g and 'gold_lines' in g: g['gold_lines']=0. if mode=='nogold' else 1.; g.update_tag(); bpy.context.view_layer.update()
    sc.render.resolution_x=int(W); sc.render.resolution_y=int(H); rig.location=(x,0,z); rig.rotation_euler=(0,0,math.radians(r)); c.data.ortho_scale=s; sc.render.filepath=f'{a[1]}_{n}.png'; bpy.ops.render.render(write_still=True)
