# blender -b -P export.py -- girl.glb spear.glb outprefix target_faces(0=full)
import bpy,sys,math,mathutils
a=sys.argv[sys.argv.index('--')+1:]; n=int(a[3]); bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
mat=bpy.data.materials.new('Clay'); mat.use_nodes=True; p=mat.node_tree.nodes['Principled BSDF']; p.inputs['Base Color'].default_value=(.55,.5,.46,1); p.inputs['Roughness'].default_value=.6; mat.diffuse_color=(.55,.5,.46,1)
def load(f,name):
    bpy.ops.import_scene.gltf(filepath=f); o=[o for o in bpy.context.selected_objects if o.type=='MESH'][0]; mw=o.matrix_world.copy(); o.parent=None; o.data.transform(mw); o.matrix_world=mathutils.Matrix.Identity(4)
    o.name=o.data.name=name; o.data.materials.clear(); o.data.materials.append(mat)
    for at in list(o.data.color_attributes): o.data.color_attributes.remove(at)
    while o.data.uv_layers: o.data.uv_layers.remove(o.data.uv_layers[0])
    return o
g=load(a[0],'Girl'); s=load(a[1],'Spear')
for o in list(sc.objects):
    if o.type!='MESH': bpy.data.objects.remove(o)
# spear: upright, blade up, 1.75 m, standing by her right hand
P=s.data.vertices; ys=[v.co.y for v in P]; lo,hi=min(ys),max(ys)
w=lambda y0,y1:max(abs(v.co.x) for v in P if y0<=v.co.y<=y1); L=hi-lo; tiplow=w(lo+.05*L,lo+.2*L)>w(hi-.2*L,hi-.05*L)
s.data.transform(mathutils.Matrix.Rotation(math.radians(-90 if tiplow else 90),4,'X')); z=[v.co.z for v in P]; k=1.75/(max(z)-min(z)); s.data.transform(mathutils.Matrix.Scale(k,4)); z=min(v.co.z for v in P); s.data.transform(mathutils.Matrix.Translation((0,0,-z))); s.location=(-.95,0,0)
for o,t in((g,n),(s,n//8)):
    if n:
        m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,t/len(o.data.polygons)); bpy.context.view_layer.objects.active=o; bpy.ops.object.modifier_apply(modifier='d')
    o.data.shade_smooth()
sc.unit_settings.system='METRIC'
# opens in Blender looking at her, in the plain sculpt view
for scr in bpy.data.screens:
    for ar in scr.areas:
        if ar.type=='VIEW_3D': ar.spaces[0].clip_start=.01
for o in(g,s): print('OBJ',o.name,len(o.data.polygons),[round(x,3) for x in o.dimensions],'low point',round(min((o.matrix_world@v.co).z for v in o.data.vertices),4))
bpy.ops.export_scene.gltf(filepath=a[2]+'.glb',export_format='GLB',export_yup=True,export_apply=True)
bpy.context.preferences.filepaths.use_file_compression=True; bpy.ops.wm.save_as_mainfile(filepath=a[2]+'.blend',compress=True)
