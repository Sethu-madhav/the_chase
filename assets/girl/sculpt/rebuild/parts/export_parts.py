# blender -b -P export2.py -- parts.glb old_file.blend(for the spear) outprefix girl_faces(0=full)
import bpy,sys,mathutils
a=sys.argv[sys.argv.index('--')+1:]; n=int(a[3]); bpy.ops.wm.open_mainfile(filepath=a[1]); sc=bpy.context.scene; mat=bpy.data.materials['Clay']; spear=bpy.data.objects['Spear']; old=bpy.data.objects['Girl']; bpy.data.objects.remove(old); bpy.data.meshes.remove(bpy.data.meshes['Girl'])
bpy.ops.object.select_all(action='DESELECT'); bpy.ops.import_scene.gltf(filepath=a[0]); new=[o for o in bpy.context.selected_objects if o.type=='MESH']; tot=sum(len(o.data.polygons) for o in new)
for o in new:
    mw=o.matrix_world.copy(); o.parent=None; o.data.transform(mw); o.matrix_world=mathutils.Matrix.Identity(4); nm=o.name.split('.')[0]; o.name=o.data.name=nm; o.data.materials.clear(); o.data.materials.append(mat)
    if n and not nm.startswith('Eye'): m=o.modifiers.new('d','DECIMATE'); m.ratio=n/tot; bpy.context.view_layer.objects.active=o; bpy.ops.object.modifier_apply(modifier='d')
    o.data.shade_smooth(); P=[v.co for v in o.data.vertices]
    if nm.startswith('Eye'): c=sum((p for p in P),mathutils.Vector())/len(P)                     # turns around its own centre
    elif nm=='Girl': c=mathutils.Vector((0,0,0))
    else:                                                                                         # hangs from its top edge
        t=max(p.z for p in P); d=.006 if nm!='Skirt' else .08; q=[p for p in P if p.z>t-d]; c=sum(q,mathutils.Vector())/len(q)
        if nm=='Skirt': c.x=0; c.y=-.02
    o.data.transform(mathutils.Matrix.Translation(-c)); o.location=c
for o in list(sc.objects):
    if o.type!='MESH': bpy.data.objects.remove(o)
for o in sc.objects: print('OBJ',o.name,len(o.data.polygons),[round(x,3) for x in o.location])
bpy.ops.export_scene.gltf(filepath=a[2]+'.glb',export_format='GLB',export_yup=True)
bpy.context.preferences.filepaths.use_file_compression=True; bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=a[2]+'.blend',compress=True)
