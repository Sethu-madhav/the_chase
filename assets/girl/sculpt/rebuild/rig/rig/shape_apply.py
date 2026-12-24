"""puts the new shape and Body pictures into a copy of the painted girl. blender -b girl_painted_X.blend -P shape_apply.py -- <work>/<ver> out.blend"""
import bpy,sys,os,json,numpy as np
w,out=map(os.path.abspath,sys.argv[sys.argv.index('--')+1:][:2]); n=np.load(w+'/new.npz'); D=n['D']; H=json.load(open(os.path.dirname(w)+'/hair.json')); G=bpy.data.objects['Girl']; me=G.data; assert G.location.length<1e-9; names=[m.name for m in me.materials]; mats=list(me.materials)
V,F,UV=n['V'].astype(np.float32),n['F'].astype(np.int32),n['UV'].astype(np.float32); me.clear_geometry(); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,3,dtype=np.int32)); me.update(calc_edges=True)
for u in list(me.uv_layers): me.uv_layers.remove(u)
me.uv_layers.new(name='UVMap').data.foreach_set('uv',UV.ravel())
if [m.name if m else None for m in me.materials]!=names: me.materials.clear(); [me.materials.append(m) for m in mats]
me.polygons.foreach_set('material_index',n['M'].astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); me.update(); print('ROW repaired faces',me.validate(verbose=False),len(me.vertices),len(me.polygons),[m.name for m in me.materials])
for o in bpy.data.objects:
    if o.type=='MESH' and o.name.startswith(('Hair','Braid','Eye')):
        if o.name in H: h=H[o.name]; m=o.data; v=np.empty(len(m.vertices)*3); m.vertices.foreach_get('co',v); v=v.reshape(-1,3); s=np.clip((h['z1']-v[:,2]-o.location.z)/(h['z1']-h['z0']),0,1); v=v+np.outer(h['p']*s*s,h['dir']); m.vertices.foreach_set('co',v.astype(np.float32).ravel()); m.update()
        o.location=o.location+__import__('mathutils').Vector(D)
for k,f in(('color','new_color.jpg'),('rough','new_rough.jpg'),('gold','new_gold.png')):
    a=bpy.data.images['Body_'+k]; b=bpy.data.images.load(os.path.abspath(w+'/'+f)); b.colorspace_settings.name=a.colorspace_settings.name; b.pack(); a.user_remap(b); nm=a.name; fp=a.filepath; bpy.data.images.remove(a); b.name=nm; b.filepath=fp
bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=out,compress=True); print('ROW saved',out)
