"""Takes the realistic female head (Blender Studio Human Base Meshes, CC0) out of the asset file.  blender -b --factory-startup <bundle.blend> --python scripts/arc/headbase.py -- <out.npz>"""
import bpy,sys,numpy as np
D=bpy.data; o=D.objects['GEO-body_female_realistic']; o.hide_viewport=False; ex=[D.objects['GEO-body_female_realistic.eye.'+k] for k in 'LR']
for q in [o]+ex:
    if q.name not in bpy.context.scene.objects: bpy.context.scene.collection.objects.link(q)
    q.hide_viewport=False
for c in D.collections: c.hide_viewport=False
for m in o.modifiers: m.levels=m.render_levels=m.total_levels
bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get(); out={}
def grab(o,k,crop=None):
    e=o.evaluated_get(dg); me=e.to_mesh(); v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); M=np.array(o.matrix_world); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]; f=np.array([p.vertices[:] for p in me.polygons if len(p.vertices)==4],np.int32)
    if crop: f=f[(v[f][:,:,2]>crop).all(1)&(np.abs(v[f][:,:,0]+1.3401)<.17).all(1)]; u,i=np.unique(f,return_inverse=True); v,f=v[u],i.reshape(-1,4)
    out['V'+k],out['F'+k]=v,f; e.to_mesh_clear(); print('HB',k,len(v),v.min(0).round(4),v.max(0).round(4))
grab(o,'h',1.34); grab(ex[0],'l'); grab(ex[1],'r'); np.savez_compressed(sys.argv[-1],**out)
