# all parts of the light model in world space (Blender axes: x her left, y back, z up) + material name per point
import bpy,sys,numpy as np
bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index('--')+1]); out={}
for o in bpy.data.objects:
    if o.type!='MESH': continue
    me=o.data; v=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)+np.array(o.location); f=np.empty(len(me.polygons)*3,int); assert all(len(p.vertices)==3 for p in me.polygons); me.polygons.foreach_get('vertices',f); out['V_'+o.name]=v; out['F_'+o.name]=f.reshape(-1,3)
np.savez('rig/light.npz',**out)
