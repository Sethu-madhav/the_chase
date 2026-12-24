# SCULPT=<repo>/assets/girl/sculpt must be set
# blender -b -P lightgeo.py -- : own unwrap for the light meshes (their shape is only read)
import os,bpy,sys,numpy as np
sys.argv=['x','--',os.path.join(os.environ['SCULPT'],'girl_parts_light.blend'),'pt/luv0','Girl','Skirt','Hair_Back','Spear','Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side']
exec(open('uv.py').read())
for o in bpy.data.objects:
    v=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); np.save(f'pt/lbv_{o.name}.npy',v.reshape(-1,3)+(np.array(o.location) if o.name!='Spear' else 0)); f=np.empty(len(o.data.loops),np.int32); o.data.loops.foreach_get('vertex_index',f); np.save(f'pt/lbf_{o.name}.npy',f.reshape(-1,3))
