import bpy,sys,numpy as np
for n in ['Girl','Skirt','Hair_Back','Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side']:
    o=bpy.data.objects[n]; v=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); np.save(f'pt/bv_{n}.npy',v.reshape(-1,3)+np.array(o.location))
