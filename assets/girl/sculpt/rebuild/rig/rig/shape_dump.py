"""points, faces, paint layout and pictures of the painted girl. blender -b girl_painted_X.blend -P shape_dump.py -- outdir"""
import bpy,sys,os,numpy as np
out=sys.argv[sys.argv.index('--')+1]; os.makedirs(out,exist_ok=True); d={}
for o in bpy.data.objects:
    if o.type!='MESH': continue
    m=o.data; v=np.empty(len(m.vertices)*3); m.vertices.foreach_get('co',v); f=np.empty(len(m.loops),np.int32); m.loops.foreach_get('vertex_index',f); d['V_'+o.name]=v.reshape(-1,3)+np.array(o.location); d['F_'+o.name]=f.reshape(-1,3)
    if o.name=='Girl':
        u=np.empty(len(m.loops)*2,np.float32); m.uv_layers['UVMap'].data.foreach_get('uv',u); d['UV']=u.reshape(-1,3,2); q=np.empty(len(m.polygons),np.int32); m.polygons.foreach_get('material_index',q); d['M']=q; s=np.empty(len(m.polygons),bool); m.polygons.foreach_get('use_smooth',s); print('ROW smooth',s.mean(),'loc',tuple(o.location),'sharp',[a.name for a in m.attributes])
np.savez(out+'/shape.npz',**d)
for i in bpy.data.images:
    if i.name.startswith('Body') and i.packed_file: open(f'{out}/{i.name}'+('.png' if i.file_format=='PNG' else '.jpg'),'wb').write(i.packed_file.data)
