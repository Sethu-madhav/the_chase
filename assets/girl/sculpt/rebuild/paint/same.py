# SCULPT=<repo>/assets/girl/sculpt must be set
# blender -b -P same.py -- full|light : painted file against the parts file, point by point
import os,bpy,sys,numpy as np
v=sys.argv[-1]; D=os.path.join(os.environ['SCULPT'],'')
def read(f):
    bpy.ops.wm.open_mainfile(filepath=f); R={}
    for o in bpy.data.objects:
        if o.type!='MESH': continue
        p=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',p); q=np.empty(len(o.data.loops),np.int32); o.data.loops.foreach_get('vertex_index',q); R[o.name]=(p.reshape(-1,3),q,np.array(o.matrix_world),sum(e.is_loose for e in o.data.edges),len(o.data.polygons))
    return R
a=read(D+f'girl_parts_{v}.blend'); b=read(D+f'girl_painted_{v}.blend'); print('ROW same objects',sorted(a)==sorted(b))
for n in sorted(a): print('ROW',v,n,'faces',a[n][4],b[n][4],'same faces',np.array_equal(a[n][1],b[n][1]),'moved max mm',float(np.abs(a[n][0]-b[n][0]).max()*1000),'same place',np.array_equal(a[n][2],b[n][2]))
print('ROW images',[(i.name,tuple(i.size),bool(i.packed_file)) for i in bpy.data.images if i.type=='IMAGE']); print('ROW materials',[(o.name,[m.name for m in o.data.materials]) for o in bpy.data.objects if o.type=='MESH'][:3],'gold',bpy.data.objects['Girl'].get('gold_lines'),'missing',[i.name for i in bpy.data.images if i.type=='IMAGE' and not i.has_data and not i.packed_file])
