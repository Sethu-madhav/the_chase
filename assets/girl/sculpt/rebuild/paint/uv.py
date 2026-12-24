# blender -b -P uv.py -- blend out.npz obj... : smart unwrap, head apart
import bpy,sys,time,numpy as np,bmesh,math
a=sys.argv[sys.argv.index('--')+1:]; bpy.ops.wm.open_mainfile(filepath=a[0]); K=1.62/1550
for n in a[2:]:
    t=time.time(); o=bpy.data.objects[n]; bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o; me=o.data; nf=len(me.polygons)
    part=np.zeros(nf,bool)
    if n=='Girl':
        v=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); c=np.empty(nf*3); me.polygons.foreach_get('center',c); c=c.reshape(-1,3); row=1837-c[:,2]/K; part=(row<592)&(np.abs(c[:,0]/K)<60)|(row<540)
    if not me.uv_layers: me.uv_layers.new(name='UVMap')
    out=np.zeros((nf*3,2),np.float32)
    for p in ((False,True) if n=='Girl' else (False,)):
        me.polygons.foreach_set('select',part==p); me.update(); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.object.mode_set(mode='OBJECT'); me.polygons.foreach_set('select',part==p); bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(66),island_margin=.0012,area_weight=0,correct_aspect=False,scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT'); print('UV',n,p,round(time.time()-t,1),flush=True)
        u=np.empty(nf*6,np.float32); me.uv_layers[0].data.foreach_get('uv',u); u=u.reshape(-1,3,2); out=out.reshape(-1,3,2); out[part==p]=u[part==p]
    f=np.empty(nf*3,np.int32); me.loops.foreach_get('vertex_index',f); np.savez(f'{a[1]}_{n}.npz',uv=out.reshape(-1,3,2),part=part,F=f.reshape(-1,3)); A=np.abs(np.cross(*(lambda q:(q[:,1]-q[:,0],q[:,2]-q[:,0]))(out.reshape(-1,3,2)))).reshape(-1)/2; print('UV',n,'use',[round(float(A[part==p].sum()),3) for p in (False,True)])
