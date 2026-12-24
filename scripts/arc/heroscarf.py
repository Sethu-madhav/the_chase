"""A crimson scarf that really falls around her neck: a tube of cloth hangs from a roll around her neck, then its lower edge is pushed up so it bunches into folds (cloth simulation).  blender -b <hero.blend> --python scripts/arc/heroscarf.py -- <out.blend>"""
import bpy,sys,math,time,numpy as np
D=bpy.data; sc=bpy.context.scene; dg=bpy.context.evaluated_depsgraph_get(); V,Fc=[],[]; n=0; out=sys.argv[-1]; t0=time.time()
for k in('Girl_Body','Girl_Top'):
    e=D.objects[k].evaluated_get(dg); me=e.to_mesh(); me.calc_loop_triangles(); v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); m=np.array(e.matrix_world); v=v.reshape(-1,3)@m[:3,:3].T+m[:3,3]; f=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',f); f=f.reshape(-1,3); q=v[f][:,:,2]; f=f[(q>90).all(1)&(q<119.5).all(1)]; u,i=np.unique(f,return_inverse=True); V.append(v[u]); Fc.append(i.reshape(-1,3)+n); n+=len(u); e.to_mesh_clear()
B=D.meshes.new('Block'); B.from_pydata(np.concatenate(V).tolist(),[],np.concatenate(Fc).tolist()); bo=D.objects.new('Block',B); sc.collection.objects.link(bo); dm=bo.modifiers.new('d','DECIMATE'); dm.ratio=.08; bo.modifiers.new('c','COLLISION'); bo.collision.thickness_outer=.9; bo.collision.cloth_friction=30.; bo.hide_render=True
nu,nv=150,64; u,v=np.meshgrid(np.linspace(0,2*math.pi,nu,endpoint=False),np.linspace(0,1,nv),indexing='ij'); HT=27.
def tube(zb,rb,tw=0.):
    K=np.array([[0,6.4,117.],[.10,6.9,120.],[.20,8.4,122.4],[.32,10.4,121.],[1,rb,zb]]); f=np.linspace(0,1,200); q=[np.interp(f,K[:,0],K[:,i]) for i in(1,2)]
    for _ in range(120): q=[np.r_[a[0],(a[2:]+a[:-2]+2*a[1:-1])/4,a[-1]] for a in q]
    r,z=[np.interp(v,f,a) for a in q]; w=sum(a*np.sin(k*u+s_*v*6.28+p) for k,s_,a,p in((2,.7,.30,.4),(3,-1.1,.30,2.),(5,1.4,.22,1.),(7,-2.,.14,4.))); r=r+w*np.clip(v*4,0,1); z=z+(.9*np.sin(u*1.+2.6)+.6*np.sin(2*u+.6)+.35*np.sin(3*u+4.))*np.clip(v*5,0,1)-2.0*np.clip(-np.sin(u),0,1)*np.clip(v*3,0,1); t=u+tw*v
    return np.stack([.7+r*np.cos(t)*1.10,-2.4+r*np.sin(t)*.95,z],-1)
X=tube(104.,19.2); X2=tube(113.4,15.6,.35); me=D.meshes.new('Scarf'); i=np.arange(nu*nv).reshape(nu,nv); j=np.roll(i,-1,0); me.from_pydata(X.reshape(-1,3).tolist(),[],np.stack([i[:,:-1],j[:,:-1],j[:,1:],i[:,1:]],-1).reshape(-1,4).tolist()); o=D.objects.new('Girl_Scarf',me); sc.collection.objects.link(o)
o.shape_key_add(name='Basis'); k=o.shape_key_add(name='Up'); k.data.foreach_set('co',X2.astype(np.float32).ravel()); k.value=0.; k.keyframe_insert('value',frame=2); k.value=1.; k.keyframe_insert('value',frame=20); g=o.vertex_groups.new(name='pin'); g.add(np.r_[i[:,0],i[:,-1]].tolist(),1.,'REPLACE')
c=o.modifiers.new('cloth','CLOTH'); s=c.settings; s.vertex_group_mass='pin'; s.quality=5; s.mass=.4; s.tension_stiffness=s.compression_stiffness=25; s.shear_stiffness=6; s.bending_stiffness=5.; s.tension_damping=s.compression_damping=8; s.bending_damping=1.; s.air_damping=1.5; cs=c.collision_settings; cs.collision_quality=2; cs.distance_min=.5; cs.use_self_collision=True; cs.self_distance_min=.7; cs.self_friction=12; sc.gravity=(0,0,-16.)
for ob in D.objects:
    if ob.type=='MESH' and ob not in(o,bo): ob.hide_viewport=True
f0=sc.frame_current; NF=27; c.point_cache.frame_start=1; c.point_cache.frame_end=NF
for f in range(1,NF+1):
    sc.frame_set(f)
    if f%5==0: print('SCARF frame',f,round(time.time()-t0,1),flush=True)
dg=bpy.context.evaluated_depsgraph_get(); m=D.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.shape_key_clear(); o.data=m
for ob in D.objects:
    if ob.type=='MESH': ob.hide_viewport=False
sm=o.modifiers.new('sm','SMOOTH'); sm.factor=.5; sm.iterations=3; sb=o.modifiers.new('s','SUBSURF'); sb.levels=sb.render_levels=2; so=o.modifiers.new('t','SOLIDIFY'); so.thickness=.8; so.offset=1; o.location.z=.9
p=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get('co',p); p=p.reshape(-1,3); a=m.attributes.new('rest','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',np.stack([u*13.,v*HT/.75,0*u],-1).astype(np.float32).ravel()); D.objects.remove(bo); sc.frame_set(f0); bpy.ops.wm.save_as_mainfile(filepath=out,compress=True); print('SCARF',p.min(0).round(1),p.max(0).round(1),round(time.time()-t0,1))
