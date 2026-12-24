"""Renders what the painter needs instead of a picture: place, normal, paint colour, place on the body, object number, and one light-and-shadow mask per lamp (Fortiche's way: light is finished in compositing).
blender -b <arc.blend> --python scripts/arc/passes.py -- <out.npz> <width> <samples> [file for the cut models, used by ink.py]"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import angular as AN; t0=time.time()
a_=sys.argv[sys.argv.index('--')+1:]; out=a_[0]; W=int(a_[1]); SP=int(a_[2]); D=bpy.data; sc=bpy.context.scene; r=sc.render; dg=bpy.context.evaluated_depsgraph_get()
CLS=dict(Body=1,Brows=2,Lash=3,Eye=4,Hair=5,Top=6,Headband=7,Wrap=8,Skirt=9,Lily=10,SpearTip=12,SpearLoops=13,Spear=11,Beads=14); cls=lambda n:next((v for k,v in CLS.items() if k in n),13)
src=[o for o in D.objects if o.type=='MESH' and o.name.startswith('Girl_') and not o.hide_render]; new=[]; ED={}
def attr(me,n,v,kind='FLOAT_VECTOR'):
    q=me.attributes.get(n) or me.attributes.new(n,kind,'POINT'); q.data.foreach_set('vector',np.asarray(v,np.float32).ravel())
for o in src:
    e=o.evaluated_get(dg); me=bpy.data.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); N=len(me.vertices); v=np.empty(N*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); t=np.zeros_like(v)
    if 'Hair' in o.name or 'Brows' in o.name:                      # direction of the strands
        ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); d=v[ed[:,1]]-v[ed[:,0]]; far=np.abs(ed[:,1]-ed[:,0])>=(8 if 'Hair' in o.name else 2); s=np.sign(ed[:,1]-ed[:,0])[:,None]; d=d*s; far&=~(np.abs(ed[:,1]-ed[:,0])==9) if 'Hair' in o.name else True
        for k in (0,1): np.add.at(t,ed[far,k],d[far])
    attr(me,'tan',t/np.maximum(np.linalg.norm(t,axis=1),1e-6)[:,None])
    if 'rest' not in me.attributes: attr(me,'rest',v)
    re_=np.empty(N*3,np.float32); me.attributes['rest'].data.foreach_get('vector',re_); T_=AN.tri(me); x=AN.sculpt(o.name,re_.reshape(-1,3),v,T_)
    if x:
        AN.apply(me,x[0],T_,x[1],x[2])
        if cls(o.name) in(1,6,8,9,12,13,14): ED[o.name]=AN.edges(x[0],T_,x[1],x[2])
    elif o.name=='Girl_Hair': h_=AN.hair(v,T_,re_.reshape(-1,3)); AN.apply(me,None,T_,h_[0],h_[1])
    q=D.objects.new('P_'+o.name,me); sc.collection.objects.link(q); q.pass_index=cls(o.name)+100*(len(new)+1); new.append(q)
for o in src: o.hide_render=True
for o in list(D.objects):
    if o.type=='LIGHT': D.objects.remove(o)
m=D.materials.new('Passes'); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); n=lambda k,**p:(lambda x:([setattr(x,a,b) for a,b in p.items()],x)[1])(t.nodes.new(k)); L=t.links.new; b=n('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value=(1,1,1,1); o_=n('ShaderNodeOutputMaterial'); L(b.outputs[0],o_.inputs[0]); geo=n('ShaderNodeNewGeometry')
vl=sc.view_layers[0]
def aov(name,sock,val=False):
    x=vl.aovs.add(); x.name=name; x.type='VALUE' if val else 'COLOR'; y=n('ShaderNodeOutputAOV'); y.aov_name=name; L(sock,y.inputs['Value' if val else 'Color'])
at=lambda k:n('ShaderNodeAttribute',attribute_name=k)
aov('Pw',geo.outputs['Position']); aov('Nw',geo.outputs['Normal']); aov('Rs',at('rest').outputs['Vector']); aov('Co',at('col').outputs['Color']); aov('Tg',at('tan').outputs['Vector']); aov('Pl',at('plane').outputs['Fac'],True); aov('Id',n('ShaderNodeObjectInfo').outputs['Object Index'],True)
for q in new: q.data.materials.clear(); q.data.materials.append(m); q.data.polygons.foreach_set('material_index',np.zeros(len(q.data.polygons),np.int32))
print('cut',round(time.time()-t0,1))
lily=np.array(D.objects['Girl_Lily'].matrix_world.translation)
def group(l,g):
    if g not in vl.lightgroups: vl.lightgroups.add(name=g)
    l.lightgroup=g
def sun(g,d,ang): l=D.lights.new(g,'SUN'); l.energy=math.pi; l.angle=math.radians(ang); o=D.objects.new(g,l); sc.collection.objects.link(o); o.rotation_euler=Vector(d).to_track_quat('Z','Y').to_euler(); group(o,g)
SUNS=dict(key=((-.86,-.42,.60),2.5),rim=((.62,.70,.42),3.),bounce=((.95,-.18,.02),30.))
for g,(d,an) in SUNS.items(): sun(g,d,an)
l=D.lights.new('lily','POINT'); l.energy=4*math.pi*math.pi*400.; l.shadow_soft_size=3.2; o=D.objects.new('lily',l); sc.collection.objects.link(o); o.location=lily+[0,-1.5,3.5]; group(o,'lily'); D.objects['P_Girl_Lily'].visible_shadow=False
w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1); vl.lightgroups.add(name='sky'); w.lightgroup='sky'
r.engine='CYCLES'; c=sc.cycles; p=bpy.context.preferences.addons['cycles'].preferences; K=None
for k in ('OPTIX','METAL','CUDA'):
    try:
        p.compute_device_type=k; p.get_devices()
        if any(x.type==k for x in p.devices): [setattr(x,'use',x.type==k) for x in p.devices]; K=k; break
    except TypeError: pass
c.device='GPU' if K else 'CPU'; c.samples=SP; c.use_adaptive_sampling=False; c.use_denoising=False; c.max_bounces=0; c.pixel_filter_type='BOX'; c.filter_width=.01; c.use_light_tree=False; r.use_motion_blur=False; r.film_transparent=True; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=round(W/19.2)
def shoot(f,sp): c.samples=sp; r.filepath=f; bpy.ops.render.render(write_still=True)
r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='32'; print('PASSES',K,flush=True); shoot(out+'.a.exr',1); shoot(out+'.b.exr',SP)
import OpenImageIO as oiio
def load(f):
    i=oiio.ImageInput.open(f); R={}; s=0
    while i.seek_subimage(s,0):
        sp=i.spec(); d=np.asarray(i.read_image(s,0,0,sp.nchannels,'float'),np.float32).reshape(sp.height,sp.width,-1)
        for j,ch in enumerate(sp.channelnames): k=ch.split('.'); R.setdefault(k[-2] if len(k)>1 else 'x',{})[k[-1]]=d[...,j]
        s+=1
    i.close(); os.remove(f); return R
R=load(out+'.a.exr'); RL=load(out+'.b.exr'); pk=lambda k:np.stack([R[k][q] for q in (('X','Y','Z') if 'X' in R[k] else ('R','G','B'))],-1); print({k:list(v) for k,v in R.items()})
O=dict(P=pk('Pw'),N=pk('Nw'),R=pk('Rs'),C=pk('Co').astype(np.float16),T=pk('Tg').astype(np.float16),I=np.rint(list(R['Id'].values())[0]).astype(np.int16),L=np.rint(list(R['Pl'].values())[0]).astype(np.int32))
for g in list(SUNS)+['lily','sky']: O['L_'+g]=list(RL['Combined_'+g].values())[0].astype(np.float16)
for q in new:
    me=q.data; N=len(me.vertices); g=lambda k:(lambda v:(me.attributes[k].data.foreach_get('vector',v),v.reshape(-1,3))[1])(np.empty(N*3,np.float32)); me.calc_loop_triangles(); t=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',t); i=str(q.pass_index); O['V'+i]=g('rest'); O['F'+i]=t.reshape(-1,3)
    if q.pass_index%100 in(2,5):                                   # strands at rest
        v=O['V'+i]; ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); gap=np.abs(ed[:,1]-ed[:,0]); far=(gap>=8)&(gap!=9) if q.pass_index%100==5 else gap>=2; d=(v[ed[:,1]]-v[ed[:,0]])*np.sign(ed[:,1]-ed[:,0])[:,None]; tt=np.zeros_like(v); [np.add.at(tt,ed[far,k],d[far]) for k in(0,1)]; O['T'+i]=tt/np.maximum(np.linalg.norm(tt,axis=1),1e-6)[:,None]
for n_,e_ in ED.items(): O.update({f'E{q_}|{n_}':v_ for q_,v_ in e_.items()})
O['names']=np.array([f'{q.pass_index}:{q.name}' for q in new]); cam=sc.camera; O['cam']=np.array(cam.matrix_world); O['lily']=lily; O['suns']=np.array([Vector(d).normalized()[:] for d,_ in SUNS.values()]); O['lens']=cam.data.lens; np.savez(out,**O); print('saved',O['I'].shape)

if len(a_)>3:
    for o in list(D.objects):
        if o not in new and o!=cam: D.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a_[3]),compress=False)
print('all',round(time.time()-t0,1))
