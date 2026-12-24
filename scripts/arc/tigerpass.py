"""The hunter as masks, standing in the dark bush of the same set and camera as setpass.py.
blender -b assets/tiger/tiger.blend --python scripts/arc/tigerpass.py -- <arc.blend> <out.npz> <width> <samples> <x y z yaw of the girl in the set> <screen x> <screen y> <distance> [turn]"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector,Matrix
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import angular as AN, planes as PL
a_=sys.argv[sys.argv.index('--')+1:]; out=a_[1]; W=int(a_[2]); SP=int(a_[3]); gx,gy,gz,gyaw,sx,sy,dist=map(float,a_[4:11]); turn=float(a_[11]) if len(a_)>11 else 0.; D=bpy.data; sc=bpy.context.scene; r=sc.render; vl=bpy.context.view_layer; t0=time.time()
with D.libraries.load(a_[0]) as (f,t): t.objects=['ArcCam']
cam=t.objects[0]; sc.collection.objects.link(cam); M=Matrix.Translation((gx,gy,gz))@Matrix.Rotation(math.radians(gyaw),4,'Z'); q=cam.location.copy(),cam.rotation_euler.to_matrix().to_4x4(); cam.matrix_world=M@Matrix.Translation(q[0])@q[1]; sc.camera=cam; vl.update(); C=cam.matrix_world; R3=Matrix.Rotation(math.radians(gyaw),3,'Z')
rig=D.objects['Tiger_Rig']; rig.animation_data.action=D.actions['Walk']; sc.frame_set(4); keep=('Tiger_Body','Tiger_Fur','Tiger_Whiskers')
for o in D.objects:
    if o.type in('MESH','LIGHT','CURVE') and o.name not in keep: o.hide_render=True
# head to the wanted spot of the picture, looking at the camera
w=D.objects['Tiger_Whiskers']; bb=[w.matrix_world@Vector(c) for c in w.bound_box]; nose=sum(bb,Vector())/8; hf=18./cam.data.lens; v=Vector(((sx-.5)*2*hf,(.5-sy)*2*hf*9/16,-1)); goal=C@(v*dist/v.length); to=(C.translation-goal); yaw=math.atan2(to.y,to.x)-math.pi+math.radians(turn); T=Matrix.Translation(goal)@Matrix.Rotation(yaw,4,'Z')@Matrix.Translation(-nose)
def root(o): return root(o.parent) if o.parent else o
top=list({root(o).name:root(o) for o in (rig,w,D.objects['Tiger_Body'],D.objects['Tiger_Fur'])}.values())
for o in top: o.matrix_world=T@o.matrix_world
vl.update(); print('TIGER',nose[:],goal[:],[o.name for o in top])
# cut the head and body into planes; the fur is drawn afterwards with strokes
bo=D.objects['Tiger_Body']; q=bo.modifiers.new('w','WELD'); q.merge_threshold=.02; q=bo.modifiers.new('s','SUBSURF'); q.subdivision_type='SIMPLE'; q.levels=q.render_levels=2; dg=bpy.context.evaluated_depsgraph_get(); e=bo.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); N=len(me.vertices); V_=np.empty(N*3,np.float32); me.vertices.foreach_get('co',V_); V_=V_.reshape(-1,3); T_=AN.tri(me)
uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers['UVMap'].data.foreach_get('uv',uv); uv=uv.reshape(-1,2); lv=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv); ey=(uv[:,0]>.485)&(uv[:,0]<.575)&(np.minimum(uv[:,1],1-uv[:,1])<.085)&(uv[:,1]>=0)&(uv[:,1]<=1); E_=V_[np.unique(lv[ey])]; mid=E_.mean(0); side=E_-mid; ax=np.linalg.svd(side,full_matrices=False)[2][0]; c1,c2=E_[side@ax>0].mean(0),E_[side@ax<0].mean(0); de=np.minimum(np.linalg.norm(V_-c1,axis=1),np.linalg.norm(V_-c2,axis=1)); print('EYES',c1.round(1),c2.round(1),ey.sum())
head=np.linalg.norm(V_-mid,axis=1); hz=lambda P:np.where(np.linalg.norm(P-mid,axis=1)<30,.52,1.); lab,_=PL.groups(V_,T_,9.,(),False,10,hz,near=2.2); Vn,Nn=PL.cut(V_,V_,T_,lab,np.clip((de-2.2)/2.2,0,.95),it=160); AN.apply(me,Vn,T_,Nn,lab); eo=AN.edges(Vn,T_,Nn,lab); print('cut tiger',N,lab.max()+1,round(time.time()-t0,1)); po=D.objects.new('Tiger_Cut',me); sc.collection.objects.link(po); bo.hide_render=True; D.objects['Tiger_Fur'].hide_render=True
m0={n:D.materials[n] for n in('Tiger_Skin','Tiger_Fur','Whisker')}
def aov(name): x=vl.aovs.add(); x.name=name; x.type='COLOR'
for k in('Pw','Nw','Co','Uv'): aov(k)
for mn,m in m0.items():
    t=m.node_tree; n=lambda k,**p:(lambda x:([setattr(x,a,b) for a,b in p.items()],x)[1])(t.nodes.new(k)); L=t.links.new; geo=n('ShaderNodeNewGeometry'); out_=next(x for x in t.nodes if x.type=='OUTPUT_MATERIAL'); b=n('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value=(1,1,1,1); L(b.outputs[0],out_.inputs[0]); src=t.nodes['Image Texture'].outputs[0] if mn=='Tiger_Skin' else next(x for x in t.nodes if x.type=='ATTRIBUTE' and x.attribute_name=='furcol').outputs['Color'] if mn=='Tiger_Fur' else None
    for k,s in (('Pw',geo.outputs['Position']),('Nw',geo.outputs['Normal']),('Co',src),('Uv',n('ShaderNodeUVMap').outputs[0] if mn=='Tiger_Skin' else None)):
        y=n('ShaderNodeOutputAOV'); y.aov_name=k
        if s: L(s,y.inputs['Color'])
        else: y.inputs['Color'].default_value=(.8,.8,.75,1) if k=='Co' else (-1,-1,-1,1)
def group(l,g):
    if g not in vl.lightgroups: vl.lightgroups.add(name=g)
    l.lightgroup=g
for g,(d,an) in dict(back=((-.55,.75,.62),6.),side=((-.86,-.40,.35),8.)).items(): l=D.lights.new(g,'SUN'); l.energy=math.pi; l.angle=math.radians(an); o=D.objects.new(g,l); sc.collection.objects.link(o); o.rotation_euler=(R3@Vector(d)).to_track_quat('Z','Y').to_euler(); group(o,g)
wo=D.worlds.new('W'); sc.world=wo; wo.use_nodes=True; wo.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1); vl.lightgroups.add(name='sky'); wo.lightgroup='sky'
r.engine='CYCLES'; c=sc.cycles; p=bpy.context.preferences.addons['cycles'].preferences; K=None
for k in ('OPTIX','METAL','CUDA'):
    try:
        p.compute_device_type=k; p.get_devices()
        if any(x.type==k for x in p.devices): [setattr(x,'use',x.type==k) for x in p.devices]; K=k; break
    except TypeError: pass
c.device='GPU' if K else 'CPU'; c.use_adaptive_sampling=False; c.use_denoising=False; c.max_bounces=0; c.pixel_filter_type='BOX'; c.use_light_tree=False; r.use_motion_blur=False; r.film_transparent=True; r.use_compositing=False; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=round(W/19.2); r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='32'; c.filter_width=1.; c.samples=SP; r.filepath=out+'.exr'; bpy.ops.render.render(write_still=True)
import OpenImageIO as oiio
i=oiio.ImageInput.open(out+'.exr'); R={}; s=0
while i.seek_subimage(s,0):
    sp=i.spec(); d=np.asarray(i.read_image(s,0,0,sp.nchannels,'float'),np.float32).reshape(sp.height,sp.width,-1)
    for j,ch in enumerate(sp.channelnames): k=ch.split('.'); R.setdefault(k[-2] if len(k)>1 else 'x',{})[k[-1]]=d[...,j]
    s+=1
i.close(); os.remove(out+'.exr'); pk=lambda k:np.stack([R[k][q] for q in 'RGB'],-1); one=lambda k:list(R[k].values())[0]; al=R['Combined']['A']
np.savez(out,P=pk('Pw'),N=pk('Nw'),C=pk('Co'),U=pk('Uv')[...,:2],A=al,**{'L_'+g:one('Combined_'+g) for g in('back','side','sky')},nose=np.array(goal),eyes=np.stack([c1,c2]),**{'E'+k+'|Tiger':v for k,v in eo.items()},T=np.array(T)); print('saved tiger',K,round(time.time()-t0),'s',al.sum())
