"""The swamp set as masks for the background painting: place, normal, what it is, light from behind, sky light.
blender -b assets/environment/environment.blend --python scripts/arc/setpass.py -- <arc.blend> <out.npz> <width> <samples> <x y z yaw of the girl in the set>"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector,Matrix
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import angular as AN, planes as PL
a_=sys.argv[sys.argv.index('--')+1:]; out=a_[1]; W=int(a_[2]); SP=int(a_[3]); gx,gy,gz,gyaw=map(float,a_[4:8]); D=bpy.data; sc=bpy.context.scene; r=sc.render; vl=bpy.context.view_layer; t0=time.time()
with D.libraries.load(a_[0]) as (f,t): t.objects=['ArcCam']
cam=t.objects[0]; sc.collection.objects.link(cam); M=Matrix.Translation((gx,gy,gz))@Matrix.Rotation(math.radians(gyaw),4,'Z'); q=cam.location.copy(),cam.rotation_euler.to_matrix().to_4x4(); cam.matrix_world=M@Matrix.Translation(q[0])@q[1]; sc.camera=cam
CLS=dict(water=1,pad=2,grass=3,leaf=4,wood=5,rock=6); show={}
for o in D.objects:
    if o.type=='LIGHT': o.hide_render=True; continue
    if o.type not in('MESH','CURVE'): continue
    n=o.name; m=o.data.materials[0].name if o.data.materials and o.data.materials[0] else ''
    if n in('Sunbeams','RainSparkle') or 'eam' in m or 'Mist' in m or 'Sparkle' in m or 'Girl' in n: o.hide_render=True; continue
    c='water' if m.startswith('Water2') else 'pad' if m=='Pad' or n=='Dew' else 'grass' if m.startswith('Grass') else 'leaf' if m=='Foliage' or 'Moss' in m or 'Petal' in m or 'Leaf' in m else 'rock' if 'Rock' in m or n=='Pebbles' else 'wood'; o.pass_index=CLS[c]
    if not o.hide_render: show[(m,c)]=show.get((m,c),0)+1
print('SET',show)
vl.update(); Ci=np.array(cam.matrix_world.inverted()); dg=bpy.context.evaluated_depsgraph_get(); cutn=0
for o in [o for o in D.objects if o.type=='MESH' and not o.hide_render and o.pass_index in(5,6)]:
    b=np.array([list(o.matrix_world@Vector(c))+[1] for c in o.bound_box])@Ci.T; z=-b[:,2]; f_=cam.data.lens/18
    if z.max()<20 or z.min()>2600: continue
    if z.min()>20:
        x,y=b[:,0]/z*f_,b[:,1]/z*f_*16/9
        if x.min()>1 or x.max()<-1 or y.min()>1 or y.max()<-1: continue
    e=o.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); N=len(me.vertices)
    if N<150 or N>260000: continue
    me.transform(e.matrix_world); V_=np.empty(N*3,np.float32); me.vertices.foreach_get('co',V_); V_=V_.reshape(-1,3); T_=AN.tri(me)
    if len(T_)<100: continue
    di=np.sort(np.ptp(V_,axis=0)); size=float(np.clip(di[1]*.30,4,34)); lab,_=PL.groups(V_,T_,size,(),False,10,near=1.8); Vn,Nn=PL.cut(V_,V_,T_,lab,.95,it=120); AN.apply(me,Vn,T_,Nn,lab); q=D.objects.new('Cut_'+o.name,me); sc.collection.objects.link(q); q.pass_index=o.pass_index; o.hide_render=True; cutn+=1
print('CUT',cutn,round(time.time()-t0,1),flush=True)
m=D.materials.new('Passes'); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); n=lambda k,**p:(lambda x:([setattr(x,a,b) for a,b in p.items()],x)[1])(t.nodes.new(k)); L=t.links.new; b=n('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value=(1,1,1,1); tr=n('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value=(1,1,1,1); mx=n('ShaderNodeMixShader'); mx.inputs[0].default_value=.35; o_=n('ShaderNodeOutputMaterial'); L(b.outputs[0],mx.inputs[1]); L(tr.outputs[0],mx.inputs[2]); L(mx.outputs[0],o_.inputs[0]); geo=n('ShaderNodeNewGeometry')
def aov(name,sock,val=False):
    x=vl.aovs.add(); x.name=name; x.type='VALUE' if val else 'COLOR'; y=n('ShaderNodeOutputAOV'); y.aov_name=name; L(sock,y.inputs['Value' if val else 'Color'])
aov('Pw',geo.outputs['Position']); aov('Nw',geo.outputs['Normal']); aov('Id',n('ShaderNodeObjectInfo').outputs['Object Index'],True); aov('Rn',n('ShaderNodeObjectInfo').outputs['Random'],True); aov('Ri',geo.outputs['Random Per Island'],True); vl.material_override=m
def group(l,g):
    if g not in vl.lightgroups: vl.lightgroups.add(name=g)
    l.lightgroup=g
SUNS=dict(back=((.45,.75,.50),4.),side=((-.86,-.30,.60),4.))
R3=Matrix.Rotation(math.radians(gyaw),3,'Z')
for g,(d,an) in SUNS.items(): l=D.lights.new(g,'SUN'); l.energy=math.pi; l.angle=math.radians(an); o=D.objects.new(g,l); sc.collection.objects.link(o); o.rotation_euler=(R3@Vector(d)).to_track_quat('Z','Y').to_euler(); group(o,g)
w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1); vl.lightgroups.add(name='sky'); w.lightgroup='sky'
r.engine='CYCLES'; c=sc.cycles; p=bpy.context.preferences.addons['cycles'].preferences; K=None
for k in ('OPTIX','METAL','CUDA'):
    try:
        p.compute_device_type=k; p.get_devices()
        if any(x.type==k for x in p.devices): [setattr(x,'use',x.type==k) for x in p.devices]; K=k; break
    except TypeError: pass
c.device='GPU' if K else 'CPU'; c.use_adaptive_sampling=False; c.use_denoising=False; c.max_bounces=0; c.pixel_filter_type='BOX'; c.filter_width=.01; c.use_light_tree=False; r.use_motion_blur=False; r.film_transparent=True; r.use_compositing=False; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=round(W/19.2); r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='32'
def shoot(f,sp): c.samples=sp; r.filepath=f; bpy.ops.render.render(write_still=True)
import OpenImageIO as oiio
def load(f):
    i=oiio.ImageInput.open(f); R={}; s=0
    while i.seek_subimage(s,0):
        sp=i.spec(); d=np.asarray(i.read_image(s,0,0,sp.nchannels,'float'),np.float32).reshape(sp.height,sp.width,-1)
        for j,ch in enumerate(sp.channelnames): k=ch.split('.'); R.setdefault(k[-2] if len(k)>1 else 'x',{})[k[-1]]=d[...,j]
        s+=1
    i.close(); os.remove(f); return R
shoot(out+'.a.exr',1); R=load(out+'.a.exr'); print('clean',round(time.time()-t0),flush=True); shoot(out+'.b.exr',SP); RL=load(out+'.b.exr'); pk=lambda k:np.stack([R[k][q] for q in 'RGB'],-1); one=lambda R,k:list(R[k].values())[0]
np.savez(out,P=pk('Pw'),N=pk('Nw').astype(np.float16),I=np.rint(one(R,'Id')).astype(np.uint8),RN=one(R,'Rn').astype(np.float16),RI=one(R,'Ri').astype(np.float16),L_back=one(RL,'Combined_back').astype(np.float16),L_side=one(RL,'Combined_side').astype(np.float16),L_sky=one(RL,'Combined_sky').astype(np.float16),cam=np.array(cam.matrix_world),lens=cam.data.lens); print('saved set',K,round(time.time()-t0),'s')
