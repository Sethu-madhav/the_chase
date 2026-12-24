"""blender -b girl.blend --python girl_look.py -- <outdir> <samples> <size %> <view> ...   views: front side back face face34 (add :r for a close crop); cream paper background like the character sheet"""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as Vec
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); a=sys.argv[sys.argv.index('--')+1:]; out,sp,pc=a[0],int(a[1]),int(a[2]); sc=bpy.context.scene; g=bpy.data.objects['Girl_Rig']; os.makedirs(out,exist_ok=True)
r=sc.render; r.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.eevee.use_raytracing=True; sc.view_settings.view_transform='Standard'; r.resolution_percentage=pc; r.film_transparent=False
w=bpy.data.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.80,.76,.68,1); w.node_tree.nodes['Background'].inputs[1].default_value=.62; t_=w.node_tree; b1=t_.nodes['Background']; b2=t_.nodes.new('ShaderNodeBackground'); b2.inputs[0].default_value=(.925,.835,.655,1); mx_=t_.nodes.new('ShaderNodeMixShader'); lp=t_.nodes.new('ShaderNodeLightPath'); t_.links.new(lp.outputs['Is Camera Ray'],mx_.inputs[0]); t_.links.new(b1.outputs[0],mx_.inputs[1]); t_.links.new(b2.outputs[0],mx_.inputs[2]); t_.links.new(mx_.outputs[0],t_.nodes['World Output'].inputs[0])
def sun(n,rot,e,c,ang): l=bpy.data.lights.new(n,'SUN'); l.energy=e; l.color=c; l.angle=math.radians(ang); o=bpy.data.objects.new(n,l); o.rotation_euler=[math.radians(q) for q in rot]; sc.collection.objects.link(o); return o
KEY=sun('Key',(52,0,-38),2.6,(1,.95,.86),7); FILL=sun('Fill',(64,0,60),.55,(.86,.92,1),40); RIM=sun('Rim',(-58,0,25),.9,(1,.97,.9),12)
me=bpy.data.meshes.new('Floor'); me.from_pydata([(-3000,-3000,0),(3000,-3000,0),(3000,3000,0),(-3000,3000,0)],[],[(0,1,2,3)]); fl=bpy.data.objects.new('Floor',me); sc.collection.objects.link(fl); m=bpy.data.materials.new('Paper'); m.use_nodes=True; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(.72,.67,.57,1); b.inputs['Roughness'].default_value=1; b.inputs['Specular IOR Level'].default_value=0; me.materials.append(m)
if os.environ.get('SHEET'): fl.is_shadow_catcher=True; r.film_transparent=True; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGBA'
cam=bpy.data.objects.new('Cam',bpy.data.cameras.new('Cam')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=9000
def shot(yaw,tgt,dist,lens,pitch,res): t=Vec(tgt); y,p=math.radians(yaw),math.radians(pitch); c=t+Vec((math.sin(y)*math.cos(p),-math.cos(y)*math.cos(p),math.sin(p)))*dist; cam.location=c; cam.rotation_euler=(t-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=lens; r.resolution_x,r.resolution_y=res
try:
    import girl_pose; POSE=girl_pose
except ImportError: POSE=None
e_=g.matrix_world@g.data.bones['mixamorig:Leye'].head_local; H=(0,-9,e_.z+1.)
VIEWS=dict(front=(0,(0,0,76),620,85,3,(900,1200),'stand'),back=(180,(0,0,76),620,85,3,(900,1200),'stand'),side=(90,(0,0,76),620,85,3,(900,1200),'reach'),face=(0,H,112,85,1,(1000,1000),'stand'),face34=(-42,H,122,85,3,(1000,1000),'look'),head34=(35,H,200,85,8,(1000,1000),'stand'),headback=(160,(0,0,122),260,85,8,(1000,1000),'stand'),waist=(-24,(-6,-4,74),150,85,4,(1000,800),'stand'),feet=(-32,(-2,-6,11),130,85,14,(1000,700),'stand'),spear=(-8,(-38,-12,138),120,85,1,(700,1000),'stand'),ready=(48,(0,0,60),520,85,5,(1200,1000),'ready'),hand=(-10,(-33,-12,92),110,85,2,(1000,1000),'stand'),run=(-62,(0,0,70),620,85,5,(1200,1100),'run'),
    backpack=(180,(0,0,88),640,85,4,(1100,1200),'carry'),back34=(145,(0,0,88),640,85,8,(1100,1200),'carry'),carry=(-18,(0,0,88),640,85,3,(1100,1200),'carry'),loops=(168,(2,0,92),210,85,6,(1000,1000),'carry'),hair=(38,(4,-6,e_.z+2.),118,85,4,(1000,1000),'carry'),pick=(-22,(-2,-10,112),240,85,3,(1000,1000),'pick'),lily=(-14,(-6,-24,112),86,85,16,(1000,1000),'pick'),draw=(150,(-4,0,112),330,85,8,(1000,1000),'draw'),runback=(140,(0,0,80),660,85,10,(1100,1200),'run'))
KEYS=dict(tender=dict(Smile=.9,Soft=.9,Brows=.3),smile=dict(Smile=1.,Soft=.45,Brows=.6),blink=dict(Blink=1.),fierce=dict(Frown=1.,Open=.25))
if a[3:4]==['film']:                                              # film <frames> [k n]: her run with spear and lily, camera going round from her face to her back; k n = only every n-th frame, from k
    from girl_sim import play,simulate
    N=int(a[4]); play(g,'FastRun',1); simulate(-26,N,g); P_=__import__('girl_props'); P_.spear('back'); P_.lily('hair'); k_,n_=map(int,(a[5:7] or (0,1)))
    for f in range(1+k_,N+1,n_):
        sc.frame_set(f); q=g.matrix_world@g.pose.bones['mixamorig:Hips'].head; u=(f-1)/(N-1); u=u*u*(3-2*u); KEY.rotation_euler=(math.radians(52),0,math.radians(-14+150*u)); RIM.rotation_euler=(math.radians(-58),0,math.radians(65+140*u)); shot(38+124*u,(q.x,q.y,80),600,85,6,(1200,1200)); r.filepath=f'{out}/{f:04d}.png'; bpy.ops.render.render(write_still=True)
    print('done film'); sys.exit()
for n in a[3:]:
    n,_,kx=n.partition(':')
    for o in bpy.data.objects:
        if o.type=='MESH' and o.data.shape_keys:
            for k_ in o.data.shape_keys.key_blocks[1:]: k_.slider_min=-1; k_.value=KEYS.get(kx,{}).get(k_.name,0)
    yw,t,d,l,p,res,ps=VIEWS[n]; tt=Vec(t)
    if POSE: off=POSE.pose(ps); tt=tt+Vec(off if off is not None and n in('ready','run','runback') else (0,0,0))
    shot(yw,tt,d,l,p,res)
    if 90<abs(yw)<=180: KEY.rotation_euler=(math.radians(52),0,math.radians(142+(yw-180)*.6)); RIM.rotation_euler=(math.radians(-58),0,math.radians(205))
    else: KEY.rotation_euler=(math.radians(52),0,math.radians(-38+yw*.6)); RIM.rotation_euler=(math.radians(-58),0,math.radians(25+yw))
    r.filepath=f'{out}/{n}{kx}.png'; bpy.ops.render.render(write_still=True); print('done',n,flush=True)
