"""pictures for the move videos: blender -b girl_rig_light.blend -P video.py -- outdir [every=1] Name [Name ...]
each move is shown from several sides, one after the other; loops walk on across the floor"""
import bpy,sys,math,os,numpy as np
from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; out=a.pop(0); EV=1
if a[0].startswith('every='): EV=int(a.pop(0)[6:])
sc=bpy.context.scene; A=bpy.data.objects['GirlRig']; rad=math.radians
#        name: (how many times a loop is played per view, camera angles: 0 = front, 90 = her left side, 180 = back)
SHOW=dict(Idle=(1,(20,)),Walk=(3,(25,90)),Run=(2,(90,)),Run_LookBack=(1,(25,90)),Skid_TurnAround=(1,(60,-35)),Run_TurnLeft=(1,(0,60,180)),Run_TurnRight=(1,(0,-60,180)),Run_Leap=(1,(85,25)),Run_Duck=(1,(80,25)),Run_Stop=(1,(65,)),Sneak=(3,(40,90)),Sneak_Sideways=(2,(25,)),Look_Around=(1,(15,)))
w=bpy.data.worlds.new('sky'); sc.world=w; w.use_nodes=True; nt=w.node_tree; bg=nt.nodes['Background']; tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); cr=nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(tc.outputs['Generated'],sp.inputs[0]); nt.links.new(sp.outputs[2],cr.inputs[0]); nt.links.new(cr.outputs[0],bg.inputs[0]); e=cr.color_ramp.elements; e[0].position=0.; e[0].color=(.78,.86,.88,1); e[1].position=.38; e[1].color=(.16,.42,.80,1); bg.inputs[1].default_value=.95
def lamp(rx,rz,en,col,soft): l=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); l.data.energy=en; l.data.color=col; l.data.angle=rad(soft); l.rotation_euler=(rad(rx),0,rad(rz)); sc.collection.objects.link(l); return l
KEY=lamp(44,-38,4.3,(1,.92,.76),1.5); FILL=lamp(62,120,.9,(.70,.82,1),20); FILL.data.use_shadow=False
bpy.ops.mesh.primitive_plane_add(size=160); g=bpy.context.object; m=bpy.data.materials.new('floor'); m.use_nodes=True; nt=m.node_tree; B=nt.nodes['Principled BSDF']; B.inputs['Roughness'].default_value=.95; B.inputs['Specular IOR Level'].default_value=.1
br=nt.nodes.new('ShaderNodeTexBrick'); tc=nt.nodes.new('ShaderNodeTexCoord'); nt.links.new(tc.outputs['Object'],br.inputs['Vector']); br.offset=0; br.inputs['Scale'].default_value=1; br.inputs['Brick Width'].default_value=1; br.inputs['Row Height'].default_value=1; br.inputs['Mortar Size'].default_value=.012; br.inputs['Color1'].default_value=(.50,.42,.29,1); br.inputs['Color2'].default_value=(.44,.37,.255,1); br.inputs['Mortar'].default_value=(.24,.19,.13,1)
lw=nt.nodes.new('ShaderNodeCameraData'); mp=nt.nodes.new('ShaderNodeMapRange'); nt.links.new(lw.outputs['View Distance'],mp.inputs[0]); mp.inputs[1].default_value=10; mp.inputs[2].default_value=45; mp.inputs[4].default_value=.9; mx=nt.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; ci=[i for i in mx.inputs if i.type=='RGBA']; nt.links.new(mp.outputs[0],mx.inputs[0]); nt.links.new(br.outputs[0],ci[0]); ci[1].default_value=(.60,.60,.52,1); nt.links.new([o for o in mx.outputs if o.type=='RGBA'][0],B.inputs['Base Color']); g.data.materials.append(m)
c=bpy.data.objects.new('cam',bpy.data.cameras.new('cam')); sc.collection.objects.link(c); sc.camera=c; c.data.lens=50; r=sc.render; r.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'; sc.eevee.taa_render_samples=int(os.environ.get('SAMP',16)); r.resolution_x,r.resolution_y,r.resolution_percentage=1280,720,int(os.environ.get('PCT',100)); r.image_settings.file_format='JPEG'; r.image_settings.quality=95; r.use_persistent_data=True; import time
if os.environ.get('DEV'):
    r.engine='CYCLES'; p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type=os.environ['DEV']; p.get_devices(); [setattr(d,'use',d.type==os.environ['DEV']) for d in p.devices]; print('ROW devices',[(d.name,d.type) for d in p.devices if d.use]); sc.cycles.device='GPU'; sc.cycles.samples=int(os.environ.get('SAMP',64)); sc.cycles.use_denoising=True; sc.cycles.denoiser='OPENIMAGEDENOISE'; sc.cycles.denoising_use_gpu=True; sc.cycles.max_bounces=4; sc.cycles.use_adaptive_sampling=True
T0=time.time(); print('ROW start',bpy.app.version_string,flush=True)
bpy.data.objects['Skirt'].modifiers['Fit over legs'].show_viewport=False   # only worked out once, in the render
os.makedirs(out,exist_ok=True)
def smooth(X,s):
    if s<=0 or len(X)<3: return X
    k=np.exp(-.5*(np.arange(-3*s,3*s+1)/s)**2); k/=k.sum(); p=int(3*s); v0,v1=X[1]-X[0],X[-1]-X[-2]; Y=np.vstack([X[0]+v0*(i-p) for i in range(p)]+[X]+[X[-1]+v1*(i+1) for i in range(p)]); return np.stack([np.convolve(Y[:,j],k,'valid') for j in range(X.shape[1])],1)
for n in a:
    reps,views=SHOW[n]; act=bpy.data.actions[n]; A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; T=int(act.frame_end); loop=int(act['loop']); step=Vector(act['step']); q=0
    seq=[(1+f,step*i) for i in range(reps) for f in range(loop)] if loop else [(f,Vector()) for f in range(1,T+1)]
    H=[]
    for f,o in seq: A.location=o; sc.frame_set(f); H.append((A.matrix_world@A.pose.bones['Hips'].head)[:])
    H=np.array(H); C=smooth(H[:,:2],6 if not loop or n!='Idle' else 0)
    for vi,an in enumerate(views):
        s_=rad(an); D={'Run_Leap':5.9,'Skid_TurnAround':5.7,'Run_Stop':5.5}.get(n,5.2); zc={'Run_Leap':1.12,'Skid_TurnAround':.88}.get(n,.95); KEY.rotation_euler[2]=s_+rad(-42); FILL.rotation_euler[2]=s_+rad(115)
        for i,(f,o) in enumerate(seq):
            if i%EV: continue
            A.location=o; sc.frame_set(f); t=Vector((C[i,0],C[i,1],zc)); c.location=t+Vector((math.sin(s_)*D,-math.cos(s_)*D,.42)); c.rotation_euler=(t-c.location).to_track_quat('-Z','Y').to_euler(); r.filepath=f'{out}/{n}_{vi}_{i:04d}.jpg'; t1=time.time(); bpy.ops.render.render(write_still=True); print('ROW pic',i,'%.2f s'%(time.time()-t1),flush=True)
            if i+1>=int(os.environ.get('NPIC',99)): break
    print('DONE',n,len(seq)*len(views),'%.1f s'%(time.time()-T0),flush=True)
