"""blender -b girl.blend --python girl_3_showreel.py -- <outdir> <samples> <what> [start step] : what = turn | run | frames:<action>:<f>,<f>:<angle>"""
import bpy,sys,os,math,numpy as np
from mathutils import Vector as V
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from girl_sim import simulate,play
a=sys.argv[sys.argv.index('--')+1:]; out,sp,what=a[0],int(a[1]),a[2]; st,step=(int(a[3]),int(a[4])) if len(a)>4 else (0,1); sc=bpy.context.scene; arm=bpy.data.objects['Girl_Rig']; os.makedirs(out,exist_ok=True)
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; bg=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND'); bg.inputs[0].default_value=(.50,.62,.58,1); bg.inputs[1].default_value=.85
for e,r,c in ((4.2,(.85,-.1,-.7),(1,.92,.76)),(2.2,(-1.0,0,2.6),(1,.94,.82))): l=bpy.data.lights.new('s','SUN'); l.energy=e; l.color=c; l.angle=.03; lo=bpy.data.objects.new('s',l); lo.rotation_euler=r; sc.collection.objects.link(lo)
me=bpy.data.meshes.new('fl'); me.from_pydata([(-4000,-4000,0),(4000,-4000,0),(4000,4000,0),(-4000,4000,0)],[],[(0,1,2,3)]); fl=bpy.data.objects.new('fl',me); sc.collection.objects.link(fl); m=bpy.data.materials.new('fl'); m.use_nodes=True; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(.22,.30,.20,1); b.inputs['Roughness'].default_value=1; b.inputs['Specular IOR Level'].default_value=0; me.materials.append(m)
cd=bpy.data.cameras.new('c'); cam=bpy.data.objects.new('c',cd); sc.collection.objects.link(cam); sc.camera=cam; cd.clip_end=9000; sc.render.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'; sc.eevee.taa_render_samples=sp; sc.render.resolution_x,sc.render.resolution_y=1280,720; sc.eevee.shadow_pool_size='512'
def aim(p,t,l): cam.location=p; cam.rotation_euler=(V(t)-V(p)).to_track_quat('-Z','Y').to_euler(); cd.lens=l
act=lambda n,cyc=0:play(arm,n,cyc)
KB=[o.data.shape_keys.key_blocks for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys]
def face(smile,blink):
    for k in KB: k['Smile'].value=smile; k['Blink'].value=blink
def shoot(i): sc.render.filepath=f'{out}/{what.split(":")[0]}_{i:04d}.png'; bpy.ops.render.render(write_still=True)
hip=lambda:arm.matrix_world@arm.pose.bones['mixamorig:Hips'].matrix.translation
if what.startswith('frames'):
    _,n,fs,ang=what.split(':'); fs=[int(x) for x in fs.split(',')]; act(n,1 if n=='FastRun' else 0); simulate(1,max(fs)); an=math.radians(float(ang))
    for f in fs: sc.frame_set(f); h=hip(); t=V((h.x,h.y,84)); aim(t+V((math.sin(an)*430,-math.cos(an)*430,25)),t,46); shoot(f)
elif what=='turn':
    act('Idle'); N=120; simulate(1,N)
    for i in range(st,N,step): sc.frame_set(i+1); an=math.radians(-30+360*i/N); aim((math.sin(an)*400,-math.cos(an)*430,108),(0,0,80),47); shoot(i)
elif what=='run':
    act('FastRun',1); N=72; simulate(1,N)
    for i in range(st,N,step): sc.frame_set(i+1); h=hip(); an=math.radians(-62+95*i/N); t=V((h.x,h.y-10,82)); aim(t+V((math.sin(an)*430,-math.cos(an)*430,18)),t,46); shoot(i)
elif what=='face':                                          # close-up: looks, blinks, smiles
    n_=int(act('Idle')); N=72; hd=arm.pose.bones['mixamorig:Head']; q0=arm.data.bones['mixamorig:Head'].matrix_local.inverted(); T=[]
    for i in range(n_): sc.frame_set(i+1); m=arm.matrix_world@hd.matrix@q0; T.append([*(m@V((0,185,3))),*(m.to_3x3()@V((0,0,1))).normalized()])
    T=np.array(T); T=np.stack([np.convolve(np.pad(c,10,'edge'),np.ones(21)/21,'valid') for c in T.T],1); k0=max(range(4,n_-N),key=lambda k:T[k:k+N,5].min()); print('calm part of Idle from',k0); T=T[k0:]; simulate(k0+1,k0+N)
    for i in range(st,N,step):
        sc.frame_set(k0+i+1); s_=float(np.interp(i,[30,42,72],[0,1,1])); s_=s_*s_*(3-2*s_); b_=max(float(np.interp(i,[p,p+2,p+3,p+6],[0,1,1,0])) for p in (14,50)); face(s_,b_); c0,fd=V(T[i,:3]),V(T[i,3:]); fd=(fd+V((0,0,-.35*fd.z))).normalized(); aim(c0+fd*112+V((0,0,1)).cross(fd)*-34,c0,92); shoot(i)
