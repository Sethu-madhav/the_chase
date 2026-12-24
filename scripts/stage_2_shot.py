"""stage_2_shot.py -- <stage.blend> <tiger blend with 'Stalk'> <girl.blend> <out prefix> <samples> <zoom> <x0,y0,x1,y1 | -> <first> <last> [step]
Puts tiger and girl on the stage and renders frames (Cycles, GPU). Wind, water and ripples follow the frame number, so any frame can be rendered on its own. zoom 1 = 858 x 1184. Env: GIRL=0 leaves her out, WIND=0 still air (faster), HIDE=name,name hides objects."""
import bpy,sys,math,os,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import shot_cam as C; from mathutils import Matrix
a=sys.argv[sys.argv.index('--')+1:]; ST,TG,GB,OUT,SP,ZOOM,BOX=a[:7]; F0,F1=int(a[7]),int(a[8]); STEP=int(a[9]) if len(a)>9 else 1; FPS=24.
bpy.ops.wm.open_mainfile(filepath=ST); sc=bpy.context.scene; D=bpy.data; sc.render.fps=24
def bring(fn,pre):
    with D.libraries.load(fn) as (f,t): t.objects=[o for o in f.objects if o.startswith(pre)]
    for o in t.objects: sc.collection.objects.link(o)
bring(TG,'Tiger'); arm=D.objects['Tiger_Rig']; arm.rotation_mode='QUATERNION'; arm.matrix_world=Matrix(C.tiger_matrix().tolist())
if os.environ.get('GIRL','1')=='1':
    from girl_ready import ready,dress; bring(GB,'Girl'); dress(D.objects); g=D.objects['Girl_Rig']; g.rotation_mode='XYZ'; g.rotation_euler=(math.pi/2,0,math.pi); p=C.on_plane(441,882,0); g.scale=(.76,)*3; g.location=(p[0],p[1],-1.5); bpy.context.view_layer.update(); f0=F0 if F0==F1 else 0; ready(g,D.objects['Girl_Spear'],f0,F1)
tc=D.collections.new('TigerOnly'); [tc.objects.link(o) for o in D.objects if o.name.startswith('Tiger')]
bl=D.collections.new('TigerBlocks'); [bl.objects.link(o) for o in tc.objects]      # the fill comes from below the horizon: only the tiger itself may shade it, not the ground and the grass
l=D.lights.new('TigerFill','SUN'); l.energy=1.35; l.angle=math.radians(50); l.color=(1,.96,.89); o=D.objects.new('TigerFill',l); o.rotation_euler=(math.radians(110),0,math.radians(-46)); sc.collection.objects.link(o); o.light_linking.receiver_collection=tc; o.light_linking.blocker_collection=bl
# the ground under its chest: a card that only casts shadow
me=D.meshes.new('ChestShade'); a_=np.linspace(0,2*math.pi,24,endpoint=False); me.from_pydata([(118+88*math.cos(x),118+62*math.sin(x),58) for x in a_],[],[list(range(24))]); o=D.objects.new('ChestShade',me); sc.collection.objects.link(o); o.visible_camera=o.visible_glossy=o.visible_diffuse=o.visible_transmission=False; q_=D.collections.new('Ground only'); [q_.objects.link(x) for x in D.objects if x.name=='Ground' or any(c.name=='Grass' for c in x.users_collection)]
# ---- wind: every blade and leaf leans by its own 'sway'
def wind(name,amp,flutter):
    t=D.node_groups.new(name,'GeometryNodeTree'); t.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); t.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); N=t.nodes.new; L=t.links.new; i,o=N('NodeGroupInput'),N('NodeGroupOutput'); sp=N('GeometryNodeSetPosition'); L(i.outputs[0],sp.inputs['Geometry']); L(sp.outputs[0],o.inputs[0]); T=N('ShaderNodeValue'); T.name='T'; po=N('GeometryNodeInputPosition')
    def noise(sx,wmul,k):
        mp=N('ShaderNodeVectorMath'); mp.operation='MULTIPLY_ADD'; L(po.outputs[0],mp.inputs[0]); mp.inputs[1].default_value=sx; cx=N('ShaderNodeCombineXYZ'); m=N('ShaderNodeMath'); m.operation='MULTIPLY'; L(T.outputs[0],m.inputs[0]); m.inputs[1].default_value=k; L(m.outputs[0],cx.inputs[0]); L(cx.outputs[0],mp.inputs[2]); n=N('ShaderNodeTexNoise'); n.noise_dimensions='4D'; n.inputs['Scale'].default_value=1; n.inputs['Detail'].default_value=1; w=N('ShaderNodeMath'); w.operation='MULTIPLY'; L(T.outputs[0],w.inputs[0]); w.inputs[1].default_value=wmul; L(w.outputs[0],n.inputs['W']); L(mp.outputs[0],n.inputs['Vector']); s=N('ShaderNodeVectorMath'); s.operation='SUBTRACT'; L(n.outputs['Color'],s.inputs[0]); s.inputs[1].default_value=(.42,.5,.5); return s.outputs[0]
    big=noise((.0045,.0045,.002),.10,-.55); sm=noise(flutter[0],flutter[1],-.2); s1=N('ShaderNodeVectorMath'); s1.operation='MULTIPLY'; L(big,s1.inputs[0]); s1.inputs[1].default_value=(amp,amp*.55,amp*.10); s2=N('ShaderNodeVectorMath'); s2.operation='MULTIPLY'; L(sm,s2.inputs[0]); s2.inputs[1].default_value=flutter[2]; ad=N('ShaderNodeVectorMath'); ad.operation='ADD'; L(s1.outputs[0],ad.inputs[0]); L(s2.outputs[0],ad.inputs[1])
    if name=='WindGrass': at=N('GeometryNodeInputNamedAttribute'); at.data_type='FLOAT'; at.inputs['Name'].default_value='sway'; sc_=N('ShaderNodeVectorMath'); sc_.operation='SCALE'; L(ad.outputs[0],sc_.inputs[0]); L(at.outputs[0],sc_.inputs['Scale']); L(sc_.outputs[0],sp.inputs['Offset'])
    else: L(ad.outputs[0],sp.inputs['Offset'])
    return t
WG,WL=wind('WindGrass',26.,((.03,.03,.01),.9,(5.,4.,1.))),wind('WindLeaf',7.,((.05,.05,.05),.7,(3.2,3.2,2.4)))
for o in sc.objects:
    if o.type!='MESH': continue
    if o.data.name in D.collections.get('Grass').objects or any(c.name=='Grass' for c in o.users_collection): g_=WG if o.name.split('_')[0] in ('Bank','Edge','Reeds','LeftReeds','Sunny','Emergent','Islet','IsletLow') else None
    elif o.name in ('SunBush','RightScrub','MidBush'): g_=WL
    else: g_=None
    if g_ and os.environ.get('WIND','1')=='1': m=o.modifiers.new('Wind','NODES'); m.node_group=g_
W=D.materials['Water'].node_tree.nodes; waves=[n for n in W if n.name.startswith('Wave')]; flows=[n for n in W if n.name.startswith('Flow')]
def at_nodes(f):
    t=f/FPS; WG.nodes['T'].outputs[0].default_value=t; WL.nodes['T'].outputs[0].default_value=t; W['RippleT'].outputs[0].default_value=t
    for k,n in enumerate(waves): n.inputs['W'].default_value=t*(.10,.26,.55,.12)[min(k,3)]
    for k,n in enumerate(flows): n.inputs['Location'].default_value=(t*(.020,.05,.09,.02)[min(k,3)],-t*(.012,.03,.05,.02)[min(k,3)],0)
def at_frame(f): at_nodes(f); sc.frame_set(f)
for n in filter(None,os.environ.get('HIDE','').split(',')): D.objects[n].hide_render=True
r=sc.render; r.engine='CYCLES'; P=bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type='OPTIX'; P.get_devices(); [setattr(d,'use',d.type=='OPTIX') for d in P.devices]; c=sc.cycles; c.device='GPU'; c.samples=int(SP); c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_use_gpu=True; c.max_bounces=5; c.use_adaptive_sampling=True; c.adaptive_threshold=float(os.environ.get('NOISE','.02' if int(SP)<100 else '.01')); c.use_denoising=os.environ.get('DENOISE','1')=='1'; c.denoising_prefilter='ACCURATE'; c.pixel_filter_type='BLACKMAN_HARRIS'; c.filter_width=float(os.environ.get('FILTER','1.5')); r.use_persistent_data=F1>F0
r.resolution_percentage=int(float(ZOOM)*100)
if BOX!='-': x0,y0,x1,y1=map(float,BOX.split(',')); r.use_border=True; r.use_crop_to_border=True; r.border_min_x=x0/C.W; r.border_max_x=x1/C.W; r.border_min_y=1-y1/C.H; r.border_max_y=1-y0/C.H
if F0==F1: t=time.time(); at_frame(F0); r.filepath=OUT if OUT.endswith('.png') else f'{OUT}{F0:04d}.png'; bpy.ops.render.render(write_still=True); print('frame',F0,'%.1fs'%(time.time()-t),flush=True)
else:                                                             # one continuous animation: what stands still can stay on the GPU
    T0=[time.time()]
    def pre(sc_,*_): at_nodes(sc_.frame_current)
    def done(sc_,*_): print('frame',sc_.frame_current,'%.1fs'%(time.time()-T0[0]),flush=True); T0[0]=time.time()
    bpy.app.handlers.frame_change_pre.append(pre); bpy.app.handlers.render_write.append(done); sc.frame_start,sc.frame_end,sc.frame_step=F0,F1,STEP; r.use_persistent_data=True; r.filepath=OUT+'####'; r.image_settings.file_format='PNG'; bpy.ops.render.render(animation=True)
