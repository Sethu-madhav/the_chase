"""Clip 1 on the real set, rendered with Cycles (OptiX on a rented NVIDIA card).
blender -b assets/environment/environment.blend --python scripts/clip1_set.py -- <moves.blend> <outdir> <samples> <size %> <shot>:<frames> ...     frames: 5 | 1-20 | 1-72/3
Writes per frame: NAME.png (the picture) and NAME.npz (motion, distance and what is what, at half size) for the painter."""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector as V,Matrix
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); a=sys.argv[sys.argv.index('--')+1:]; MOVES,OUT,SPP,PC=a[0],a[1],int(a[2]),int(a[3]); os.makedirs(OUT,exist_ok=True)
from env_lib import *; import clip1_moves as M; from clip1_moves import STEP,HL,HP,RK,RP,TC,CT,FPS,K,pad12,pad_dip,A
from tree_lib import noise3
D=bpy.data; sc=bpy.context.scene; cam=D.objects['Cam']; sc.camera=cam; LOOK=os.environ.get('LOOK','1')=='1'
# ---------------------------------------------------------------- the card
def card():
    p=bpy.context.preferences.addons['cycles'].preferences
    for k in ('OPTIX','CUDA','METAL'):
        try: p.compute_device_type=k
        except TypeError: continue
        p.get_devices(); d=[x for x in p.devices if x.type==k]
        if d:
            for x in p.devices: x.use=x.type==k
            print('CARD',k,[x.name for x in d],flush=True); return k
    print('CARD none',flush=True)
KIND=card()
if os.environ.get('NEED') and KIND!=os.environ['NEED']: sys.exit('this card cannot do '+os.environ['NEED'])
# ---------------------------------------------------------------- the girl with her moves
def girl():
    with D.libraries.load(os.path.abspath(MOVES)) as (f,t): t.objects=list(f.objects); t.actions=list(f.actions)
    for o in t.objects:
        if o and o.name not in sc.collection.objects: sc.collection.objects.link(o)
    return [o for o in t.objects if o and o.type=='MESH']
HERS=girl()
# ---------------------------------------------------------------- set dressing for this clip
def rock(name,at,R,top,seed,z0=-34.):
    """a flat wet boulder; moss where water does not reach it"""
    n,k=150,90; u=np.linspace(0,1,k)[:,None]; th=np.arange(n)/n*2*math.pi; c=np.stack([np.cos(th),np.sin(th)],1); prof_r=np.interp(u[:,0],[0,.52,.62,.74,.86,1],[0,.80,.92,1.,1.03,1.02]); prof_z=np.interp(u[:,0],[0,.45,.55,.66,.80,1],[1,.985,.93,.70,.36,0]); out=1+.13*np.sin(th*2+seed)+.08*np.sin(th*3+seed*2)+.04*np.sin(th*7+seed)
    for _ in range(6): prof_r[1:-1]=(prof_r[2:]+2*prof_r[1:-1]+prof_r[:-2])/4; prof_z[1:-1]=(prof_z[2:]+2*prof_z[1:-1]+prof_z[:-2])/4
    P=np.stack([R[0]*prof_r[:,None]*out*c[:,0],R[1]*prof_r[:,None]*out*c[:,1],z0+(top-z0)*np.repeat(prof_z[:,None],n,1)],-1); q=P.reshape(-1,3); side=np.repeat(ss(.50,.66,u[:,0]),n); nn=noise3(q,.035,seed); n2=noise3(q,.12,seed+1); n3=noise3(q,.42,seed+2); r_=nrm(q*[1,1,0]+[0,0,1e-6]); q=q+r_*(side*(7*nn+3*n2+.8*n3))[:,None]; q[:,2]+=(1-side)*(.55*nn+.35*n2+.12*n3)-side*2.2*np.abs(n2)
    col=rgb(118,116,104)*(.78+.20*n2+.16*n3)[:,None]; warm=np.clip(.5+.8*nn,0,1)[:,None]; col=col*(1-.35*warm)+rgb(138,124,98)*.35*warm; wet=ss(6,-1,q[:,2]+2*n2)[:,None]; col=col*(1-.62*wet)+rgb(52,52,40)*.10*wet; mo=(np.clip(1.6*noise3(q,.05,seed+5)+.25+.6*side,0,1)*ss(1.5,5,q[:,2]))[:,None]; mo=mo*(np.clip(.55+n3,0,1)[:,None]); col=col*(1-.85*mo)+(rgb(86,112,46)*(.8+.5*np.clip(n3,-1,1))[:,None])*.85*mo; col=np.clip(col,.004,1)
    m=D.materials.get('ClipRock') or D.materials.new('ClipRock'); m.use_nodes=True; t=m.node_tree
    if 'done' not in m:
        m['done']=1; b=next(x for x in t.nodes if x.type=='BSDF_PRINCIPLED'); at_=t.nodes.new('ShaderNodeAttribute'); at_.attribute_name='col'; t.links.new(at_.outputs['Color'],b.inputs['Base Color']); b.inputs['Roughness'].default_value=.55; b.inputs['Specular IOR Level'].default_value=.45; ge=t.nodes.new('ShaderNodeNewGeometry'); no=t.nodes.new('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.35; no.inputs['Detail'].default_value=7; bu=t.nodes.new('ShaderNodeBump'); bu.inputs['Strength'].default_value=.55; bu.inputs['Distance'].default_value=1.1; t.links.new(ge.outputs['Position'],no.inputs['Vector']); t.links.new(no.outputs[0],bu.inputs['Height']); t.links.new(bu.outputs[0],b.inputs['Normal'])
    o=put(mesh(name,q,grid(k,n,0,True),col,m),'Clip1',(at[0],at[1],0),name=name); return o
def surface(s): return -9.4*min(1,s*1.8)*(1-.45*max(0,s-.6)/.4)-15*max(0,s-.22)**1.35    # how deep the middle of a step pad goes for 'sink' = s
_S=np.linspace(0,.75,200); _Z=np.array([surface(s) for s in _S])
def sink(dz): return float(np.interp(-dz,-_Z,_S))
def dress():
    for o in list(D.objects):
        n=o.name; p=o.matrix_world.translation
        if n.startswith('SmallLily') or n in('HeroLily','HeroGlow') or n.startswith(('Sunbeams',)): o.hide_render=True
        if n.startswith(('Pad_','LilyBud','Cattail')) and ((p.x-RK[0])**2+(p.y-RK[1])**2)**.5<78: o.hide_render=True
        if n.startswith(('Pad_','LilyBud')) and (((p.x-RK[0]+74)**2+(p.y-RK[1]+34)**2)**.5<66 or ((p.x-RK[0]+40)**2+(p.y-RK[1]-62)**2)**.5<48): o.hide_render=True
        if n.startswith('Cattail') and p.y<-400: o.hide_render=True
        if n.startswith('Pad_') and min(((p.x-s[0])**2+(p.y-s[1])**2)**.5-o.dimensions.x/2 for s in STEP)<24: o.hide_render=True
    rock('StartRock',RK,(66,54),RK[2]-.4,3); rock('StartRock2',RK+A(-74,-34,0),(38,30),4.,8); rock('StartRock3',RK+A(-40,62,0),(24,20),2.5,12)
    r=np.random.default_rng(12); P=[o for o in D.objects if o.name.startswith('Pad_')][:8]; used=[(o.location.x,o.location.y,o.dimensions.x/2) for o in D.objects if o.name.startswith(('Pad_','StepPad','HeroPad')) and not o.hide_render]+[(RK[0],RK[1],74),(RK[0]-74,RK[1]-34,44)]; k=0          # more pads on the open side of the pond, in loose groups
    for _ in range(700):
        g=((-520,-640),(-330,-760),(-80,-720),(190,-680),(420,-700),(-700,-900),(-420,-1000),(60,-980),(560,-960),(-160,-1150),(-820,-560),(700,-560),(-1100,-800),(1000,-820))[r.integers(14)]; x,y=g[0]+r.normal(0,105),g[1]+r.normal(0,62); s=r.uniform(.8,1.2); o=P[r.integers(len(P))]; R=o.dimensions.x/2/o.scale.x*s
        if any((x-u)**2+(y-w)**2<(.92*(R+q))**2 for u,w,q in used): continue
        used.append((x,y,R)); q=put(o.data,'Clip1',(x,y,r.uniform(0,.6)),r.random()*6.28,s,(r.normal(0,.03),r.normal(0,.03)),name='PadC'); k+=1
    T=[o for o in D.objects if o.name.startswith(('Tree','Bush_Back')) and o.type=='MESH' and '.' not in o.name[-4:]]; W_=[o for o in D.objects if o.name.startswith('Tree') and '_wood.' in o.name]   # misty trees on the side we look at from behind her face
    pr={}
    for o in D.objects:
        if o.name.startswith('Tree') and o.type=='MESH' and o.location.length>1 and not o.hide_render: pr.setdefault((round(o.location.x),round(o.location.y)),[]).append(o)
    G=[g for g in pr.values() if len(g)>=2]; r=np.random.default_rng(5)
    for i in range(26 if G else 0):
        g=G[r.integers(len(G))]; x=-2300+i*190+r.normal(0,60); y=r.uniform(-1900,-1420)-.12*abs(x); s=r.uniform(.85,1.35)
        for o in g: q=o.copy(); D.collections['Clip1'].objects.link(q); q.location=(x,y,-20); q.scale=o.scale*s; q.visible_shadow=False
    for i,(u,v) in enumerate(((-620,900),(-470,640),(-330,1000),(-150,760),(-10,1150),(150,820),(300,620),(430,960),(600,760))):       # and close ones behind her face in 1.3
        if not G: break
        g=G[(i*7+3)%len(G)]; q_=RK-M._d1*v+M._s1*u
        for o in g: q=o.copy(); D.collections['Clip1'].objects.link(q); q.location=(q_[0],q_[1],-20); q.scale=o.scale*(.8+.07*(i%5)); q.rotation_euler[2]=i*1.3; q.visible_shadow=False; q.name='FaceTree'
    print('set: more pads',k,'tree groups',len(G),flush=True)
def glow():
    """the lily shines: light in its heart, petals that let it through"""
    m=D.materials[next(o for o in HERS if o.name=='Girl_Lily').data.materials[0].name]; print('LILY',m.name,[(n.type,n.name) for n in m.node_tree.nodes]); t=m.node_tree; out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'); s=out.inputs[0].links[0].from_socket; at=t.nodes.new('ShaderNodeAttribute'); at.attribute_name='col'; e=t.nodes.new('ShaderNodeEmission'); hs=t.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value=1.32; hs.inputs['Value'].default_value=.93; t.links.new(at.outputs['Color'],hs.inputs['Color']); t.links.new(hs.outputs[0],e.inputs[0])
    for l_ in [l_ for n_ in t.nodes if n_.type=='ATTRIBUTE' and n_.attribute_name=='col' and n_!=at for l_ in n_.outputs['Color'].links]: t.links.new(hs.outputs[0],l_.to_socket)
    e.inputs[1].default_value=.25; e.name='LilyGlow'; ad=t.nodes.new('ShaderNodeAddShader'); t.links.new(s,ad.inputs[0]); t.links.new(e.outputs[0],ad.inputs[1]); t.links.new(ad.outputs[0],out.inputs[0])
    l=D.lights.new('LilyLight','POINT'); l.energy=2.2e4; l.color=(1,.74,.55); l.shadow_soft_size=6; o=D.objects.new('LilyLight',l); sc.collection.objects.link(o); return o,e
def wind_on():
    """only grass and reeds bend: re-bending every leaf costs ten seconds a picture"""
    for m in D.materials:
        if not m.node_tree or m.name.startswith('Grass') and WIND: continue
        o=next((n for n in m.node_tree.nodes if n.type=='OUTPUT_MATERIAL'),None)
        if o and o.inputs['Displacement'].is_linked: m.node_tree.links.remove(o.inputs['Displacement'].links[0])
def tone():
    """towards the painting: cool green mist behind, clear bright foreground, silver water"""
    c=lambda *q:(*rgb(*q),1); t=D.node_groups['Mist']
    for n in t.nodes:
        if n.type=='MATH' and n.operation=='SUBTRACT' and abs(n.inputs[1].default_value-900)<1: n.inputs[1].default_value=620
        if n.type=='MATH' and n.operation=='DIVIDE' and abs(n.inputs[1].default_value+5200)<1: n.inputs[1].default_value=-2100
        if n.type=='MIX' and n.data_type=='RGBA': n.inputs['A'].default_value=c(196,214,208); n.inputs['B'].default_value=c(238,241,226)
        if n.type=='EMISSION' and not n.inputs[0].is_linked: n.inputs[0].default_value=c(58,78,72)
    w=sc.world.node_tree; bg=next(n for n in w.nodes if n.type=='BACKGROUND'); l=bg.inputs[0].links[0].from_socket; m=w.nodes.new('ShaderNodeMix'); m.data_type='RGBA'; m.inputs['Factor'].default_value=.72; w.links.new(l,m.inputs['A']); m.inputs['B'].default_value=c(214,226,221); w.links.new(m.outputs['Result'],bg.inputs[0]); bg.inputs[1].default_value=1.12
    for n,e,q in (('Sun',5.4,(1,.93,.78)),('BackLight',2.4,(.98,.97,.86)),('SkyFill',1.0,(.84,.95,.97))): D.lights[n].energy=e; D.lights[n].color=q
    g=D.materials['Water2'].node_tree
    for n in g.nodes:
        if n.type=='MATH' and n.operation=='SUBTRACT' and abs(n.inputs[1].default_value-.665)<1e-3: n.inputs[1].default_value=.712          # fewer white glints
    o=D.objects.get('RainSparkle'); o and setattr(o,'hide_render',True)
WIND=os.environ.get('WIND','1')=='1'
dress(); LIGHT,EM=glow(); wind_on(); LOOK and tone()
for o in HERS: o.hide_render=o.hide_viewport=False
# ---------------------------------------------------------------- what is what, for the painter
CLS=dict(water=1,pad=2,grass=3,leaf=4,wood=5,rock=6,skin=7,face=8,hair=9,cloth=10,lily=11,splash=12,spear=13)
def classes():
    for o in D.objects:
        if o.type!='MESH': continue
        n=o.name; m=o.data.materials[0].name if o.data.materials and o.data.materials[0] else ''
        c='lily' if n=='Girl_Lily' else 'face' if n.startswith(('Girl_Eye','Girl_Brow','Girl_Lash')) else 'skin' if n=='Girl_Body' else 'hair' if n=='Girl_Hair' else 'spear' if n.startswith('Girl_Spear') else 'cloth' if n.startswith('Girl_') else 'water' if m.startswith('Water2') else 'splash' if 'plash' in m or 'Splash' in m else 'pad' if m=='Pad' or n=='Dew' else 'grass' if m.startswith('Grass') else 'leaf' if m=='Foliage' or 'Moss' in m or 'Petal' in m else 'rock' if 'Rock' in m or n=='Pebbles' else 'wood'
        o.pass_index=CLS[c]
# ---------------------------------------------------------------- shots
def key(o,path,v,f,i=-1): setattr(o,path,v) if i<0 else getattr(o,path).__setitem__(i,v); o.keyframe_insert(path,index=i,frame=f)
def stage(n):
    from splash import splash,ripple,drip
    M.use(n); N=dict(M.SHOTS)[n]; hp=D.objects['HeroPad']; z0=hp.location.z; SP=[D.objects[f'StepPad_{i+1}'] for i in range(4)]; fr=lambda t:1+t*FPS
    for f in range(1,N+1):
        t=(f-1)/FPS
        if n=='s12': SP[0]['sink']=sink(pad12(t)*-4.2); SP[0].keyframe_insert('["sink"]',frame=f)
        if n=='s14':
            for i in range(4): SP[i]['sink']=sink(pad_dip(i,t)[2]*1.15); SP[i].keyframe_insert('["sink"]',frame=f)
            key(hp,'location',z0+pad_dip(4,t)[2]*.6,f,2)
        if n in('s15','s16'): key(hp,'location',z0-1.6+.5*math.sin(t*3.1)*math.exp(-t),f,2)
    if n=='s12':
        p=STEP[0]; ripple(fr(.80),p[0],p[1],16,70,8,1.6,.55); ripple(fr(1.0),p[0],p[1],20,75,9,1.8,.7); ripple(fr(1.42),p[0],p[1],24,85,11,2.,1.2); splash(fr(1.60),(p[0]-8,p[1]-6),'frog',(-.3,-.2),1.1,seed=3); d=M.nrm((STEP[0]-RK)*[1,1,0])
        for i,tt in enumerate((1.74,1.80,1.86,1.95,2.08,2.24)): q=M.lerp(p,RK+d*36,.42+.09*i); drip(fr(tt),(q[0]+2*i%3,q[1]),18-2*i,size=.42)
    if n=='s14':
        for i in range(1,5): p=M.PT[i]; d=M.nrm((M.PT[i+1]-M.PT[i])*[1,1,0]); splash(fr(TC[i]-.05),(p[0]+d[0]*17,p[1]+d[1]*17),'frog',(d[0]*.5,d[1]*.5),1.5,seed=30+i); ripple(fr(TC[i]-.04),p[0],p[1],24,120,12,2.,1.3)
        p=M.PT[5]; splash(fr(TC[5]-.04),(p[0]+26,p[1]+22),'frog',(.6,.5),1.7,seed=40); ripple(fr(TC[5]-.04),p[0],p[1],36,120,13,2.2,1.4); p=RK+A(48,28,0)
    if n=='s15': ripple(fr(.68),HL[0],HL[1],4,48,6,1.8,.7); ripple(fr(.9),HL[0],HL[1],4,52,7,2,.6); [drip(fr(tt),(HL[0]+6*i-4,HL[1]+3*i),14+6*i,size=.36) for i,tt in enumerate((.92,1.06,1.28))]
    if n in('s11','s16','s13'): ripple(-20,HL[0]+(-260 if n=='s13' else 40),HL[1]-120,10,42,10,3.,.35)
    from life import pollen,Dragonfly
    if n in('s11','s14'): pollen((-420,-700 if n=='s11' else -400,6),(420,120,190),900 if n=='s11' else 620,seed=2,size=(.12,.30),fluff=36 if n=='s11' else 22)      # none close to the camera
    if n=='s16': pollen((-60,-330,40),(220,40,190),420,seed=4,size=(.10,.26),fluff=26)
    if n=='s15': pollen((-60,-300,6),(200,-40,120),360,seed=5,size=(.10,.24),fluff=20)
    if n=='s11': d=Dragonfly(1.5,1); d.fly([(1,(-330,-590,96)),(26,(-120,-520,78)),(44,(-70,-500,92)),(72,(150,-380,130))])
    cam.rotation_mode='QUATERNION'; pq=None; cam.data.clip_start=1; cam.data.clip_end=30000
    for f in range(0,N+2):                                       # the camera is keyed, so the motion layer knows about it
        c,g,l=M.CAM[n]((f-1)/FPS); q=V(g-c).to_track_quat('-Z','Y'); pq is not None and pq.dot(q)<0 and q.negate(); pq=q; cam.location=c; cam.rotation_quaternion=q; cam.data.lens=l; cam.keyframe_insert('location',frame=f); cam.keyframe_insert('rotation_quaternion',frame=f); cam.data.keyframe_insert('lens',frame=f)
    if n=='s13': soft('Face',RK+M._d1*215-M._s1*70+A(0,0,205),RK+M._d1*30+A(0,0,122),130,2.6e5,(1,.93,.82)); D.lights['BackLight'].energy=1.6
    if n=='s15': soft('Face',A(-60,-330,70),A(88,-222,60),110,.9e5,(1,.95,.86))
    classes()
def soft(name,at,to,size,e,col):
    l=D.lights.new(name,'AREA'); l.size=size; l.energy=e; l.color=col; o=D.objects.new(name,l); o.location=at; o.rotation_euler=V(np.asarray(to)-np.asarray(at)).to_track_quat('-Z','Y').to_euler(); o.visible_camera=False; sc.collection.objects.link(o)
def frame(n,f):
    t=(f-1)/FPS; sc.frame_set(f); c=M.CAM[n](t)[0]; W=t+{'s11':0,'s12':3,'s13':5.5,'s14':6.7,'s15':10,'s16':11.8}[n]
    for m in ('Grass','Grass_Solid') if WIND else (): D.materials[m].node_tree.nodes['Wind'].inputs['W'].default_value=W*.55
    w=D.materials['Water2'].node_tree.nodes
    for k,v in (('Ripple',.22),('Streak',.035),('Glint',.5)):
        if k in w and 'W' in w[k].inputs: w[k].inputs['W'].default_value=W*v
    bpy.context.view_layer.update(); ly=D.objects['Girl_Lily']; p=(ly.matrix_world@V((0,0,0))); s=ly.matrix_world.to_scale()[0]/.75; LIGHT.location=p+V((0,0,9*s if n not in('s16',) else 6*s))+(V(c)-p).normalized()*(6*s); tk=ly.data.shape_keys.key_blocks['Tucked'].value; LIGHT.data.energy={'s11':1.0e4,'s14':9e3,'s15':2.2e3}.get(n,2.6e3)*(1-.6*tk)*(1+.10*math.sin(W*5)+.05*math.sin(W*11)); EM.inputs[1].default_value=.16-.08*tk
def cycles():
    c=sc.cycles; r=sc.render; r.engine='CYCLES'; c.device='GPU' if KIND else 'CPU'; c.samples=SPP; c.use_adaptive_sampling=True; c.adaptive_threshold=.02; c.use_denoising=True; c.denoiser='OPTIX' if KIND=='OPTIX' else 'OPENIMAGEDENOISE'; c.max_bounces=7; c.diffuse_bounces=2; c.glossy_bounces=3; c.transmission_bounces=4; c.transparent_max_bounces=24; c.sample_clamp_indirect=3.; c.caustics_reflective=c.caustics_refractive=False; r.use_persistent_data=True; r.use_motion_blur=False; c.use_auto_tile=False; c.use_light_tree=False
    for m in D.materials: m.cycles.emission_sampling='NONE'                 # the mist is a glow on every face: never treat them as lamps
    r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=PC; vs=sc.view_settings; vs.view_transform='Standard'; vl=bpy.context.view_layer; vl.use_pass_vector=vl.use_pass_z=vl.use_pass_object_index=True; r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='16'; r.image_settings.exr_codec='ZIP'
def png(p,x):
    import zlib,struct
    h,w=x.shape[:2]; d=np.concatenate([np.full((h,1),2,np.uint8),np.diff(x.reshape(h,-1).astype(np.int16),axis=0,prepend=0).astype(np.uint8)],1).tobytes(); c=lambda t,b:struct.pack('>I',len(b))+t+b+struct.pack('>I',zlib.crc32(t+b)); open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(d,6))+c(b'IEND',b''))
def save(exr,name):
    import OpenImageIO as oi
    i=oi.ImageInput.open(exr); n,X,k=[],[],0
    while i.seek_subimage(k,0): sp=i.spec(); n+=list(sp.channelnames); X.append(i.read_image(k,0,0,sp.nchannels,'float')); k+=1
    i.close(); X=np.concatenate(X,-1)
    pick=lambda *e:X[...,[next(k for k,c in enumerate(n) if c.endswith(q)) for q in e]]
    if os.environ.get('INFO'): print('CH',n)
    c=np.clip(pick('Combined.R','Combined.G','Combined.B'),0,8); hi=np.maximum(c-1,0).max(2); s=np.where(c<=.0031308,c*12.92,1.055*np.maximum(c,1e-6)**(1/2.4)-.055); png(name+'.png',(np.clip(s,0,1)*255+.5).astype(np.uint8))
    vec=pick('Vector.X','Vector.Y','Vector.Z','Vector.W')[::2,::2]; z=pick('Depth.V' if any(k.endswith('Depth.V') for k in n) else 'Depth.Z')[::2,::2,0]; ix=pick('Object Index.X' if any(k.endswith('Object Index.X') for k in n) else 'IndexOB.X')[...,0]; np.savez_compressed(name+'.npz',vec=np.clip(vec*8,-32000,32000).round().astype(np.int16),z=np.clip(np.log2(np.maximum(z,1))*2000,0,65535).astype(np.uint16),ix=np.round(ix).astype(np.uint8),glow=(np.clip(hi[::2,::2],0,2)*127).astype(np.uint8))
cycles(); now=None
for q in a[4:]:
    n,fr=q.split(':'); fr,_,st=fr.partition('/'); x=[int(v) for v in fr.split('-')]; F=list(range(x[0],x[-1]+1,int(st or 1)))
    if now is None: stage(n); now=n
    assert now==n,'one shot per run'
    for f in F:
        t0=time.time(); frame(n,f); t1=time.time(); tmp=f'/tmp/{n}_{f:03d}_{os.getpid()}.exr'; sc.render.filepath=tmp; bpy.ops.render.render(write_still=True); t2=time.time(); save(tmp,f'{OUT}/{n}_{f:03d}'); os.remove(tmp); print(f'FRAME {n} {f} set {t1-t0:.1f} render {t2-t1:.1f} save {time.time()-t2:.1f}',flush=True)
