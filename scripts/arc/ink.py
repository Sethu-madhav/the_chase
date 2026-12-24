"""Draws the line work with Blender's Grease Pencil: the planned strokes, plus outlines found by the Line Art modifier on the cut models.
blender -b <cut.blend> --python scripts/arc/ink.py -- <strokes.npz> <girl x y z yaw in the set> <out folder> <width> [drawn|lines]   -> ink_back.png (swamp, tiger), ink_front.png (girl)"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Matrix
a_=sys.argv[sys.argv.index('--')+1:]; S=np.load(a_[0]); gx,gy,gz,gyaw=map(float,a_[1:5]); out=a_[5]; W=int(a_[6]); part=a_[7] if len(a_)>7 else 'drawnlines'; D=bpy.data; sc=bpy.context.scene; r=sc.render; t0=time.time(); cam=next(o for o in D.objects if o.type=='CAMERA'); sc.camera=cam; vl=bpy.context.view_layer
def mat(n): m=D.materials.new(n); D.materials.create_gpencil_data(m); m.grease_pencil.color=(0,0,0,1); m.grease_pencil.use_overlap_strokes=True; return m
ink=mat('Pencil')
def pencil(name,k0,k1,M=None):
    gp=D.grease_pencils.new(name); gp.materials.append(ink); o=D.objects.new(name,gp); sc.collection.objects.link(o); l=gp.layers.new('lines'); l.use_lights=False; dr=l.frames.new(sc.frame_current).drawing; n=S['n']; st=np.concatenate([[0],np.cumsum(n)]); a,b=st[k0],st[k1]; dr.add_strokes([int(x) for x in n[k0:k1]]); p=S['p'][a:b]
    if M is not None: p=np.c_[p,np.ones(len(p))]@np.array(M).T; p=p[:,:3]
    A=dr.attributes; g=lambda k,t:A.get(k) or A.new(k,t,'POINT'); g('position','FLOAT_VECTOR').data.foreach_set('vector',p.astype(np.float32).ravel()); g('radius','FLOAT').data.foreach_set('value',S['r'][a:b]); g('opacity','FLOAT').data.foreach_set('value',S['o'][a:b]); c=np.repeat(np.c_[S['c'][k0:k1]**2.2,np.ones(k1-k0)],n[k0:k1],0).astype(np.float32); g('vertex_color','FLOAT_COLOR').data.foreach_set('color',c.ravel()); return o
m=int(S['back']); K=len(S['n']); inv=(Matrix.Translation((gx,gy,gz))@Matrix.Rotation(math.radians(gyaw),4,'Z')).inverted()
back=pencil('Pencil_Swamp',0,m,inv); front=pencil('Pencil_Girl',m,K)
# outlines: Line Art looks at the cut models; hair only hides what is behind it
def outline(name,objs,rad,col,alpha,crease=None):
    gp=D.grease_pencils.new(name); q=mat(name); q.grease_pencil.color=(*[x**2.2 for x in col],1); gp.materials.append(q); o=D.objects.new(name,gp); sc.collection.objects.link(o); l=gp.layers.new('lines'); l.use_lights=False; l.frames.new(sc.frame_current); co=D.collections.new(name); sc.collection.children.link(co); [co.objects.link(x) for x in objs]
    la=o.modifiers.new('LineArt','LINEART'); la.source_type='COLLECTION'; la.source_collection=co; la.target_layer='lines'; la.target_material=q; la.use_contour=True; la.use_crease=crease is not None; la.use_intersection=False; la.use_material=False; la.use_loose=False; la.use_edge_mark=False; la.radius=rad; la.opacity=alpha; la.smooth_tolerance=.0; la.chaining_image_threshold=.004; la.silhouette_filtering='NONE'
    if crease is not None: la.crease_threshold=math.radians(crease)
    z=o.modifiers.new('len','GREASE_PENCIL_SIMPLIFY'); z.mode='SAMPLE'; z.length=.30
    s=o.modifiers.new('soft','GREASE_PENCIL_SMOOTH'); s.factor=.6; s.step=4; s.use_edit_position=True
    n=o.modifiers.new('hand','GREASE_PENCIL_NOISE'); n.factor=.10; n.factor_thickness=.75; n.factor_strength=.25; n.noise_scale=.10; n.use_random=False; n.seed=4; return o
P_={o.name[2:]:o for o in D.objects if o.name.startswith('P_')}; skip=('Eye','Lash','Brows','Lily','Shorts','Ankle','Sandals','Skirt','Hair')
body=[o for n,o in P_.items() if not any(s in n for s in skip)]; la=outline('Outline_Girl',body,.042,(.07,.045,.085),.84); lily=outline('Outline_Lily',[P_['Girl_Lily']],.030,(.45,.03,.24),.75)
r.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=8; r.film_transparent=True; sc.view_settings.view_transform='Standard'; sc.view_settings.look='None'; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=round(W/19.2); r.image_settings.media_type='IMAGE'; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGBA'; r.image_settings.color_depth='8'; r.use_compositing=False; r.use_border=False
def shoot(show,f):
    for o in D.objects:
        if o.type!='CAMERA': o.hide_render=o not in show
    r.filepath=os.path.join(out,f); bpy.ops.render.render(write_still=True); print('ink',f,round(time.time()-t0,1),flush=True)
if 'drawn' in part: shoot([back],'ink_back.png'); shoot([front],'ink_front.png')
if 'lines' not in part: sys.exit()
# Line Art needs the models in the scene to be visible for it, but they are not drawn: they are cut out of the picture
hold=D.materials.new('Hold'); hold.use_nodes=True; nt=hold.node_tree; nt.nodes.clear(); h_,o_=nt.nodes.new('ShaderNodeHoldout'),nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(h_.outputs[0],o_.inputs[0])
for o in P_.values(): o.data.materials.clear(); o.data.materials.append(hold); o.hide_render=o.hide_viewport=False
vl.update(); shoot([la,lily]+list(P_.values()),'ink_line.png')
dg=bpy.context.evaluated_depsgraph_get()
for o in(la,lily): d=o.evaluated_get(dg).data.layers[0].frames[0].drawing; print('ink strokes',o.name,len(d.strokes))
