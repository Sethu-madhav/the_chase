"""Light and materials of the big portrait, rendered with Cycles: soft real light first, the brush comes later (heropaint.py).
blender -b <hero.blend> --python scripts/arc/herolight.py -- <out.npz> <width> <samples>"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H]; from herokit import *
a_=sys.argv[sys.argv.index('--')+1:]; OUT,W,SP=a_[0],int(a_[1]),int(a_[2]); D=bpy.data; sc=bpy.context.scene; r=sc.render; vl=bpy.context.view_layer; t0=time.time(); cam=D.objects['ArcCam']; sc.camera=cam
passes(vl); dg=bpy.context.evaluated_depsgraph_get(); X={}; names=[]; MT={}
src=[o for o in D.objects if o.type=='MESH' and o.name.startswith('Girl_') and 'Spear' not in o.name and 'Shadow' not in o.name and not o.hide_render]
for o in D.objects:
    if o.type in('MESH','LIGHT','CURVES','CURVE'): o.hide_render=True
for i,o in enumerate(src): e=o.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); wear(me,o.name,i,X,names,MT)
for o in D.objects:
    if o.type=='CURVES' and o.name=='Girl_Face_Wisps': o.hide_render=False; o.data.materials.clear(); o.data.materials.append(MT['hairs']); o.pass_index=9005
    if o.type=='CURVES' and o.name=='Girl_Face_Brow': o.hide_render=False; o.data.materials.clear(); o.data.materials.append(mat('brow',2)); o.pass_index=9002
    if o.type=='CURVES' and o.name=='Girl_Face_Lash': o.hide_render=False; o.data.materials.clear(); o.data.materials.append(mat('lash',3)); o.pass_index=9003
M_=cam.matrix_world; rt,up,d=[Vector(M_.col[i][:3]) for i in range(3)]; E_=cam.location-d*150
def sun(v,e,c,an): l=D.lights.new('S','SUN'); l.energy=e; l.color=c; l.angle=math.radians(an); o=D.objects.new('S',l); sc.collection.objects.link(o); o.rotation_euler=v.normalized().to_track_quat('Z','Y').to_euler()
def area(p,e,c,s): l=D.lights.new('A','AREA'); l.energy=e; l.color=c; l.size=s; o=D.objects.new('A',l); sc.collection.objects.link(o); o.location=E_+p; o.rotation_euler=p.normalized().to_track_quat('Z','Y').to_euler()
KEY=[]; sun(-rt*.80-d*.52+up*.60,11.,(1.,.87,.68),2.); KEY+=[q for q in D.lights if q.name.startswith('S')]                                     # low warm sun, just behind the line of her face
sun(-rt*.30+d*.62+up*.72,1.35,(.84,.84,1.),60.)                                    # open sky in front of her
sun(rt*.90-d*.42+up*.35,2.,(1.,.86,.70),10.)                                       # light thrown back by the bright bushes, along hair and neck
area(-rt*70+d*60-up*50,5000.,(1.,.70,.66),90.)                                     # warm glow from below, off the water
w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.55,.55,.78,1); w.node_tree.nodes['Background'].inputs[1].default_value=.50
cycles(sc,SP); c=sc.cycles; r.resolution_percentage=round(W/19.2)
HALF=len(a_)>3                                              # clips: light at half size, outlines at full size
def shoot(OUT,first=True):
    t0=time.time(); r.resolution_percentage=round(W/19.2/(2 if HALF else 1)); f=OUT+'_a.exr'; r.filepath=f; c.samples=SP; c.use_denoising=True; c.use_adaptive_sampling=True; c.pixel_filter_type='BLACKMAN_HARRIS'; c.filter_width=1.5; bpy.ops.render.render(write_still=True); a=load(f); lamps=[o for o in D.objects if o.type=='LIGHT' and o.data in KEY]; [setattr(o,'hide_render',True) for o in lamps]; c.samples=max(16,SP*2//3); bpy.ops.render.render(write_still=True); print('HL key',round(time.time()-t0,1)); a2=load(f); [setattr(o,'hide_render',False) for o in lamps]; print('HL beauty',round(time.time()-t0,1),flush=True); r.resolution_percentage=round(W/19.2); c.samples=1; c.use_denoising=False; c.use_adaptive_sampling=False; c.pixel_filter_type='BOX'; c.filter_width=.01; r.filepath=f; bpy.ops.render.render(write_still=True); b=load(f)
    v3=lambda q,k:np.stack([q[k][j] for j in(('X','Y','Z') if 'X' in q[k] else 'RGB')],-1); np.savez(OUT,sky=v3(a2,'Combined'),rgb=v3(a,'Combined'),A=a['Combined']['A'],O=a['Ao']['R'] if 'R' in a['Ao'] else a['Ao']['X'],R=v3(b,'Rs'),T=v3(b,'Tg').astype(np.float16),C=v3(b,'Co').astype(np.float16),M=v3(b,'Mk').astype(np.float16),I=np.rint(list(b['Id'].values())[0]).astype(np.int16),P=v3(b,'Position'),N=v3(b,'Normal').astype(np.float16),cam=np.array(cam.matrix_world),lens=cam.data.lens,names=np.array(names),full=np.array([804*W//1920,W]),x0=round(r.border_min_x*W) if r.use_border else 0,**(X if first else {})); print('HL done',round(time.time()-t0,1))
if len(a_)>3: import heroclip; heroclip.play(globals(),OUT,a_[4:])
else: shoot(OUT)
