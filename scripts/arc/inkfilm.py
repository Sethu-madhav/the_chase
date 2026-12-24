"""Draws the planned pencil strokes of film frames with Blender's Grease Pencil.
blender -b --factory-startup --python scripts/arc/inkfilm.py -- <folder> <width> <frame names>    -> NAME_ib.png (swamp), NAME_if.png (girl)"""
import bpy,sys,os,time,numpy as np
from mathutils import Matrix
a_=sys.argv[sys.argv.index('--')+1:]; DIR,W=a_[0],int(a_[1]); D=bpy.data; sc=bpy.context.scene; r=sc.render; [D.objects.remove(o) for o in list(D.objects)]; cam=D.objects.new('Cam',D.cameras.new('Cam')); cam.data.clip_start=1; cam.data.clip_end=1e5; sc.collection.objects.link(cam); sc.camera=cam
ink=D.materials.new('Pencil'); D.materials.create_gpencil_data(ink); ink.grease_pencil.color=(0,0,0,1); ink.grease_pencil.use_overlap_strokes=True
r.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=8; r.film_transparent=True; sc.view_settings.view_transform='Standard'; sc.view_settings.look='None'; r.resolution_x,r.resolution_y=1920,1080; r.resolution_percentage=round(W/19.2); r.image_settings.media_type='IMAGE'; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGBA'; r.image_settings.color_depth='8'; r.image_settings.compression=15; r.use_compositing=False
def pencil(S,k0,k1):
    gp=D.grease_pencils.new('Pencil'); gp.materials.append(ink); o=D.objects.new('Pencil',gp); sc.collection.objects.link(o); l=gp.layers.new('lines'); l.use_lights=False; dr=l.frames.new(sc.frame_current).drawing; n=S['n']; st=np.r_[0,np.cumsum(n)]; a,b=st[k0],st[k1]
    if k1>k0: dr.add_strokes([int(x) for x in n[k0:k1]]); A=dr.attributes; g=lambda k,t:A.get(k) or A.new(k,t,'POINT'); g('position','FLOAT_VECTOR').data.foreach_set('vector',S['p'][a:b].ravel()); g('radius','FLOAT').data.foreach_set('value',S['r'][a:b]); g('opacity','FLOAT').data.foreach_set('value',S['o'][a:b]); c=np.repeat(np.c_[S['c'][k0:k1]**2.2,np.ones(k1-k0)],n[k0:k1],0).astype(np.float32); g('vertex_color','FLOAT_COLOR').data.foreach_set('color',c.ravel())
    return o
for nm in a_[2:]:
    t=time.time(); Z=np.load(f'{DIR}/{nm}_s.npz'); S={k:Z[k] for k in Z.files}; cam.matrix_world=Matrix(S['cam'].tolist()); cam.data.lens=float(S['lens']); m,K=int(S['back']),len(S['n']); O=[pencil(S,0,m),pencil(S,m,K)]
    for i,e in enumerate(('ib','if')): O[i].hide_render=False; O[1-i].hide_render=True; r.filepath=f'{DIR}/{nm}_{e}.png'; bpy.ops.render.render(write_still=True)
    for o in O: g=o.data; D.objects.remove(o); D.grease_pencils.remove(g)
    print('INK',nm,K,round(time.time()-t,1),flush=True)
