"""blender -b assets/girl/girl.blend(old rig and moves) --python girl_b_build.py -- <body.npz> <out.blend> : the young swamp hunter of the character sheet.
Body from girl_a_body.py; clothes, hair and gear are made here. Needs girl_lib.py."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from girl_lib import *
NPZ,OUT=sys.argv[-2:]; D=np.load(NPZ,allow_pickle=True); V0,F0,G0,W0=D['V'],D['F'],D['G'],D['W'].astype(float); BN=[str(x) for x in D['names']]; H=dict(zip(BN,D['H'])); P=Rig.P; h=lambda n:H[P+n]; rng=np.random.default_rng(5); HEIGHT=150.; STOP=os.environ.get('STOP','')
arm=bpy.data.objects['Girl_Rig']; Rig.arm=arm
for o in list(bpy.data.objects):
    if o is not arm: bpy.data.objects.remove(o,do_unlink=True)
for m in list(bpy.data.materials): bpy.data.materials.remove(m)
arm.animation_data.action=None
for b in arm.pose.bones: b.matrix_basis.identity()
# ---------- skeleton: same directions as before, new lengths; moves are scaled to her legs ----------
old_hip=arm.data.bones[P+'Hips'].head_local[1]; KL=(h('LeftUpLeg')[1]-h('LeftFoot')[1])/(arm.data.bones[P+'LeftUpLeg'].head_local[1]-arm.data.bones[P+'LeftFoot'].head_local[1]); print('leg ratio',round(KL,3))
HEAD=h('Head'); EL,ER=h('Leye'),h('Reye'); TOPY=V0[np.unique(F0[G0=='body'])][:,1].max(); EYEY=EL[1]
SK_A=np.arange(12)/12*2*math.pi; SK_Y=[105.,89.,72.,54.]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'girl_b_shapes.py')).read())
bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT'); eb=arm.data.edit_bones
for b in [b for b in eb if b.name.startswith(('Skirt','Hair'))]: eb.remove(b)
dirs={b.name:(b.tail-b.head).normalized() for b in eb}; lens={b.name:b.length for b in eb}
for b in eb: b.use_connect=False
for b in eb:
    q=Vector(H[b.name]); kids=[H[c.name] for c in b.children if c.name in H]; L=max(1.2,min([np.linalg.norm(k-H[b.name]) for k in kids],default=lens[b.name]*.8)); b.head=q; b.tail=q+dirs[b.name]*float(L)
NEW=[]
def chain(nm,pts,parent):
    p=eb[P+parent]
    for i in range(len(pts)-1): b=eb.new(f'{nm}_{i}'); b.head=pts[i]; b.tail=pts[i+1]; b.parent=p; b.use_connect=False; p=b; NEW.append(b.name)
for k,a in enumerate(SK_A): chain(f'Skirt{k:02d}',[(float(ell(a,*skr(y))[0]),y,float(ell(a,*skr(y))[1])+HZ(y)) for y in SK_Y],'Hips')
for nm,pts in HAIRB.items(): chain(nm,pts,'Head')
bpy.ops.object.mode_set(mode='OBJECT'); Rig.ALL=BN+NEW; Rig.AI={n.split(':')[-1]:i for i,n in enumerate(Rig.ALL)}; AI=Rig.AI; W0=np.c_[W0,np.zeros((len(W0),len(NEW)))]
for ac in bpy.data.actions:
    for l in ac.layers:
        for st in l.strips:
            for cb in st.channelbags:
                for c in list(cb.fcurves):
                    if c.data_path.endswith('location'):
                        if 'Hips' in c.data_path:
                            for k in c.keyframe_points: k.co.y*=KL; k.handle_left.y*=KL; k.handle_right.y*=KL
                        else: cb.fcurves.remove(c)
                    elif c.data_path.endswith('scale') or 'Skirt' in c.data_path or 'Hair' in c.data_path: cb.fcurves.remove(c)
HERE=os.path.dirname(os.path.abspath(__file__))
for part in ('girl_c_skin.py','girl_d_clothes.py','girl_e_hair.py','girl_f_spear.py','girl_g_lily.py','girl_h_carry.py'):
    t0_=__import__('time').time(); os.path.exists(HERE+'/'+part) and exec(compile(open(HERE+'/'+part).read(),part,'exec')); print(part,'%.1fs'%(__import__('time').time()-t0_),flush=True)
arm['sim_sizes']=[9.8,8.8,8.0,6.2,11.5,12.0,6.0,4.8]; arm.scale=(HEIGHT/200.,)*3; arm.rotation_mode='XYZ'; arm.rotation_euler=(math.pi/2,0,0); arm.location=(0,0,0)
bpy.data.orphans_purge(do_recursive=True)
for a in bpy.data.actions: a.use_fake_user=True
bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved girl:',sum(len(o.data.vertices) for o in bpy.data.objects if o.type=='MESH'),'verts; moves',[a.name for a in bpy.data.actions])
