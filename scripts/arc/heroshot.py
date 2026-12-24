"""The girl of the portrait in a shot of clip 1: her film moves, the new head, hair and scarf, the portrait's light. No swamp here, only her (shotpaint.py puts both together).
blender -b assets/film/clip1_girl.blend --python scripts/arc/heroshot.py -- <hero_head.npz> <head_parts.npz> <scarf.npz> <out folder> <samples> <shot>:<frames> ...     frames: 5 | 1-20 | 1-72/2 | 5,9"""
import bpy,sys,os,math,time,numpy as np
from mathutils import Vector,Matrix
H=os.path.dirname(os.path.abspath(__file__)); a_=sys.argv[sys.argv.index('--')+1:]; sys.path[:0]=[H,os.path.dirname(H)]; sys.argv=['x']; from herokit import *; import facerig as FR, shotcam, clip1_moves as M; from looks import LOOK
D=bpy.data; sc=bpy.context.scene; r=sc.render; vl=bpy.context.view_layer; Z=dict(np.load(a_[0])); PT=dict(np.load(a_[1])); SF=dict(np.load(a_[2])); OUT,SP=a_[3],int(a_[4]); os.makedirs(OUT,exist_ok=True); face=FR.Face(Z); arm=D.objects['Girl_Rig']; FW,FH=shotcam.W,shotcam.H
co=lambda q,k='co':(lambda v:(q.foreach_get(k,v),v.reshape(-1,3).astype(float))[1])(np.empty(len(q)*3,np.float32)); NEW=('Girl_Body','Girl_Brows','Girl_Lash_L','Girl_Lash_R','Girl_Eye_L','Girl_Eye_R','Girl_Lace','Girl_LegCore'); SRC=[o for o in D.objects if o.type=='MESH' and o.name.startswith('Girl_') and o.name not in NEW[1:]]; ORDER={o.name:i for i,o in enumerate(SRC)}
for o in D.objects: o.hide_render=True
D.objects['Girl_Lily'].hide_viewport=False; cam=D.objects.new('ShotCam',D.cameras.new('ShotCam')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=9000; cam.data.clip_start=1.
def grab(o,dg): e=o.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); return me
def attr(me,k,v): q=me.attributes.get(k) or me.attributes.new(k,'FLOAT_COLOR' if k in('paint','mask') else 'FLOAT_VECTOR','POINT'); col=k in('paint','mask'); q.data.foreach_set('color' if col else 'vector',(np.c_[v,np.ones(len(v))] if col else np.asarray(v)).astype(np.float32).ravel())
def build(n,V,F,**at):
    me=D.meshes.new(n); me.vertices.add(len(V)); me.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); m=len(F); me.loops.add(m*4); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(m); me.polygons.foreach_set('loop_start',np.arange(m,dtype=np.int32)*4); me.update(calc_edges=True); [attr(me,k,v) for k,v in at.items()]; return me
def fit(a,b): ca,cb=a.mean(0),b.mean(0); u,s,vt=np.linalg.svd((a-ca).T@(b-cb)); R=vt.T@np.diag([1,1,np.sign(np.linalg.det(vt.T@u.T))])@u.T; return R,s.sum()/((a-ca)**2).sum(),ca,cb
def curve(name,H_,w,rest,mt,idx):
    n,kn=H_.shape[:2]; hc=D.hair_curves.new(name); hc.add_curves([kn]*n); hc.attributes['position'].data.foreach_set('vector',H_.astype(np.float32).ravel()); q=hc.attributes.get('radius') or hc.attributes.new('radius','FLOAT','POINT'); q.data.foreach_set('value',w.astype(np.float32).ravel()); t=np.gradient(H_,axis=1); t/=np.maximum(np.linalg.norm(t,axis=2,keepdims=True),1e-6)
    for k,v in(('rest',rest),('tan',t)): q=hc.attributes.new(k,'FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',np.ascontiguousarray(v,np.float32).ravel())
    hc.materials.append(mt); o=D.objects.new(name,hc); sc.collection.objects.link(o); o.pass_index=idx; return o
# ---- skin of her body goes on where the painted face ends
nk=(Z['V'][:,1]>150)&(Z['V'][:,1]<161)&(Z['M'][:,2]<.35); BASE=np.median(Z['C'][nk],0) if nk.sum()>50 else np.array(L(190,132,106)); BASE=.4*BASE+.6*np.array(L(196,138,111)); print('HS skin',(BASE**(1/2.2)*255).round())
def bodyskin(R):
    x,y,z=R.T; a=np.abs(x); C=np.tile(BASE,(len(R),1)); g=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y-cy)/ry)**2)
    def mix(m,c,k): C[:]=C*(1-(m*k)[:,None])+np.array(L(*c))*(m*k)[:,None]
    leg=ss(100,85,y); mix(g(9.5,52,8,6)*ss(-1,4,z)*leg,(196,104,86),.42); mix(ss(14,4,y),(192,104,88),.38); arm_=ss(16,24,a)*ss(100,112,y); mix(arm_*np.exp(-((a-46)/4.)**2)*ss(1,-3,z),(196,104,88),.4); mix(arm_*ss(68,78,a),(204,112,94),.42); mix(arm_*np.exp(-((a-20)/6)**2),(200,120,98),.3)
    n=np.sin(x*.9+y*.31+2.*np.sin(z*.4))*np.sin(y*.55-z*.7); C*=(1+.05*n)[:,None]; return C
def covered(P,N_):
    """which points of shirt, strap and shoulders lie under the scarf and need not be there"""
    from mathutils.kdtree import KDTree
    s=SF['V'].astype(float); row=np.tile(np.arange(64),150); kd=KDTree(len(s)); [kd.insert(p,i) for i,p in enumerate(s)]; kd.balance(); o=np.zeros(len(P),bool)
    for i in np.flatnonzero((P[:,1]>134)&(P[:,1]<160)&(np.abs(P[:,0])<28)):
        for h in(-2.4,-1.2,0.,1.4,2.8,4.2):
            _,j,d=kd.find(P[i]+N_[i]*h)
            if d<1.25: o[i]|=row[j]<59; break
    return o
for n_ in('Girl_Top','Girl_Strap'):
    import bmesh; me=D.objects[n_].data; q=covered(co(me.vertices),co(me.vertices,'normal')); bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm,geom=[bm.verts[i] for i in np.flatnonzero(q)],context='VERTS'); bm.to_mesh(me); bm.free(); print('HS under the scarf',n_,q.sum(),len(q))
BC=co(D.objects['Girl_Body'].data.vertices); TUCK=covered(BC,co(D.objects['Girl_Body'].data.vertices,'normal')); BODY_=TUCK&(np.abs(BC[:,0])<18.); TUCK&=~BODY_      # shoulders: out of the way near the neck, tucked in a little further out
_lab={}
def pieces(me,n):
    """which bead every point belongs to"""
    if n not in _lab:
        ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); lab=np.arange(len(me.vertices))
        while True:
            q=lab.copy(); np.minimum.at(q,ed[:,0],lab[ed[:,1]]); np.minimum.at(q,ed[:,1],q[ed[:,0]]); q=q[q]
            if (q==lab).all(): break
            lab=q
        _lab[n]=np.unique(lab,return_inverse=True)[1]
    return _lab[n]
knot=D.objects['Girl_HeadbandKnot']; KN=co(knot.data.vertices); NOD=dict(s16=10.); SLOT=None; MT={}; made=[]
def head(dg):
    me=grab(knot,dg); q=co(me.vertices)[:len(KN)]; D.meshes.remove(me); R,k,ca,cb=fit(KN,q); return R,k,(lambda p:(p-ca)@R.T*k+cb),(lambda w:((w-cb)@R)/k+ca)
def dress(shot,ppc):
    """every garment, the head and the hair for the frame that is set"""
    global SLOT
    dg=bpy.context.evaluated_depsgraph_get(); X,names={},[]; R,k,T0,inv=head(dg); nod=5.5+NOD.get(shot,0.); lay=lambda p:FR.lay(p,9.5,nod); T=lambda p:T0(lay(p)); th=math.radians(nod-9.5); LAY=np.array([[1,0,0],[0,math.cos(th),-math.sin(th)],[0,math.sin(th),math.cos(th)]]); dens=float(np.clip(ppc/26.,.10,1.)); key={q.name:q.value for q in D.objects['Girl_Body'].data.shape_keys.key_blocks}; pts=[]
    def put(me,n): me.name='P'; made.extend(wear(me,n,ORDER.setdefault(n,len(ORDER)),X,names,MT,dens)); pts.append(co(me.vertices)[::7])
    # scarf: carried by chest and shoulders
    MW=np.array(arm.matrix_world); B=np.stack([MW@np.array(arm.pose.bones[n].matrix)@np.linalg.inv(np.array(arm.data.bones[n].matrix_local)) for n in SF['B']]); q=np.einsum('nb,bij,nj->ni',SF['W'].astype(float),B,np.c_[SF['V'],np.ones(len(SF['V']))].astype(float))[:,:3]; me=build('scarf',q,SF['F'],rest=SF['rest']); o=D.objects.new('scarf',me); sc.collection.objects.link(o); s=o.modifiers.new('s','SUBSURF'); s.levels=s.render_levels=2; s=o.modifiers.new('t','SOLIDIFY'); s.thickness=.8; s.offset=1; vl.update(); dg=bpy.context.evaluated_depsgraph_get(); m2=grab(o,dg); D.objects.remove(o); D.meshes.remove(me); put(m2,'Girl_Scarf')
    for o in SRC:
        n=o.name; me=grab(o,dg)
        if 'rest' not in me.attributes and len(me.vertices)==len(o.data.vertices): attr(me,'rest',co(o.data.vertices))
        if n=='Girl_Body':
            Rr=co(me.attributes['rest'].data,'vector'); y=Rr[:,1]; q=np.hypot(Rr[:,0],Rr[:,2]-2.); bad=(np.abs(Rr[:,0])<14)&((y>158.5)|((y>154)&(q<9.4))|((y>149)&(q<7.2)))|BODY_; q=co(me.vertices); q[TUCK]-=co(me.vertices,'normal')[TUCK]*1.3; me.vertices.foreach_set('co',q.astype(np.float32).ravel()); import bmesh; bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm,geom=[bm.verts[i] for i in np.flatnonzero(bad)],context='VERTS'); bm.to_mesh(me); bm.free(); attr(me,'paint',bodyskin(co(me.attributes['rest'].data,'vector')))
        elif n.startswith(('Girl_Hair','Girl_Headband','Girl_Beads')):
            q=inv(co(me.vertices)); j=pieces(me,n) if 'Beads' in n else None
            if j is None: q=FR.crown(q,True)
            else: c=np.stack([np.bincount(j,q[:,a])/np.bincount(j) for a in range(3)],1); q=q+(FR.crown(c,True)-c)[j]
            me.vertices.foreach_set('co',T(q).astype(np.float32).ravel()); me.update()
        elif n=='Girl_Lily' and SLOT is not None:              # once it sits in the band it follows the smaller head
            q=inv(co(me.vertices)); c=q.mean(0); w=float(FR.ss(26.,7.,np.linalg.norm(c-SLOT))); c2=lay(FR.crown(c[None],True))[0]; q=(c+(c2-c)*w)+(q-c)*(1-.12*w); me.vertices.foreach_set('co',T0(q).astype(np.float32).ravel()); me.update()
        put(me,n)
    # head: expression and gaze of the film moves on the new face
    e=D.objects['Girl_Eye_L']; me=grab(e,dg); Re=fit(co(e.data.vertices),co(me.vertices)[:len(e.data.vertices)])[0]; D.meshes.remove(me); G_=LAY.T@(R.T@Re); gz=G_@np.array([0,0,1.]); pit=float(np.arcsin(np.clip(gz[1],-1,1)))
    P,Hh=face.pose(float(np.interp(key.get('Blink',0),[.15,.9],[0,1])),.30+.35*key.get('Brows',0),key.get('Smile',0),.55*key.get('Brows',0),min(2.*key.get('Open',0),1.3),pit); q=lambda n,k_:PT[f'{n}|{k_}']; put(build('f',T(P),q('Girl_Face','F'),rest=q('Girl_Face','rest'),paint=q('Girl_Face','paint'),mask=q('Girl_Face','mask')),'Girl_Face')
    for n,sd in(('L',1),('R',-1)): n='Girl_Face_Eye_'+n; l=(q(n,'rest')-[sd*5.645,177.54,17.])/3.2; put(build('e',T(l@G_.T*Z['eye'][3]+[sd*Z['eye'][0],Z['eye'][1],Z['eye'][2]]),q(n,'F'),rest=q(n,'rest')),n)
    n='Girl_Face_Teeth'; put(build('t',T(q(n,'V').astype(float)),q(n,'F'),rest=q(n,'rest'),paint=q(n,'paint'),mask=q(n,'mask')),n)
    ws=np.abs(PT['Girl_Face_Wisps|rest'][:,0,2]/3.7-1400.5)>.7; q=lambda n,k_:PT[f'{n}|{k_}'][ws] if 'Wisp' in n else PT[f'{n}|{k_}']      # the locks beside the braids only scratch her cheek here
    thick=max(1.,26./ppc)**.8                                 # far away single hairs would vanish
    for n,h,mt,ix in(('Girl_Face_Wisps',q('Girl_Face_Wisps','H').astype(float),MT['hairs'],9005),('Girl_Face_Brow',Hh[face.brow],MT.setdefault('brow',None) or MT.__setitem__('brow',mat('brow',2)) or MT['brow'],9002),('Girl_Face_Lash',Hh[face.lash],MT.setdefault('lash',None) or MT.__setitem__('lash',mat('lash',3)) or MT['lash'],9003)): made.append(curve(n,T(h.reshape(-1,3)).reshape(h.shape),q(n,'w')*k/PT.get('k',.75)*thick**(1. if ix!=9005 else 1.),q(n,'rest'),mt,ix))
    return X,names,np.concatenate(pts),T(np.array([[0,176.,6.]]))[0]
passes(vl); cycles(sc,SP); c=sc.cycles; r.resolution_x,r.resolution_y=FW,FH; r.use_border=r.use_crop_to_border=True; r.use_persistent_data=False
def sun(v,e,col,an): l=D.lights.new('S','SUN'); l.energy=e; l.color=col; l.angle=math.radians(an); o=D.objects.new('S',l); sc.collection.objects.link(o); o.rotation_euler=Vector(v).normalized().to_track_quat('Z','Y').to_euler(); return o
w=D.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.55,.55,.78,1); w.node_tree.nodes['Background'].inputs[1].default_value=.50; lamps=[]
def lights(shot):
    """the portrait's five lights, the sun standing where it stands in the swamp of this shot"""
    [D.objects.remove(o) for o in lamps]; lamps.clear(); K=LOOK[shot]; m=cam.matrix_world; rt,up,d=[Vector(m.col[i][:3]) for i in range(3)]; lamps.append(sun(K['key'],11.,(1.,.87,.68),2.)); lamps.append(sun(-rt*.30+d*.62+up*.72,1.35,(.84,.84,1.),60.)); lamps.append(sun(K['rim'],1.5,(1.,.86,.70),10.)); lamps.append(sun(-rt*.35+d*.7-up*.5,.42,(1.,.72,.68),70.))
def shoot(nm,first,X,names,pts,hd):
    """three passes over the part of the picture she fills: all light, light without the sun, clean outlines"""
    t0=time.time(); m=np.array(cam.matrix_world); q=(pts-m[:3,3])@m[:3,:3]; q=q[q[:,2]<-4]; f=cam.data.lens/18; x,y=q[:,0]/-q[:,2]*f/2+.5,q[:,1]/-q[:,2]*f*FW/FH/2+.5; ppc=cam.data.lens/36*FW/np.linalg.norm(hd-m[:3,3]); k=2 if ppc>15 else 3 if ppc>6 else 4; W=FW*k; st=lambda v,n,up:min(max((math.ceil if up else math.floor)(v*n/2)*2,0),n); x0,x1,y0,y1=st(x.min()-.012,FW,0),st(x.max()+.012,FW,1),st(y.min()-.03,FH,0),st(y.max()+.03,FH,1); r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=x0/FW,x1/FW,y0/FH,y1/FH; f=nm+'_a.exr'; r.filepath=f; key=lamps[0]
    r.resolution_percentage=100*k//2; c.samples=SP; c.use_denoising=True; c.use_adaptive_sampling=True; c.pixel_filter_type='BLACKMAN_HARRIS'; c.filter_width=1.5; bpy.ops.render.render(write_still=True); a=load(f); key.hide_render=True; c.samples=max(16,SP*2//3); bpy.ops.render.render(write_still=True); a2=load(f); key.hide_render=False; r.resolution_percentage=100*k; c.samples=1; c.use_denoising=False; c.use_adaptive_sampling=False; c.pixel_filter_type='BOX'; c.filter_width=.01; bpy.ops.render.render(write_still=True); b=load(f)
    v3=lambda q,k:np.stack([q[k][j] for j in(('X','Y','Z') if 'X' in q[k] else 'RGB')],-1); np.savez(nm+'.tmp.npz',sky=v3(a2,'Combined'),rgb=v3(a,'Combined'),A=a['Combined']['A'],O=a['Ao']['R'] if 'R' in a['Ao'] else a['Ao']['X'],R=v3(b,'Rs'),T=v3(b,'Tg').astype(np.float16),C=v3(b,'Co').astype(np.float16),M=v3(b,'Mk').astype(np.float16),I=np.rint(list(b['Id'].values())[0]).astype(np.int16),P=v3(b,'Position'),N=v3(b,'Normal').astype(np.float16),cam=m,lens=cam.data.lens,box=np.array([x0,FH-y1,x1,FH-y0]),k=k,suns=np.array([(Matrix(o.matrix_world).col[2][:3]) for o in lamps]),names=np.array(names),**X); os.replace(nm+'.tmp.npz',nm+'.npz'); return round(time.time()-t0,1),(x1-x0,y1-y0,k,round(ppc,1))
for job in a_[5:]:
    shot,fr=job.split(':'); fr,_,st=fr.partition('/'); F=[]
    for q in fr.split(','): x=[int(v) for v in q.split('-')]; F+=list(range(x[0],x[-1]+1,int(st or 1)))
    ly=D.objects['Girl_Lily']; ly.animation_data_clear(); ly.data.shape_keys.animation_data_clear(); M.use(shot); SLOT=None      # nothing of the shot before stays on the flower
    if shot=='s16': sc.frame_set(64); dg=bpy.context.evaluated_depsgraph_get(); me=grab(D.objects['Girl_Lily'],dg); SLOT=head(dg)[3](co(me.vertices)).mean(0); print('HS slot',SLOT.round(1))
    for f in F:
        t0=time.time(); sc.frame_set(f); shotcam.aim(cam,shot,(f-1)/24.); vl.update(); hd=np.array(arm.matrix_world@arm.pose.bones['mixamorig:Head'].matrix.translation); ppc=cam.data.lens/36*FW/np.linalg.norm(hd-np.array(cam.location)); X,names,pts,hd=dress(shot,ppc); lights(shot); vl.update(); t1=time.time(); t,i=shoot(f'{OUT}/{shot}_{f:03d}',f==F[0],X,names,pts,hd)
        for o in made: q=o.data; D.objects.remove(o); (D.hair_curves if q.id_type=='CURVES' else D.meshes).remove(q)
        made.clear(); print('HS',shot,f,'dress',round(t1-t0,1),'render',t,'box',i,flush=True)
