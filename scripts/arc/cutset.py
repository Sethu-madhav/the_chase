"""Cuts the swamp's models (trees, log, rocks, lily pads) into angular planes, once; shots then swap these in for the smooth ones.
blender -b assets/environment/environment.blend --python scripts/arc/cutset.py -- <out.blend> <part> <parts>"""
import bpy,sys,os,time,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); a_=sys.argv[sys.argv.index('--')+1:]; out,part,parts=a_[0],int(a_[1]),int(a_[2]); sys.path[:0]=[H,os.path.dirname(H)]
sys.argv=['x','--','assets/film/clip1_girl.blend','/tmp/arc_unused','1','100']; import clip1_set as CS, angular as AN, planes as PL
D=bpy.data; U={}
for o in D.objects:
    if o.type=='MESH' and not o.hide_render and not o.name.startswith('Girl_') and o.data.materials and o.data.materials[0]: U.setdefault(o.data.name,(o.data,o.data.materials[0].name,abs(o.matrix_world.to_scale()[0]),[m.type for m in o.modifiers]))
J=sorted([v for v in U.values() if v[1] in('Bark','BarkFar','ClipRock','Pad','Mud')],key=lambda v:-len(v[0].polygons))[part::parts]; keep=set(); t0=time.time(); print('models',len(J),flush=True)
for me,mt,sc_,md in J:
    n=me.name
    if 'SUBSURF' in md:                                       # far trees: their plain base shape is angular already
        c=me.copy(); c.name='cut|'+n; c.polygons.foreach_set('use_smooth',np.zeros(len(c.polygons),bool)); keep.add(c); continue
    N=len(me.vertices)
    if N<60 or n in('Pebbles',): continue
    c=me.copy(); c.name='cut|'+n; V=np.empty(N*3,np.float32); c.vertices.foreach_get('co',V); V=V.reshape(-1,3); T=AN.tri(c); di=np.sort(np.ptp(V,axis=0)); t=time.time()
    if mt=='Pad': size,it,sm,k=max(di[1]*.17,3.),90,3,.85
    elif mt=='ClipRock': size,it,sm,k=di[1]*.20,200,10,.95
    elif mt=='Mud': size,it,sm,k=26.,120,8,.95
    else: size,it,sm,k=float(np.clip(di[1]*.075,5,30)),110,8,.95
    L,_=PL.groups(V,T,size,(),False,sm,near=1.8); Vn,Nn=PL.cut(V,V,T,L,k,it=it); d=Vn-V
    if c.shape_keys:                                          # pads that sink: every key moves along
        for b in c.shape_keys.key_blocks: q=np.empty(N*3,np.float32); b.data.foreach_get('co',q); b.data.foreach_set('co',(q.reshape(-1,3)+d).ravel())
    AN.apply(c,Vn,T,Nn,L)
    if mt=='Pad': c.attributes.remove(c.attributes['custom_normal']) if 'custom_normal' in c.attributes else 0; c.polygons.foreach_set('use_smooth',np.zeros(len(c.polygons),bool))
    keep.add(c); print('CUT',n,mt,N,'size',round(size,1),'planes',L.max()+1,round(time.time()-t,1),flush=True)
D.libraries.write(os.path.abspath(out),keep,compress=False); print('all',len(keep),round(time.time()-t0,1),os.path.getsize(out)//1000000,'MB')
