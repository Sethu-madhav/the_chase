"""do head and hair cut through the shoulder plate, the chest or the shoulders in the moves? counts crossing faces. blender -b girl_rig_light.blend -P headgap.py -- every [names]"""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
ev=int(sys.argv[sys.argv.index('--')+1]); A=bpy.data.objects['GirlRig']; sc=bpy.context.scene; G=bpy.data.objects['Girl']
for o in bpy.data.objects:
    if o.name in('Skirt','LegShape','Spear'): o.hide_viewport=True
me=G.data; g={v.index:v.name for v in G.vertex_groups}; hw=np.zeros(len(me.vertices)); nw=hw.copy(); pw=hw.copy()
for v in me.vertices:
    for e in v.groups:
        n=g[e.group]
        if n=='Head': hw[v.index]=e.weight
        elif n=='Neck': nw[v.index]=e.weight
        elif n=='Pauldron.R': pw[v.index]=e.weight
F=np.array([p.vertices[:] for p in me.polygons]); z=np.zeros(len(hw)*3); me.vertices.foreach_get('co',z); z=z.reshape(-1,3); c=z[F].mean(1)
Fh=F[(hw[F]>.97).all(1)&(c[:,2]<1.50)]; Fp=F[(pw[F]>.9).all(1)]; Fb=F[((hw+nw)[F]<.02).all(1)&(pw[F]<.1).all(1)&(c[:,2]>1.05)&(np.abs(c[:,0])<.36)]; print('ROW faces head',len(Fh),'plate',len(Fp),'body',len(Fb))
def co(o,dg): m=o.evaluated_get(dg).data; q=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',q); M=np.array(o.matrix_world); return (q.reshape(-1,3)@M[:3,:3].T+M[:3,3]).tolist()
HB=[(bpy.data.objects[n],[p.vertices[:] for p in bpy.data.objects[n].data.polygons]) for n in('Hair_Back','Braid_L_Front','Braid_R_Front','Braid_L_Side','Braid_R_Side')]; Fh,Fp,Fb=Fh.tolist(),Fp.tolist(),Fb.tolist()
ONLY=sys.argv[sys.argv.index('--')+2:]
for act in [a for a in bpy.data.actions if not ONLY or a.name in ONLY]:
    A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; R=[]
    for f in range(1,int(act.frame_end)+1,ev):
        sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); q=co(G,dg); T=lambda x,y:BVHTree.FromPolygons(x,y); p,b,h=T(q,Fp),T(q,Fb),T(q,Fh); R.append([len({i for i,_ in h.overlap(p)}),len({i for i,_ in h.overlap(b)})]+[len({i for i,_ in t.overlap(p)}|{i for i,_ in t.overlap(b)})*100/len(fc) for t,fc in((T(co(o,dg),fc),fc) for o,fc in HB)])
    R=np.array(R); print('HEAD %-16s head faces in plate %3d (picture %d) in body %3d (picture %d) | hair crossing %% worst'%(act.name,R[:,0].max(),1+ev*R[:,0].argmax(),R[:,1].max(),1+ev*R[:,1].argmax()),R[:,2:].max(0).round(1),'mean',R[:,2:].mean(0).round(1),flush=True)
