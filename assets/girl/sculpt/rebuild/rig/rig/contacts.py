"""what touches what in the moves: spear, hands, hair, body (counts crossing faces). blender -b girl_rig_light.blend -P contacts.py"""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
A=bpy.data.objects['GirlRig']; sc=bpy.context.scene; O={n:bpy.data.objects[n] for n in('Girl','Spear','Hair_Back')}
for o in bpy.data.objects:
    if o.name in('Skirt','LegShape'): o.hide_viewport=True
G=O['Girl']; me=G.data; g={v.index:v.name for v in G.vertex_groups}; hand=np.zeros(len(me.vertices)); hd=hand.copy()
for v in me.vertices:
    for e in v.groups:
        if g[e.group].startswith(('Hand','Thumb','Index','Middle','Ring','Pinky')): hand[v.index]+=e.weight
        elif g[e.group].startswith(('ForeArm','UpperArm')): hd[v.index]+=e.weight
top=[g[max(v.groups,key=lambda e:e.weight).group] for v in me.vertices]
F=np.array([p.vertices[:] for p in me.polygons]); Fh=F[(hand[F]>.9).all(1)].tolist(); Fb=F[((hand+hd)[F]<.01).all(1)].tolist(); FA=F[(hand[F]<.01).all(1)].tolist(); f_={n:[p.vertices[:] for p in O[n].data.polygons] for n in('Spear','Hair_Back')}
def co(o,dg): m=o.evaluated_get(dg).data; q=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',q); M=np.array(o.matrix_world); return (q.reshape(-1,3)@M[:3,:3].T+M[:3,3]).tolist()
for act in bpy.data.actions:
    A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; R=[]; mh=__import__('collections').Counter(); mxw=__import__('collections').Counter()
    for f in range(1,int(act.frame_end)+1,6):
        sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); q=co(G,dg); T=BVHTree.FromPolygons; s=T(co(O['Spear'],dg),f_['Spear']); n=lambda a,b:len({i for i,_ in a.overlap(b)}); h=T(q,Fh); mxw.update(top[FA[i][0]] for i in {i for i,_ in T(q,FA).overlap(s)}); mh.update(top[Fb[i][0]] for i in {i for _,i in h.overlap(T(q,Fb))}); R.append([n(T(q,FA),s),n(h,s),n(h,T(q,Fb)),n(T(co(O['Hair_Back'],dg),f_['Hair_Back']),s)])
    R=np.array(R); print('ROW %-16s crossing faces, worst picture: spear-body %d, spear-hand %d, hand-body %d, hair-spear %d'%(act.name,*R.max(0)),'| spear in',mxw.most_common(3),'| hand in',mh.most_common(3),'pictures',(R>0).sum(0),flush=True)
