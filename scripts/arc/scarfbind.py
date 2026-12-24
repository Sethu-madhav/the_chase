"""Ties the simulated scarf of the portrait to her body so that she can wear it in every shot: weights are borrowed from the shirt and skin under it, then the pose is taken out.
blender -b <hero2.blend> --python scripts/arc/scarfbind.py -- <out.npz>"""
import bpy,sys,numpy as np
from mathutils.kdtree import KDTree
D=bpy.data; arm=D.objects['Girl_Rig']; dg=bpy.context.evaluated_depsgraph_get(); o=D.objects['Girl_Scarf']
for m in list(o.modifiers):
    if m.type in('SUBSURF','SOLIDIFY'): o.modifiers.remove(m)
bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get(); g=lambda q:(lambda v:(q.foreach_get('co',v),v.reshape(-1,3).astype(float))[1])(np.empty(len(q)*3,np.float32))
e=o.evaluated_get(dg); m=np.array(e.matrix_world); me=e.to_mesh(); S=g(me.vertices)@m[:3,:3].T+m[:3,3]; F=np.array([p.vertices[:] for p in me.polygons]); at=np.empty(len(S)*3,np.float32); me.attributes['rest'].data.foreach_get('vector',at)
OKB=[b.name for b in arm.data.bones if b.name.split(':')[-1] in('Spine','Spine1','Spine2','LeftShoulder','RightShoulder','LeftArm','RightArm')]; ix={n:i for i,n in enumerate(OKB)}; P,W=[],[]
for n in('Girl_Body','Girl_Top'):
    q=D.objects[n]; e=q.evaluated_get(dg); mm=np.array(e.matrix_world); v=g(e.to_mesh().vertices)@mm[:3,:3].T+mm[:3,3]; gi={x.index:ix[x.name] for x in q.vertex_groups if x.name in ix}; N=len(q.data.vertices); w=np.zeros((N,len(OKB)))
    for i,x in enumerate(q.data.vertices):
        for y in x.groups:
            if y.group in gi: w[i,gi[y.group]]=y.weight
    v=v[:N]; k=(w.sum(1)>.3)&(v[:,2]>85)&(v[:,2]<122); P.append(v[k]); W.append(w[k])
P,W=np.concatenate(P),np.concatenate(W); r=np.random.default_rng(1).permutation(len(P))[:30000]; P,W=P[r],W[r]; kd=KDTree(len(P)); [kd.insert(p,i) for i,p in enumerate(P)]; kd.balance(); w=np.array([np.mean([W[j] for _,j,_ in kd.find_n(p,30)],0) for p in S]); w[:,[ix[n] for n in OKB if n.endswith('Arm')]]*=.35; w/=w.sum(1,keepdims=True)
nb=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]); nb=np.r_[nb,nb[:,::-1]]; c=np.bincount(nb[:,0],minlength=len(S))[:,None]
for _ in range(120): w=.4*w+.6*np.stack([np.bincount(nb[:,0],w[nb[:,1],j],len(S)) for j in range(w.shape[1])],1)/np.maximum(c,1)
MW=np.array(arm.matrix_world); B=np.stack([MW@np.array(arm.pose.bones[n].matrix)@np.linalg.inv(np.array(arm.data.bones[n].matrix_local))@np.linalg.inv(MW) for n in OKB]); M=np.einsum('nb,bij->nij',w,B); R=np.linalg.solve(M,np.c_[S,np.ones(len(S))][...,None])[:,:3,0]
R=(np.c_[R,np.ones(len(R))]@np.linalg.inv(MW).T)[:,:3]; np.savez(sys.argv[-1],V=R.astype(np.float32),F=F.astype(np.int32),W=w.astype(np.float32),B=np.array(OKB),rest=at.reshape(-1,3)); print('SCARF bound',len(S),R.min(0).round(1),R.max(0).round(1),'weights',dict(zip([n.split(':')[-1] for n in OKB],w.mean(0).round(2))))
