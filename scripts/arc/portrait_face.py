"""Carries a new face (made from the same MakeHuman base) over to the finished girl: smooth both bases the same way, compare point by point, keep only the head.
blender -b --factory-startup --python scripts/arc/portrait_face.py -- <old body.npz> <new body.npz> <out.npz>"""
import bpy,sys,numpy as np
a_=sys.argv[sys.argv.index('--')+1:]; A,B=[np.load(p,allow_pickle=True) for p in a_[:2]]; F,G=A['F'],A['G']; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def dense(V,grp,n=3):
    f=F[G==grp]; u,i=np.unique(f,return_inverse=True); i=i.reshape(f.shape); me=bpy.data.meshes.new('d'); me.from_pydata(V[u].tolist(),[],[tuple(dict.fromkeys(q)) for q in i.tolist()]); o=bpy.data.objects.new('d',me); bpy.context.scene.collection.objects.link(o); m=o.modifiers.new('s','SUBSURF'); m.levels=n; m.use_limit_surface=False; bpy.context.view_layer.update(); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); q=np.empty(len(e.data.vertices)*3,np.float32); e.data.vertices.foreach_get('co',q); bpy.data.objects.remove(o); return q.reshape(-1,3).astype(float)
VA,VB=A['V'].astype(float),B['V'].astype(float); body=np.unique(F[G=='body']); ey=np.concatenate([np.unique(F[G==g]) for g in('helper-l-eye','helper-r-eye')])
# line the two heads up by skull and ears, so that hair and headband still fit
p=VA[body]; k=(p[:,1]>170)&((p[:,2]<4)|(p[:,1]>188)); X,Y=p[k],VB[body][k]; mx,my=X.mean(0),Y.mean(0); s=np.sqrt(((X-mx)**2).sum()/((Y-my)**2).sum()); fit=lambda v:(v-my)*s+mx; print('PF scale',round(float(s),3),'left over',np.abs(fit(Y)-X).mean().round(2))
OA,OB=dense(VA,'body'),fit(dense(VB,'body')); k=OA[:,1]>150; OA,OB=OA[k],OB[k]; D=OB-OA; w=ss(153,163,OA[:,1])*ss(-1.,6.,OA[:,2])*(1-ss(186,193,OA[:,1])); D*=w[:,None]
E=[]
for g in('helper-r-eye','helper-l-eye'): i=np.unique(F[G==g]); a,b=VA[i],fit(VB[i]); ca,cb=(a.max(0)+a.min(0))/2,(b.max(0)+b.min(0))/2; E.append(np.r_[ca,cb,np.ptp(b,axis=0).mean()/np.ptp(a,axis=0).mean()]); print('PF eye',g,ca.round(2),cb.round(2),'size',E[-1][-1].round(3))
np.savez_compressed(a_[2],P=OA.astype(np.float32),D=D.astype(np.float32),eyes=np.array(E)); print('PF saved',len(OA),'largest move',np.linalg.norm(D,axis=1).max().round(2))
