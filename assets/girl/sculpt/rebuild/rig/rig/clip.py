"""how much of the skirt sits inside the trousers: blender -b anim.blend -P rig/clip.py -- every Name ..."""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; ev=int(a[0]); A=bpy.data.objects['GirlRig']; sc=bpy.context.scene; G,S=bpy.data.objects['Girl'],bpy.data.objects['Skirt']; l=np.load('rig/lab.npz'); nm=[str(x) for x in l['names']]; me=G.data; ok=np.isin(l['L'],[nm.index(k) for k in('trouser','khaki','wrap')]); co=np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co',co); F=np.zeros(len(me.polygons)*3,int); me.polygons.foreach_get('vertices',F); F=F.reshape(-1,3); Zw=np.load('rig/light.npz')['V_Girl'][:,2]; F=F[(ok[F]&(Zw[F]<.90)).all(1)]; F=F[::1]
def ev_(o,dg): m=o.evaluated_get(dg).to_mesh(); c=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',c); c=c.reshape(-1,3); M=np.array(o.matrix_world); return c@M[:3,:3].T+M[:3,3]
def test():
    dg=bpy.context.evaluated_depsgraph_get(); g=ev_(G,dg); s=ev_(S,dg)[::7]; t=BVHTree.FromPolygons(g.tolist(),F.tolist()); d=[]
    for p in s:
        h,n,i,q=t.find_nearest(Vector(p),.08); d.append(9 if h is None else q*(1 if (Vector(p)-h).dot(n)>=0 else -1))
    return np.array(d)
A.data.pose_position='REST'; r0=test(); print('REST inside >2 mm %.1f%%'%((r0<-.002).mean()*100)); free=r0>.002; A.data.pose_position='POSE'
Sv=np.load('rig/light.npz')['V_Skirt'][::7]; Z=Sv[:,2]; AZ=np.degrees(np.arctan2(Sv[:,0],-(Sv[:,1]+.0)))%360; ZB=np.linspace(.45,.9,10); AB=np.linspace(0,360,17); ALLH=np.histogram2d(Z[free],AZ[free],[ZB,AB])[0]
for n in a[1:]:
    BZ=np.zeros((9,16)); TOT=0; act=bpy.data.actions[n]; A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; R=[]
    for f in range(1,int(act.frame_end)+1,ev): sc.frame_set(f); d=test()[free]; bad=d<-.006; BZ+=np.histogram2d(Z[free][bad],AZ[free][bad],[ZB,AB])[0]; TOT+=1; R.append(((d<-.002).mean()*100,(d<-.012).mean()*100,-d.min()*1000))
    R=np.array(R); print('CLIP %-16s inside mean %.1f%% worst %.1f%% | deeper than 12 mm mean %.1f%% worst %.1f%% | deepest %.0f mm'%(n,R[:,0].mean(),R[:,0].max(),R[:,1].mean(),R[:,1].max(),R[:,2].max()),flush=True)
    print('share inside, rows top to bottom z .9..45, columns angle 0=front 90=her left'); [print('   z%.2f '%ZB[i],' '.join('%3.0f'%(100*BZ[i,j]/max(TOT*ALLH[i,j],1)) for j in range(16))) for i in range(8,-1,-1)] if n==a[1] else 0
