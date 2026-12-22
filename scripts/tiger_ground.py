"""Keep paws and tail above the floor (z=0) in every action, with smooth per-frame corrections."""
import bpy,math,numpy as np
from mathutils import Matrix,Vector
LOOPS=('Run','Walk','Walk Fast')
def smooth(a,cyc,r=3):                                 # envelope: never below the need, no pops
    pad=lambda x:np.pad(x,2*r,mode='wrap' if cyc else 'edge'); m=pad(a); n=len(a)
    m=np.array([m[max(0,i-r):i+r+1].max() for i in range(len(m))]); k=np.hanning(2*r+3)[1:-1]; k/=k.sum()
    return np.convolve(m,k,'same')[2*r:2*r+n]
def ground(arm,body,fur):
    sc=bpy.context.scene; md=fur.modifiers['Rig']; md.show_viewport=False; S=arm.scale[0]
    gi={g.index for g in body.vertex_groups if 'Tail' in g.name and 'Pony' not in g.name}; n=len(body.data.vertices)
    T=np.array([sum(g.weight for g in v.groups if g.group in gi)>.5 for v in body.data.vertices])
    root=arm.pose.bones[0]; tb=next(b for b in arm.pose.bones if 'Tail1_' in b.name)
    for a in bpy.data.actions:
        arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]; F=range(0,int(round(a.frame_range[1]))+1); cyc=a.name in LOOPS; low=[]; ang=[]; R=[]; Q=[]
        for f in F:
            sc.frame_set(f); e=body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); q=np.empty(n*3); e.vertices.foreach_get('co',q); q=q.reshape(-1,3)
            low.append(max(0,-q[~T,2].min())); h=np.array(tb.head); v=q[T]-h; v=v[v[:,2]<0] if (v[:,2]<0).any() else v; ang.append((h,v)); R.append(root.matrix.copy()); Q.append(tb.matrix.copy())
        c=cyc and len(low)>1; lift=smooth(np.array(low[:-1] if c else low),cyc); lift=np.append(lift,lift[0]) if c else lift
        need=[]
        for (h,v),l in zip(ang,lift):
            t=0
            while t<70 and (h[2]+l+v[:,2]*math.cos(math.radians(t))+v[:,0]*math.sin(math.radians(t))).min()<4: t+=1
            need.append(t)
        th=smooth(np.array(need[:-1] if c else need,float),cyc); th=np.append(th,th[0]) if c else th
        out=[]
        for i,f in enumerate(F):
            sc.frame_set(f); root.matrix=Matrix.Translation((0,0,lift[i]))@R[i]; bpy.context.view_layer.update()
            p=tb.matrix.to_translation(); tb.matrix=Matrix.Translation(p)@Matrix.Rotation(-math.radians(th[i]),4,'Y')@Matrix.Translation(-p)@tb.matrix; bpy.context.view_layer.update()
            out.append((root.location.copy(),tb.rotation_quaternion.copy()))
        for cb in (cb for ly in a.layers for sp in ly.strips for cb in sp.channelbags):
            for fc in list(cb.fcurves):
                if fc.data_path in (f'pose.bones["{root.name}"].location',f'pose.bones["{tb.name}"].rotation_quaternion'): cb.fcurves.remove(fc)
        pq=None
        for f,(l,q) in zip(F,out):
            if pq and pq.dot(q)<0: q.negate()
            pq=q; root.location=l; tb.rotation_quaternion=q; root.keyframe_insert('location',frame=f); tb.keyframe_insert('rotation_quaternion',frame=f)
        print('ground: %-9s max lift %.1f cm, max tail raise %.0f deg, biggest lift step %.1f cm/frame'%(a.name,lift.max()*S,th.max(),np.abs(np.diff(lift)).max()*S))
    md.show_viewport=True
