"""burst(f0): keyframes the fallen log breaking at frame f0 as something runs through it along `dirn`. slow=2 -> half speed."""
import bpy,math,numpy as np
from mathutils import Vector,Quaternion,Matrix
from env_lib import height
def _z(x,y): return float(height(x,y))
def burst(f0,dirn=(-.97,.23,0.),frames=80,slow=1.,seed=3,power=1.):
    sc=bpy.context.scene; obs=list(bpy.data.collections['FallenLog'].objects); r=np.random.default_rng(seed); dt=1/24/slow; d=np.array(dirn)/np.linalg.norm(dirn); sh=[o for o in obs if o.get('role')=='shard']; hit=np.mean([np.array(o.location) for o in sh],0)-d*30
    for o in sh+[o for o in obs if o.get('role')=='splinter']:
        small=o['role']=='splinter'; p=np.array(o.location,float); o.rotation_mode='QUATERNION'; q=Quaternion((0,0,1),o.rotation_euler.z) if small else Quaternion(); e=p-hit; dist=np.linalg.norm(e); e=e/max(dist,1); k=math.exp(-dist/120)*power
        v=(d*r.uniform(120,560)*(1.25 if small else 1)+e*r.uniform(130,380)+np.array([0,0,r.uniform(60,300)]))*(.45+.75*k)+r.normal(0,60 if small else 25,3); w=Vector(r.normal(0,11 if small else 5.5,3)); D=np.array(o.dimensions); rest=1.2 if small else 5.; n0=Vector(o['out']) if not small else Vector((0,0,1)); land=0.
        if small:
            for h,f in ((True,f0-1),(False,f0)): o.hide_render=h; o.keyframe_insert('hide_render',frame=f)
        for i in range(frames+1):
            o.location=p; o.rotation_quaternion=q; o.keyframe_insert('location',frame=f0+i); o.keyframe_insert('rotation_quaternion',frame=f0+i)
            for _ in range(4):
                h=dt/4; v=v+np.array([0,0,-981.])*h; v*=1-.35*h; p=p+v*h
                if w.length>1e-4: q=(Quaternion(w.normalized(),w.length*h)@q).normalized()
                g=_z(p[0],p[1])+rest
                if p[2]<g:
                    p[2]=g; v[2]=-v[2]*.30 if v[2]<-70 else 0.; v[:2]*=.72; w=w*.72; land=min(1.,land+.10)
                if land>0:                                      # settle flat, bark side up or down
                    u=q@n0; t=Vector((0,0,1 if u.z>=0 else -1)); a=u.rotation_difference(t); q=(Quaternion().slerp(a,.10*land)@q).normalized()
    dg=bpy.context.evaluated_depsgraph_get()
    for o in [o for o in obs if o.get('role') in ('near','far')]:
        piv,ax=Vector(o['pivot']),Vector(o['axis']); co=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',co); co=co.reshape(-1,3)[::7]+np.array(o.location); m=np.linalg.norm(co-np.array(piv),axis=1); co=co[m>np.percentile(m,70)]; hm=np.array(hit); co=co[((co-np.array(piv))@(hm-np.array(piv)))>0]
        best=0.; s=1. if (Quaternion(ax,.1)@Vector(co.mean(0)-np.array(piv))).z<co.mean(0)[2]-piv.z else -1.
        for a in np.arange(0,.9,.01):
            M=np.array(Quaternion(ax,s*a).to_matrix()); c=(co-np.array(piv))@M.T+np.array(piv); best=a
            if (c[:,2]-height(c[:,0],c[:,1])).min()<-4: break
        o.rotation_mode='QUATERNION'; l0=Vector(o.location); T=.34 if o['role']=='near' else .42; print(o.name,'drops',round(math.degrees(best)),'deg')
        for i in range(frames+1):
            t=max(0,i*dt-.04); x=(t/T)**2 if t<T else 1-.10*abs(math.sin((t-T)/.16*math.pi))*math.exp(-(t-T)*7); kick=.035*math.exp(-t*9)*math.sin(t*40); Q=Quaternion(ax,s*best*x)@Quaternion((0,0,1),kick); o.rotation_quaternion=Q; o.location=piv+Q@(l0-piv); o.keyframe_insert('location',frame=f0+i); o.keyframe_insert('rotation_quaternion',frame=f0+i)
