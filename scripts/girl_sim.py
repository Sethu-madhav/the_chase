"""simulate(f0,f1): hair and skirt motion for the girl. Reads her animated body and keyframes the Hair*/Skirt* bones. Works at any scale or speed; dt = seconds per scene frame."""
import bpy,numpy as np,math
from mathutils import Matrix,Vector,Quaternion
P='mixamorig:'
def _chains(arm):
    names=sorted({b.name.rsplit('_',1)[0] for b in arm.data.bones if b.name.startswith(('Hair','Skirt'))}); return [(n,[b.name for b in sorted((b for b in arm.data.bones if b.name.rsplit('_',1)[0]==n),key=lambda b:b.name)]) for n in names]
def simulate(f0,f1,arm=None,dt=1/24,pre=30,sub=6,wind=(0,0,0),key=True,wrap=False):
    """the body is evaluated on frames f0..f1 (floats allowed through sc.frame_set); pre = settling steps on the first frame"""
    sc=bpy.context.scene; arm=arm or bpy.data.objects['Girl_Rig']; B=arm.data.bones; CH=_chains(arm); n=max(len(c) for _,c in CH)+1; rest=np.full((len(CH),n,3),np.nan); par=[]
    for i,(nm,bs) in enumerate(CH): rest[i,:len(bs)]=[B[b].head_local for b in bs]; rest[i,len(bs)]=B[bs[-1]].tail_local; par.append(B[bs[0]].parent.name)
    have=~np.isnan(rest[...,0]); L=np.linalg.norm(np.diff(rest,axis=1),axis=2); hair=np.array([c[0].startswith('Hair') for c in CH]); sk=~hair; fr=np.array([c[0].startswith('HairF') for c in CH]); ring=[i for i in range(len(CH)) if sk[i]]
    z_=list(arm.get('sim_sizes',(12.6,10.2,9.6,7.,15.,14.5)))      # thigh, knee, calf, ankle, waist, chest: how thick she is under the cloth
    cap=[(S+'UpLeg',S+'Leg',z_[0],z_[1],'s') for S in ('Left','Right')]+[(S+'Leg',S+'Foot',z_[2],z_[3],'s') for S in ('Left','Right')]+([('Spine','Spine2',z_[4],z_[5],'h'),('Spine2','Neck',14.,8.,'h')] if len(z_)<7 else [])+[('LeftShoulder','LeftArm',7.5,7.5,'h'),('RightShoulder','RightArm',7.5,7.5,'h')]
    cap=[c+(None,) for c in cap]+([(p_,e_,r_,q_,'h',(s_*z_[6],f_)) for f_ in (0,1) for s_ in (-1,1) for p_,e_,r_,q_ in (('Spine','Spine2',z_[4],z_[5]),('Spine2','Neck',z_[5],7.))] if len(z_)>6 else [])          # a flat back and chest: rolls side by side, so hair rests on them (back hair on the back, front braids on the chest)
    RL={b:np.linalg.inv(np.array(B[b].matrix_local)) for b in set(par)|{P+'Spine',P+'Spine2'}}; scale=arm.matrix_world.to_scale()[0]; g=np.array([0,0,-981.])/scale; frames=list(range(int(f0),int(f1)+1)); body=[]
    for f in frames:
        sc.frame_set(f); mw=np.array(arm.matrix_world); mw=mw.copy(); pb=arm.pose.bones; m0=mw.copy(); m0[:3]/=scale; T={b:m0@np.array(pb[b].matrix) for b in set(par)|{P+x for c in cap for x in c[:2]}}; body.append((m0,T))
    def targets(T): return np.stack([(np.c_[np.nan_to_num(rest[i]),np.ones(n)]@(T[par[i]]@RL[par[i]]).T)[:,:3] for i in range(len(CH))])
    hc=np.nanmean(rest[ring][:,0],0) if ring else np.zeros(3); od=rest[:,0]-hc; od[:,1]=0; od/=np.maximum(np.linalg.norm(od,axis=1,keepdims=True),1e-6); od[:,1]=.75   # skirt is pushed outward and up by a leg, never sideways into a split
    X=targets(body[0][1]); V=np.zeros_like(X); out=[]; h=dt/sub
    st=np.where(hair[:,None],.0065*np.array([1.,1.,.8,.55,.40])[None,:n],.050*np.array([1.,1.,.75,.55,.40])[None,:n])[...,None]; dmp=np.where(hair,2.2,3.2)[:,None,None]; w_=np.array(wind,float)/scale; tm=0.
    seq=[(0,0,pre*sub)]+[(k,k+1,sub) for k in range(len(frames)-1)]
    for a,b,ns in seq:
        for q in range(ns):
            u=(q+1)/ns if b>a else 0.; T={k:body[a][1][k]*(1-u)+body[b][1][k]*u for k in body[a][1]}; tg=targets(T); old=X.copy(); tm+=h; gust=w_*(1+.6*math.sin(tm*3.1)+.3*math.sin(tm*7.3)); V=V+(g+gust*hair[:,None,None])*h; V=V*np.exp(-dmp*h); X=X+V*h; X=X+(tg-X)*(1-(1-st)**(h*240)); X[:,0]=tg[:,0]
            if ring:                                           # neighbouring skirt panels hold together
                R=X[ring]; r0=np.linalg.norm(np.roll(rest[ring],-1,0)-rest[ring],axis=2,keepdims=True)
                for _ in range(2):
                    d=np.roll(R,-1,0)-R; l=np.linalg.norm(d,axis=2,keepdims=True); c=d*(1-np.clip(l,r0*.72,r0*1.10)/np.maximum(l,1e-6))*.5; c[:,0]=0; R=R+c-np.roll(c,1,0)
                X[ring]=R
            for it in range(5):
                for k in range(1,n): d=X[:,k]-X[:,k-1]; l=np.linalg.norm(d,axis=1,keepdims=True); X[:,k]=np.where(have[:,k:k+1],X[:,k-1]+d/np.maximum(l,1e-6)*L[:,k-1:k],X[:,k])
                for p,e,r0_,r1,kind,lat in cap:
                    A,E=T[P+p][:3,3],T[P+e][:3,3]; sh=(T[P+p]@RL[P+p]@np.array([lat[0],0,(z_[7]-B[P+p].head_local[2])*lat[1],0]))[:3] if lat else None; A,E=(A+sh,E+sh) if lat else (A,E); ab=E-A; sel=np.where(sk if kind=='s' else hair if lat is None else fr if lat[1] else hair&~fr)[0]; Y=X[sel][:,1:]; t=np.clip((Y-A)@ab/(ab@ab),0,1)[...,None]; c=A+ab*t; d=Y-c; l=np.linalg.norm(d,axis=2,keepdims=True); r=r0_+(r1-r0_)*t; m=(l<r)&have[sel][:,1:,None]; 
                    if kind=='s':
                        M_=T[par[ring[0]]]@RL[par[ring[0]]]; u_=ab/np.linalg.norm(ab); o=od[sel]@M_[:3,:3].T; o=o-(o@u_)[:,None]*u_; o/=np.maximum(np.linalg.norm(o,axis=1,keepdims=True),1e-6); o=o[:,None]; dp=d-(d@u_)[...,None]*u_; b_=(dp*o).sum(2,keepdims=True); q_=np.maximum(b_*b_-(dp*dp).sum(2,keepdims=True)+r*r,0); new=Y+o*np.clip(-b_+np.sqrt(q_),0,2.2*r)
                    else: new=c+d/np.maximum(l,1e-6)*r
                    X[sel[:,None],np.arange(1,n)[None]]=np.where(m,new,Y)
            V=(X-old)/h; sp=np.linalg.norm(V,axis=2,keepdims=True); V*=np.minimum(1,2500/np.maximum(sp,1e-6))
        if b>a or (a,b)==(0,0): out.append(X.copy())
    for (nm,bs) in CH:
        for b in bs: arm.pose.bones[b].rotation_mode='QUATERNION'
    for k,f in enumerate(frames):                              # turn the points into bone rotations
        m0,T=body[k]; Mi=np.linalg.inv(m0)
        for i,(nm,bs) in enumerate(CH):
            pm=Matrix((Mi@T[par[i]]).tolist()); prest=B[par[i]].matrix_local; pts=(np.c_[out[k][i],np.ones(n)]@Mi.T)[:,:3]
            for j,b in enumerate(bs):
                base=pm@(prest.inverted()@B[b].matrix_local); y=(base.to_3x3()@Vector((0,1,0))).normalized(); d=Vector(pts[j+1]-pts[j]).normalized(); q=y.rotation_difference(d); M=q.to_matrix()@base.to_3x3().normalized(); lq=(base.to_3x3().normalized().inverted()@M).to_quaternion(); pb=arm.pose.bones[b]; pb.rotation_quaternion=lq
                if key: pb.keyframe_insert('rotation_quaternion',frame=f)
                pm=Matrix.Translation(base.translation)@M.to_4x4(); prest=B[b].matrix_local
    return out
def play(arm,n,cyc=0):
    """play a Mixamo move (30 fps) in our 24 fps scene; cyc = 1 for a looping run"""
    ac=bpy.data.actions[n].copy(); arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]; f0,f1=ac.frame_range; fc=[c for l in ac.layers for s in l.strips for cb in s.channelbags for c in cb.fcurves]
    for c in fc:
        for k in c.keyframe_points: k.co.x=(k.co.x-f0)*.8+1; k.handle_left.x=(k.handle_left.x-f0)*.8+1; k.handle_right.x=(k.handle_right.x-f0)*.8+1
        if cyc: md=c.modifiers.new('CYCLES'); md.mode_before=md.mode_after='REPEAT_OFFSET' if c.data_path.endswith('Hips"].location') else 'REPEAT'
    return (f1-f0)*.8
