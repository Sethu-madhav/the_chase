"""builds every move: rig/mv_<name>.npz"""
import sys; sys.path.insert(0,'rig'); from sim import *
Rz=lambda a:Ro.from_rotvec([0,0,a]).as_matrix()
def rotall(G,hip,ank,R,o): return R@G,(hip-o)@R.T+0,{s:(a-o)@R.T for s,a in ank.items()}
def smoothR(G,s):
    if s<=0: return G
    X=gaussian_filter1d(G,s,axis=0,mode='nearest'); U,_,Vt=np.linalg.svd(X); return U@Vt
def axis(G,b,ax,deg,kids=True):                    # turn bone b (and all below it) about a direction given in her upright frame
    d=np.radians(np.broadcast_to(deg,len(G))); hd=heading(G); A=np.einsum('nij,j->ni',Rz3(hd),ar(ax,float)); R=Ro.from_rotvec(A*d[:,None]).as_matrix(); i=BI[b]; sub=[j for j in range(len(BN)) if j==i or isdown(j,i)]; G[:,sub]=R[:,None]@G[:,sub]; return G
def isdown(j,i):
    while PAR[j]>=0:
        j=PAR[j]
        if j==i: return True
    return False
def heading(G): f=np.einsum('nij,j->ni',G[:,BI['Hips']]@RR[BI['Hips']].T,ar([0,-1.,0])); return np.unwrap(np.arctan2(f[:,0],-f[:,1]))
def Rz3(h): c,s=np.cos(h),np.sin(h); o=np.zeros_like(c); return np.stack([np.stack([c,-s,o],-1),np.stack([s,c,o],-1),np.stack([o,o,o+1],-1)],-2)
def local(G,b,deg,ax):                             # bend a bone about its own rest-frame axis (fingers)
    R=Ro.from_rotvec(ar(ax,float)*np.radians(deg)).as_matrix(); i=BI[b]; p=PAR[i]; G[:,i]=G[:,p]@RR[p].T@R@RR[i]
def fingers(G,curl,sides='LR'):                    # curl 0 = as sculpted, 1 = fist
    for s in sides:
        g=1 if s=='L' else -1
        for q,f in enumerate(('Index','Middle','Ring','Pinky')):
            for k,a in zip('123',(62,85,55)): local(G,f'{f}{k}.{s}',g*a*curl*(1+.06*q),(0,1,0))
        for k,a in zip('123',(8,22,30)): local(G,f'Thumb{k}.{s}',g*a*curl,(0,1,.6))
    return G
REC=lambda G,b:G[:,BI[b]]@RR[BI[b]].T               # turn of a bone away from how it stands in the T-pose
KIDS={b:[j for j in range(len(BN)) if isdown(j,BI[b])] for b in('Neck','Head')}
def neck(G,loop=False,s=1.,swing=1.,body=1.,most=50.):
    """upper body, neck and head move as one: small jumps smoothed, the head goes along with the chest (swing = how much it still works against
    it in the rhythm of the steps, 1 = as recorded; body = how much the chest swings), the turn is shared evenly by neck and head joint"""
    md='wrap' if loop else 'nearest'; low=lambda x,s:gaussian_filter1d(x,s,axis=0,mode=md); T=lambda R:np.swapaxes(R,-1,-2); G=G.copy(); e2=lambda R:Ro.from_matrix(R).as_euler('ZXY'); m2=lambda e:Ro.from_euler('ZXY',e).as_matrix()
    def sm(R,s): U,_,Vt=np.linalg.svd(low(R,s)); return U@Vt
    if s>0:
        for b in('Hips','Spine','Chest','UpperChest','Neck','Head','Shoulder.L','Shoulder.R'): G[:,BI[b]]=sm(G[:,BI[b]],s if b!='Hips' else .7*s)
    damp=lambda e,f:low(e,6)+(e-low(e,6))*ar(f); hipR,old=sm(REC(G,'Hips'),6),REC(G,'UpperChest')
    if body<1:                                     # turn and tilt of the chest around its own slow course
        e=np.unwrap(e2(T(hipR)@old),axis=0); new=hipR@m2(damp(e,(body,1,body))); d=Ro.from_matrix(new@T(old)).as_rotvec()
        for b,k in(('Spine',.33),('Chest',.67),('UpperChest',1),('Shoulder.L',1),('Shoulder.R',1),('Neck',1),('Head',1)): G[:,BI[b]]=Ro.from_rotvec(d*k).as_matrix()@G[:,BI[b]]
    C,H=REC(G,'UpperChest'),REC(G,'Head'); e=np.unwrap(e2(T(C)@H),axis=0); e=damp(e,(swing,.5+.5*swing,swing)) if swing<1 else e
    for i,m in((0,most),(1,20),(2,17)): m=np.radians(m); a=np.abs(e[:,i])/m; e[:,i]=np.where(a>.6,np.sign(e[:,i])*m*(.6+.4*np.tanh((a-.6)/.4)),e[:,i])   # no further than a real neck goes
    q=np.clip((-e[:,0]-.3)/.5,0,1); lm=np.radians(22-30*q*q*(3-2*q)); k=np.radians(2.5); e[:,1]=lm-k*np.logaddexp(0,(lm-e[:,1])/k)      # looking over the right shoulder the chin stays above the shoulder plate
    r=m2(e); G[:,BI['Head']]=C@r@RR[BI['Head']]; G[:,BI['Neck']]=C@Ro.from_rotvec(Ro.from_matrix(r).as_rotvec()*.5).as_matrix()@RR[BI['Neck']]
    for j in KIDS['Head']:
        if not BN[j].startswith('Hair'): G[:,j]=G[:,BI['Head']]@RR[BI['Head']].T@RR[j]
    return G
def even(hip,st,loop,s=.8):                        # the hips glide up and down without jerks
    L=len(hip); q=np.outer(np.arange(L)/L,st) if loop else 0; return gaussian_filter1d(hip-q,s,axis=0,mode='wrap' if loop else 'nearest')+q
SOLE=lambda P,G,s:toe(P,G,s)
def ground(P,G,ank,still=.35):                     # floor height from the pictures where a foot stands
    z=[]; 
    for s in'LR': q=SOLE(P,G,s); v=np.linalg.norm(np.gradient(q.mean(1),axis=0),axis=1)*FPS; z.append(q[...,2].min(1)[v<np.percentile(v,35)])
    return np.median(np.concatenate(z))
def feet(G,hip,ank,vmax=.9,hmax=.035,lock=1.):
    """legs reach the recorded ankle places; while a foot stands it neither slides nor sinks"""
    n=len(G); P=fk(G,hip); info={}
    for s in'LR':
        tgt=ank[s].copy(); G=leg_ik(P,G,s,tgt); P=fk(G,hip)
    z0=ground(P,G,ank); hip=hip-[0,0,z0]; ank={s:a-[0,0,z0] for s,a in ank.items()}; P=fk(G,hip)
    for s in'LR':
        q=SOLE(P,G,s); low=q[...,2].min(1); ball=q[:,1:3].mean(1); heel=q[:,0]; vb=np.linalg.norm(np.gradient(ball[:,:2],axis=0),axis=1)*FPS; vh=np.linalg.norm(np.gradient(heel[:,:2],axis=0),axis=1)*FPS
        on=((np.minimum(vb,vh)<vmax)&(low<hmax)); on=np.convolve(on,[1,1,1],'same')>=2; tgt=ank[s].copy(); dz=np.zeros(n); iv=[]; i=0
        while i<n:
            if on[i]:
                j=i
                while j+1<n and on[j+1]: j+=1
                if j-i>=1: iv.append((i,j))
                i=j+1
            else: i+=1
        dx=np.full((n,3),np.nan)
        for i,j in iv:
            m=vb[i:j+1].mean()<=vh[i:j+1].mean()+.15; ref=ball if m else heel; c=np.median(ref[i:j+1,:2],0); dx[i:j+1,:2]=(c-ref[i:j+1,:2])*lock; dx[i:j+1,2]=-np.minimum(low[i:j+1],hmax)
        k=~np.isnan(dx[:,0]); w=np.zeros((n,3))
        if k.any():
            idx=np.arange(n)
            for a in range(3): w[:,a]=np.interp(idx,idx[k],dx[k,a])
            di=np.min(np.abs(idx[:,None]-idx[k][None]),1); w*=np.clip(1-di/6.,0,1)[:,None]**1.5; w=np.where(k[:,None],w,w); w=gaussian_filter1d(w,.8,axis=0,mode='nearest')
        tgt=tgt+w; low2=low+w[:,2]; tgt[:,2]+=np.maximum(-low2,0)
        G=leg_ik(P,G,s,tgt); P=fk(G,hip); info[s]=dict(iv=iv)
    for _ in range(2):                             # nothing below the floor
        for s in'LR':
            low=SOLE(P,G,s)[...,2].min(1); up=gaussian_filter1d(np.maximum(-low,0),.6,mode='nearest'); up=np.maximum(up,np.maximum(-low,0))
            if up.max()>1e-4: G=leg_ik(P,G,s,P[:,BI['Foot.'+s]]+up[:,None]*[0,0,1]); P=fk(G,hip)
    return G,hip,info
def spear_back(G,P):                               # spear tied across her back: point over the left shoulder
    b=BI['UpperChest']; d=unit(ar([.70,.01,.714])); R=between(ar([0,0,1.]),d); R=R@Rz(np.radians(20)); X=G[:,b]@RR[b].T; G[:,BI['Spear']]=X@R@RR[BI['Spear']]; c=ar([.016,.163,1.105]); return P[:,b]+np.einsum('nij,j->ni',X,c-RP[b])+np.einsum('nij,j->ni',X@R,ar([-.932,0,.85])-ar([-.932,0,.95]))
def helpers(G):                                    # same rules as the constraints in Blender (needed for contacts)
    for s in'LR':
        a,p,k=BI['UpperArmSwing.'+s],BI['Shoulder.'+s],BI['UpperArm.'+s]; X=G[:,p]@RR[p].T; G[:,a]=between(np.einsum('nij,j->ni',X,RR[k][:,1]),G[:,k][:,:,1])@X@RR[a]
    a,p,k=BI['Pauldron.R'],BI['Shoulder.R'],BI['UpperArmSwing.R']; X=G[:,p]@RR[p].T; Y=G[:,k]@RR[k].T; r=Ro.from_matrix(Y@np.swapaxes(X,-1,-2)).as_rotvec()*.45; G[:,a]=Ro.from_rotvec(r).as_matrix()@X@RR[a]; return G
HP={s:['Hand.'+s]+[f'{x}{k}.{s}' for x in('Index','Middle','Pinky') for k in'13'] for s in'LR'}
def arm_ik(P,G,s,target):                          # bend shoulder and elbow so that the wrist lands on target; hand keeps its angle
    a,b,c=BI['UpperArm.'+s],BI['ForeArm.'+s],BI['Hand.'+s]; l1=np.linalg.norm(RP[b]-RP[a]); l2=np.linalg.norm(RP[c]-RP[b]); h=P[:,a]; d=target-h; L=np.linalg.norm(d,axis=1); Lc=np.clip(L,abs(l1-l2)+.02,(l1+l2)*.998); u=d/L[:,None]; k0=P[:,b]-h; pole=k0-(k0*u).sum(1,keepdims=True)*u; pole=unit(pole+1e-6)
    ca=np.clip((l1*l1+Lc*Lc-l2*l2)/(2*l1*Lc),-1,1); kn=h+u*(l1*ca)[:,None]+pole*(l1*np.sqrt(1-ca*ca))[:,None]; an=h+u*Lc[:,None]; G[:,a]=between(P[:,b]-P[:,a],kn-h)@G[:,a]; G[:,b]=between(P[:,c]-P[:,b],an-kn)@G[:,b]; return G
def hands_off(G,H,gap=.016):                       # hands glide over legs and hips instead of going into them
    for it in range(6):
        P=fk(G,H); worst=0
        for s in'LR':
            push=np.zeros((len(G),3)); deep=np.zeros(len(G))
            for c in CAP:
                if BN[c[0]].startswith(('Shoulder','Pauld','Neck','Spear')): continue
                A=carry(G,P,c[0],c[1]); B=carry(G,P,c[0],c[2]); ab=B-A
                for h in HP[s]:
                    x=P[:,BI[h]]; t=np.clip(((x-A)*ab).sum(1)/(ab*ab).sum(1),0,1)[:,None]; e=x-A-ab*t; L=np.linalg.norm(e,axis=1); d=c[3]*(1-t[:,0])+c[4]*t[:,0]+gap-L; m=d>deep; deep=np.where(m,d,deep); push[m]=(e/L[:,None]*d[:,None])[m]
            sp=spear_back(G,P); u=(G[:,BI['Spear']]@RR[BI['Spear']].T)[:,:,2]          # and round the spear on her back
            fa=lambda k:P[:,BI['ForeArm.'+s]]*(1-k)+P[:,BI['Hand.'+s]]*k
            for x,gp in [(P[:,BI[h]],.052) for h in HP[s]]+[(fa(k),.066) for k in(.35,.55,.75,.9)]:
                x=x-sp; t=np.clip((x*u).sum(1),-.85,.85)[:,None]; e=x-u*t; L=np.linalg.norm(e,axis=1); d=gp-L; m=d>deep; deep=np.where(m,d,deep); push[m]=(e/L[:,None]*d[:,None])[m]
            worst=max(worst,deep.max())
            if deep.max()<.001: continue
            w=gaussian_filter1d(push,1.6,axis=0,mode='nearest'); f=np.linalg.norm(push,axis=1).max()/max(np.linalg.norm(w,axis=1).max(),1e-6); G=arm_ik(P,G,s,P[:,BI['Hand.'+s]]+w*min(f,1.8))
        if worst<.003: break
    if worst>.012: print(f'      hands still {worst*100:.1f} cm in')
    return G
def finish(name,G,hip,loop=0,pre=20,meta={}):
    """adds spear, physics and saves. loop = pictures in one cycle (motion then moves on by 'step' each cycle)"""
    n=len(G); step=meta.get('step')
    if loop:                                       # play the cycle many times, keep the last one
        rep=max(3,int(np.ceil(110/loop))+1); H=np.concatenate([hip+ar(step)*i for i in range(rep)]+[hip[:1]+ar(step)*rep]); GG=np.concatenate([G]*rep+[G[:1]])
    else:                                          # hold the first picture before the start, moving at the starting speed
        v=(hip[min(3,n-1)]-hip[0])/3*ar([1,1,0])*meta.get('lead',1); H=np.vstack([(hip[0]+v*(i-pre))[None] for i in range(pre)]+[hip]); GG=np.concatenate([G[:1]]*pre+[G])
    GG=GG.copy(); GG[:,BI['Root']]=RR[BI['Root']]; 
    GG=hands_off(GG,H); GG=helpers(GG); P=fk(GG,H); sp=spear_back(GG,P); P[:,BI['Spear']]=sp; GG,pts=simulate(GG,P)
    if loop:
        a=(rep-1)*loop; gap_=np.linalg.norm(pts[a]-pts[a+loop]+ar(step)[None,None],axis=-1)[:,1:][IDX>=0].max(); prev=GG[a-loop:a+1].copy(); GG=GG[a:a+loop+1]; print(f'      loose parts come back within {gap_*100:.1f} cm',flush=True); H=H[a:a+loop+1]-ar(step)*(rep-1); sp=sp[a:a+loop+1]-ar(step)*(rep-1); pts=pts[a:a+loop+1]-ar(step)*(rep-1)
        Lq={}; OG=GG.copy()
        for j in range(len(BN)):                   # last picture = first picture
            if BN[j].startswith(('Skirt','Hair','Braid','Fang','Bag')):
                pj=PAR[j]; Lq[j]=np.swapaxes(OG[:,pj],-1,-2)@OG[:,j]; Lp=np.swapaxes(prev[:,pj],-1,-2)@prev[:,j]; e=Ro.from_matrix(np.swapaxes(Lq[j],-1,-2)@Lp).as_rotvec(); u=np.linspace(0,1,loop+1); u=u*u*(3-2*u); GG[:,j]=GG[:,pj]@Lq[j]@Ro.from_rotvec(e*u[:,None]).as_matrix()
    else: GG,H,sp,pts=GG[pre:],H[pre:],sp[pre:],pts[pre:]
    P=fk(GG,H); P[:,BI['Spear']]=sp; n=len(GG)
    # to Blender's numbers: turn of each bone relative to its parent and its own rest
    Q=np.zeros((n,len(BN),4)); LRm=np.zeros((len(BN),3,3))
    for j in range(len(BN)):
        p=PAR[j]; L=np.swapaxes(GG[:,p],-1,-2)@GG[:,j] if p>=0 else GG[:,j]; r0=RR[p].T@RR[j] if p>=0 else RR[j]; q=Ro.from_matrix(r0.T@L).as_quat()[:,[3,0,1,2]]
        for t in range(1,n):
            if (q[t]*q[t-1]).sum()<0: q[t]=-q[t]
        Q[:,j]=q
    hl=np.einsum('ij,nj->ni',RR[BI['Hips']].T,H-RP[BI['Hips']]); sl=np.einsum('ij,nj->ni',RR[BI['Spear']].T,sp-RP[BI['Spear']])
    np.savez(f'rig/moves_out/{name}.npz',Q=Q,hip=hl,spear=sl,H=H,G=GG,P=P,pts=pts,loop=loop,step=step if loop else (0,0,0)); return GG,H,P
def report(name,G,H,P,inf):
    s_=[]
    for s in'LR':
        q=SOLE(P,G,s); low=q[...,2].min(1); b=q[:,1:3].mean(1); h=q[:,0]; sl=[min(np.linalg.norm(np.diff(b[i:j+1,:2],axis=0),axis=1).sum(),np.linalg.norm(np.diff(h[i:j+1,:2],axis=0),axis=1).sum())*100/max(j-i,1) for i,j in inf[s]['iv'] if j<len(P)]; s_.append(f'{s}: {len(sl)} steps, slide {np.mean(sl) if sl else 0:.2f} cm/picture, lowest {low.min()*100:+.1f} cm')
    print(f'{name:10s} {len(G):3d} pictures  '+' | '.join(s_),flush=True)
def start(nm,a=None,b=None,face=None,smooth=0):    # load, put on her, face the camera (-y), start at the origin
    src=load(nm,a,b); G,hip,inf=retarget(src); ank=inf['ank']; G=smoothR(G,smooth)
    h=heading(G); t=hip[min(6,len(hip)-1)]-hip[0]; an=-np.arctan2(t[0],-t[1]) if np.linalg.norm(t[:2])>.12 and face is None else -(h[0] if face is None else face); o=ar([hip[0,0],hip[0,1],0]); G,hip,ank=rotall(G,hip,ank,Rz(an),o); return G,hip,ank
SW=[BI[n[:-2]+('.R' if n.endswith('.L') else '.L')] if n.endswith(('.L','.R')) and n[:-2]+('.R' if n.endswith('.L') else '.L') in BI else BI[n] for n in BN]
def mirror(G,hip,ank):                             # the same move with left and right swapped
    M=np.diag([-1.,1,1]); D=G@np.swapaxes(RR,-1,-2); X=G.copy()
    for j in range(len(BN)): X[:,SW[j]]=M@D[:,j]@M@RR[SW[j]]
    c=RP[BI['Hips']][0]; h=hip*[-1,1,1]+[2*c,0,0]; return X,h,{a:ank[b]*[-1,1,1] for a,b in(('L','R'),('R','L'))}
def best_cycle(G,lo,hi,Lmin,Lmax):                 # the place where the motion comes back to itself most exactly
    B=[BI[x] for x in('Thigh.L','Thigh.R','Shin.L','Shin.R','UpperArm.L','UpperArm.R','Chest')]; hd=heading(G); F=np.swapaxes(Rz3(hd),-1,-2)[:,None]@G[:,B]
    return min((np.linalg.norm(Ro.from_matrix(np.swapaxes(F[a:a+3],-1,-2).reshape(-1,3,3)@F[a+L:a+L+3].reshape(-1,3,3)).as_rotvec(),axis=-1).sum()/3,a,L) for L in range(Lmin,Lmax) for a in range(lo,min(hi,len(G))-L-3))
def widen(ank,L=0.,R=0.): return {'L':ank['L']+[L,0,0],'R':ank['R']-[R,0,0]}
def spread(G,L=0,R=None):
    R=L if R is None else R; axis(G,'UpperArm.L',(0,1,0),-L); axis(G,'UpperArm.R',(0,1,0),R); return G
def cyc(G,hip,ank,a,L,fade=5):                     # cut one cycle a..a+L and melt its end into its beginning
    st=(hip[a+L]-hip[a])*[1,1,0]; g=G[a:a+L].copy(); h=hip[a:a+L].copy(); k={s:v[a:a+L].copy() for s,v in ank.items()}
    for i in range(fade):                          # last pictures lean towards what came before the first one
        t=L-fade+i; w=(i+1)/(fade+1); w=w*w*(3-2*w); src=a-fade+i
        if src<0: continue
        r=Ro.from_matrix(np.swapaxes(g[t],-1,-2)@G[src]).as_rotvec(); g[t]=g[t]@Ro.from_rotvec(r*w).as_matrix(); h[t]=h[t]*(1-w)+(hip[src]+st)*w
        for s in k: k[s][t]=k[s][t]*(1-w)+(ank[s][src]+st)*w
    return g,h,k,st
