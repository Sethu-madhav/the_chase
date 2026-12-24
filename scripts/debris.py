"""Things thrown up by the chase: mud, torn grass, leaves, twigs. Units: cm, 24 fps, slow=2 -> half speed.
kick(frame,(x,y),kind,dirn)  kinds: step (her foot), paw (the tiger digs in), skid (long slide)      dirn = where the bits fly to
burst_leaves(frame,centre,radii,dirn,n)   a bush exploding into leaves and twigs
part_bush(bush)  -> an empty: put it on whatever pushes through; its scale x = how wide the bush opens, scale y = shaking
contacts(arm,bones,f0,f1)  -> [(frame,bone,(x,y,z))] every time a foot or paw takes hold of the ground"""
import bpy,math,numpy as np
from mathutils import Vector as V
from env_lib import rgb,mesh,put,coll,nrm,ss,grid,height,Build,tube
from life import material,node,attr,calc,gmath,gvec,named,tree,fattr,ball
from liquid import liquid
GREEN=[rgb(112,152,52),rgb(84,130,46),rgb(140,172,66),rgb(64,104,40)]; LITTER=[rgb(214,152,46),rgb(196,104,40),rgb(150,112,62),rgb(112,152,52),rgb(168,160,70)]; EARTH=[rgb(84,58,38),rgb(104,74,48),rgb(64,44,30),rgb(122,92,62)]
def _clod(m,t):
    """damp crumbly earth: rough, darker in the hollows, a wet glint here and there"""
    P=attr(t,'rest','Vector'); b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Specular IOR Level'].default_value=.40
    def tex(sc,d): n=node(t,'ShaderNodeTexNoise'); n.inputs['Scale'].default_value=sc; n.inputs['Detail'].default_value=d; t.links.new(P,n.inputs['Vector']); return n.outputs[0]
    a,f=tex(.8,3),tex(1.7,8); hs=node(t,'ShaderNodeHueSaturation'); t.links.new(attr(t,'col','Color'),hs.inputs['Color']); t.links.new(calc(t,'ADD',.30,calc(t,'MULTIPLY',f,1.15)),hs.inputs['Value']); t.links.new(hs.outputs[0],b.inputs['Base Color']); t.links.new(calc(t,'SUBTRACT',1.15,calc(t,'MULTIPLY',a,1.25),clamp=True),b.inputs['Roughness']); bp=node(t,'ShaderNodeBump'); bp.inputs['Strength'].default_value=.6; bp.inputs['Distance'].default_value=.6; t.links.new(f,bp.inputs['Height']); t.links.new(bp.outputs[0],b.inputs['Normal']); return b.outputs[0]
def _slop(m,t):
    """wet mud in the air"""
    g=node(t,'ShaderNodeNewGeometry'); b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Specular IOR Level'].default_value=.6
    def tex(sc,d): n=node(t,'ShaderNodeTexNoise'); n.inputs['Scale'].default_value=sc; n.inputs['Detail'].default_value=d; t.links.new(g.outputs['Position'],n.inputs['Vector']); return n.outputs[0]
    a,f=tex(.10,3),tex(1.1,4); mx=node(t,'ShaderNodeMix',data_type='RGBA'); mx.inputs['A'].default_value=(*rgb(58,38,24),1); mx.inputs['B'].default_value=(*rgb(112,80,52),1); t.links.new(a,mx.inputs['Factor']); t.links.new(mx.outputs['Result'],b.inputs['Base Color']); t.links.new(calc(t,'ADD',.12,calc(t,'MULTIPLY',f,.45)),b.inputs['Roughness']); bp=node(t,'ShaderNodeBump'); bp.inputs['Strength'].default_value=.6; bp.inputs['Distance'].default_value=.5; t.links.new(f,bp.inputs['Height']); t.links.new(bp.outputs[0],b.inputs['Normal']); return b.outputs[0]
# ---------- single bits, lying flat as they will come to rest ----------
def _yaw(v,a): c,s=math.cos(a),math.sin(a); return np.stack([v[:,0]*c-v[:,1]*s,v[:,0]*s+v[:,1]*c,v[:,2]],1)
def leaf(r,L):
    u=np.linspace(0,1,6)[:,None]; v=np.linspace(-1,1,3)[None]; w=L*.24*np.sin(np.pi*np.clip(u,0,1)**.8)**.8+.02; cu=r.uniform(-.25,.35); return np.stack([(u-.5)*L*np.ones_like(v),w*v,L*(cu*(u-.5)**2+.10*np.abs(v)*np.sin(np.pi*u))],-1).reshape(-1,3),grid(6,3),(.82+.30*(1-np.abs(v))*np.ones_like(u)).reshape(-1,1)
def blade(r,L):
    u=np.linspace(0,1,6)[:,None]; v=np.array([[-1,1.]]); w=L*.034*(1.05-u**2)+.10; b=r.uniform(-.5,.5); return np.stack([(u-.5)*L*np.ones_like(v),w*v+b*L*(u-.5)**2,.12*L*(.25-(u-.5)**2)*np.ones_like(v)],-1).reshape(-1,3),grid(6,2),(.55+.6*u*np.ones_like(v)).reshape(-1,1)
_B=ball((0,0,0),(1,1,1),7,9)
_B2=ball((0,0,0),(1,1,1),16,22)
def clod(r,s):                                            # broken faces, then crumbled edges; big ones carry more detail
    P,F=_B2 if s>1.3 else _B; N=nrm(r.normal(size=(9,3))); h=r.uniform(.55,1.,9); k=np.min(h/np.maximum(P@N.T,.08),1); k=np.minimum(k,1.15); q=r.normal(size=(3,3)); k=k*(1+.10*np.sin(P@q[0]*5)+.08*np.sin(P@q[1]*9)+.06*np.sin(P@q[2]*15)); return P*np.maximum(k,.3)[:,None]*s*r.uniform(.65,1.25,3),F,(.70+.45*(k-.5)/.6)[:,None]
def sod(r,s):                                             # a lump of earth with the grass still on it
    v,f,c=clod(r,s); v[:,2]*=.7; Vs,Fs,Cs=[v],[f],[c*EARTH[r.integers(4)]]; k=len(v)
    for _ in range(9): b,g,q=blade(r,s*r.uniform(3.,5.5)); b=b[:,[2,1,0]]*[1,1,1]; b[:,2]-=b[:,2].min(); a=r.uniform(-.7,.7); b=np.stack([b[:,0]+b[:,2]*math.sin(a),b[:,1],b[:,2]*math.cos(a)],1); b=_yaw(b,r.random()*6.28)+[r.normal(0,s*.4),r.normal(0,s*.4),s*.3]; Vs.append(b); Fs.append(g+k); Cs.append(q*GREEN[r.integers(4)]); k+=len(b)
    return np.concatenate(Vs),np.concatenate(Fs),np.concatenate(Cs)
def twig(r,L): P=np.stack([np.linspace(-.5,.5,6)*L,r.normal(0,.05*L,6).cumsum()*.4,np.abs(r.normal(0,.02*L,6))],1); v,f=tube(P,np.linspace(.018,.007,6)*L+.06,5); return v,f,np.full((len(v),1),.9)
# ---------- they all fly by the same rule ----------
def _rule():
    g=bpy.data.node_groups.get('DebrisFly')
    if g: return g
    g,out,fr=tree('DebrisFly'); F=lambda n:named(g,n,'FLOAT'); t=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',fr,F('t0')),F('fps')); on=gmath(g,'GREATER_THAN',t,0.); tl=F('tl'); wet=gmath(g,'SUBTRACT',1.,gmath(g,'MULTIPLY',F('sinks'),gmath(g,'GREATER_THAN',t,tl))); landed=gmath(g,'GREATER_THAN',t,tl); t=gmath(g,'MINIMUM',gmath(g,'MAXIMUM',t,0.),tl); k=F('kd'); E=gmath(g,'EXPONENT',gmath(g,'MULTIPLY',gmath(g,'MULTIPLY',k,t),-1.)); e1=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',1.,E),k); fall=gmath(g,'DIVIDE',gmath(g,'MULTIPLY',gmath(g,'SUBTRACT',e1,t),F('gv')),k)
    def zv(x): n=g.nodes.new('ShaderNodeCombineXYZ'); g.links.new(x,n.inputs[2]); return n.outputs[0]
    left=gmath(g,'SUBTRACT',t,tl); p=gvec(g,'ADD',gvec(g,'ADD',named(g,'c0'),gvec(g,'SCALE',named(g,'v0'),e1)),zv(fall)); p=gvec(g,'ADD',p,gvec(g,'SCALE',named(g,'sw'),gmath(g,'MULTIPLY',gmath(g,'SINE',gmath(g,'MULTIPLY',left,7.5)),gmath(g,'MINIMUM',gmath(g,'MULTIPLY',t,2.5),1.))))
    ro=g.nodes.new('ShaderNodeVectorRotate'); ro.rotation_type='AXIS_ANGLE'; g.links.new(g.nodes.new('GeometryNodeInputPosition').outputs[0],ro.inputs['Vector']); g.links.new(named(g,'ax'),ro.inputs['Axis']); g.links.new(gmath(g,'MULTIPLY',left,F('spin')),ro.inputs['Angle']); sq=g.nodes.new('ShaderNodeCombineXYZ'); flat=gmath(g,'SUBTRACT',1.,gmath(g,'MULTIPLY',landed,F('squash'))); sq.inputs[0].default_value=1; sq.inputs[1].default_value=1; g.links.new(flat,sq.inputs[2]); off=gvec(g,'MULTIPLY',ro.outputs[0],sq.outputs[0]); g.links.new(gvec(g,'ADD',p,gvec(g,'SCALE',off,gmath(g,'MULTIPLY',on,wet))),out); return g
def fly(name,mat,bits,C,V0,T0,f0,slow,kd,gv,spin,sway,squash,r,ground,rest):
    """bits: [(verts,faces,colour)]; C start points, V0 speeds, T0 seconds after f0"""
    n=len(bits); kd,gv,spin,sway,rest=[np.broadcast_to(np.asarray(x,float),(n,)) for x in (kd,gv,spin,sway,rest)]; tt=np.arange(0,7,.02)[None]; k=kd[:,None]; e1=(1-np.exp(-k*tt))/k; x,y,z=[C[:,i:i+1]+V0[:,i:i+1]*e1 for i in range(3)]; z=z+gv[:,None]*(e1-tt)/k; h=ground(x,y); water=h<-1.; h=np.where(water,.4,h)+rest[:,None]; hit=(z<=h)&(tt>.05); i=np.where(hit.any(1),hit.argmax(1),tt.shape[1]-1); tl=tt[0,i]; sink=water[np.arange(n),i]*(squash>0)
    ax=nrm(r.normal(size=(n,3))); a=r.random(n)*6.283; sw=np.stack([np.cos(a),np.sin(a),0*a],1)*sway[:,None]; cnt=np.array([len(b[0]) for b in bits]); st=np.r_[0,np.cumsum(cnt)[:-1]]; R=lambda q:np.repeat(q,cnt,0); V_=np.concatenate([b[0] for b in bits]); me=mesh(name,V_,np.concatenate([b[1]+s for b,s in zip(bits,st)]),np.concatenate([b[2] for b in bits]),mat,glow=0.,sway=0.)
    fattr(me,'rest',V_+R(r.uniform(0,90,(n,3))))
    for k_,q in dict(c0=C,v0=V0,t0=f0+np.asarray(T0)*24*slow,fps=np.full(n,24.*slow),tl=tl,kd=kd,gv=gv,spin=spin*r.choice([-1,1],n),sw=sw,ax=ax,squash=np.full(n,float(squash)),sinks=sink.astype(float)).items(): fattr(me,k_,R(q))
    o=put(me,'Debris',name=name); o.modifiers.new('Fly','NODES').node_group=_rule()
    for h_,f in ((True,f0-1),(False,f0)): o.hide_render=h_; o.keyframe_insert('hide_render',frame=int(f))
    return o
#         clods, size, crumbs, blades, leaves, sods, speed
KICK=dict(step=(40,(.6,2.6),420,34,9,1,(80,260)),paw=(130,(.7,4.6),1900,90,30,6,(120,430)),skid=(300,(.9,5.6),3600,240,70,18,(90,400)))     # larger than life, so it reads on screen
def _dirs(n,r,d,up,spread):
    a=math.atan2(d[1],d[0])+r.normal(0,spread,n); e=np.radians(np.clip(r.normal(up,13,n),8,86)); return np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],1)
def kick(f0,at,kind='paw',dirn=(1,0),power=1.,slow=1.,seed=None,ground=height,wet=False,frames=0,along=(0,0),litter=LITTER,bare=False):
    """frames>0 : keeps throwing for that many frames while the foot moves by `along` (a skid). bare=True: open mud, hardly any grass"""
    nc,(s0,s1),nd,nb,nl,ns,(v0,v1)=KICK[kind]; nb,nl,ns=(nb//7,nl//3,min(ns,1)) if bare else (nb,nl,ns); r=np.random.default_rng(int(f0*13+abs(at[0])*7+abs(at[1]))%99991 if seed is None else seed); d=np.array(dirn[:2],float); d/=max(np.linalg.norm(d),1e-6); mud=material('Clod',_clod); fol=bpy.data.materials['Foliage']; out=[]; sp={'step':4.,'paw':9.,'skid':13.}[kind]
    def start(n):
        t=r.random(n)*(frames/24 if frames else {'step':.05,'paw':.09,'skid':.1}[kind]); u=(t/(frames/24))[:,None] if frames else np.zeros((n,1)); xy=np.array(at[:2],float)+r.normal(0,sp*.45,(n,2))+u*np.array(along,float); fade=(1-.55*u) if frames else 1.; return np.c_[xy,ground(xy[:,0],xy[:,1])+.3],t,fade
    S=np.r_[s0+(s1-s0)*r.random(nc)**2.4,r.uniform(.07,.62,nd)**1.0*np.where(r.random(nd)<.7,.45,1.)]; n=nc+nd; C,T,fd=start(n); v=(v0+(v1-v0)*r.random(n)**1.5)*power; out.append(fly('MudBits',mud,[(lambda b:(b[0],b[1],b[2]*EARTH[r.integers(4)]))(clod(r,s)) for s in S],C,_dirs(n,r,d,52,.52)*v[:,None]*fd,T,f0,slow,np.clip(.55/np.maximum(S,.1),.3,2.),981.,r.uniform(3,16,n),0.,.45,r,ground,S*.35))
    # wet mud pulled out of the ground: ropes that thin and break into drops, over a low torn sheet
    m,per,rd,vx={'step':(14,40,.65,.26),'paw':(58,80,1.25,.46),'skid':(100,64,1.5,.60)}[kind]; vm=(v0+(v1-v0)*r.random(m)**.8)*power*.95; D=np.repeat(_dirs(m,r,d,50,.42),per,0)+r.normal(0,.020,(m*per,3)); w=np.tile(np.linspace(.22,1,per),m); C,T,_=start(m); u_=np.repeat(T/(frames/24),per)[:,None] if frames else 0; ff=1-.55*u_ if frames else 1.; q=np.repeat(r.uniform(.6,1.35,m),per)*rd*(1.35-.85*w)*r.uniform(.75,1.2,m*per); C1=np.repeat(C,per,0)+r.normal(0,rd*.4,(m*per,3)); V1=D*(np.repeat(vm,per)*w)[:,None]*ff
    ns_=2600 if kind!='step' else 700; u=r.random(ns_); an=math.atan2(d[1],d[0])+(r.random(ns_)-.5)*1.7; el=np.radians(30+26*u+4*np.sin(an*9)); sv=(v0+(v1-v0)*.42)*power*(.30+.75*u)*(.8+.25*np.sin(an*11+1)); xy,T2,_=start(ns_); C2=xy; V2=np.stack([np.cos(an)*np.cos(el),np.sin(an)*np.cos(el),np.sin(el)],1)*sv[:,None]; T2=T2*.5; gz=float(np.asarray(ground(np.array([at[0]]),np.array([at[1]])))[0])
    out.append(liquid('MudSlop',f0,np.r_[C1,C2],np.r_[V1,V2],np.r_[np.repeat(T,per)*.6,T2],np.r_[q,rd*r.uniform(.6,1.05,ns_)],np.r_[np.full(m*per,9.),r.uniform(.16,.60,ns_)],.5,material('MudSlop',_slop),vx,where='Debris',slow=slow,floor=gz-2.,close=1.2,mean=1,secs=1.6+(frames/24),shadow=True))
    C,T,fd=start(nb); L=r.uniform(12,30,nb); v=(v0+(v1-v0)*r.random(nb))*power*1.25; out.append(fly('GrassBits',fol,[(lambda b:(_yaw(b[0],r.random()*6.28),b[1],b[2]*(GREEN[r.integers(4)] if r.random()<.86 else LITTER[2])))(blade(r,l)) for l in L],C,_dirs(nb,r,d,60,.6)*v[:,None]*fd,T,f0,slow,r.uniform(2.6,4.6,nb),760.,r.uniform(5,15,nb),2.5,0.,r,ground,.6))
    C,T,fd=start(nl); L=r.uniform(7,12,nl); v=(v0+(v1-v0)*r.random(nl))*power*1.35; out.append(fly('LeafBits',fol,[(lambda b:(_yaw(b[0],r.random()*6.28),b[1],b[2]*litter[r.integers(len(litter))]))(leaf(r,l)) for l in L],C,_dirs(nl,r,d,62,.8)*v[:,None]*fd,T,f0,slow,r.uniform(3.2,5.,nl),470.,r.uniform(3,9,nl),7.,0.,r,ground,.5))
    if ns: C,T,fd=start(ns); S=r.uniform(3.2,6.5,ns); v=r.uniform(.5,.95,ns)*v1*power*.75; out.append(fly('SodBits',mud,[sod(r,s) for s in S],C,_dirs(ns,r,d,55,.45)*v[:,None]*fd,T,f0,slow,.35,981.,r.uniform(2,7,ns),0.,.25,r,ground,S*.5))
    return out
def burst_leaves(f0,centre,radii,dirn,n=1100,power=1.,slow=1.,seed=5,ground=height,secs=.30,twigs=60,size=(5.,9.5),cols=None):
    r=np.random.default_rng(seed); c=np.array(centre,float); d=nrm(np.array(dirn,float)); cols=cols or GREEN*4+[LITTER[0]]; fol=bpy.data.materials['Foliage']; out=[]
    for name,m,mk,g_,kd,sw in (('BurstLeaves',n,lambda s:leaf(r,s),430.,(2.7,4.6),9.),('BurstTwigs',twigs,lambda s:twig(r,s*2.2),900.,(.8,1.8),0.)):
        q=nrm(r.normal(size=(m,3)))*r.random((m,1))**.45; P=c+q*np.array(radii); side=q-(q@d)[:,None]*d; V0=(d*r.uniform(.15,1.,(m,1))**1.2*640+side*r.uniform(120,420,(m,1))+np.array([0,0,1.])*r.uniform(20,300,(m,1))+r.normal(0,60,(m,3)))*power; T=np.clip((q@d+1)/2,0,1)*0+secs*r.random(m)**1.6; tw=name=='BurstTwigs'; col=[rgb(92,72,48)] if tw else cols
        out.append(fly(name,material('Clod',_clod) if tw else fol,[(lambda b:(_yaw(b[0],r.random()*6.28),b[1],b[2]*col[r.integers(len(col))]))(mk(r.uniform(*size))) for _ in range(m)],P,V0*(.6 if tw else 1),T,f0,slow,r.uniform(*kd,m),g_,r.uniform(3,11,m),sw,0.,r,ground,.6))
    return out
def part_bush(o,name='BushPush'):
    e=bpy.data.objects.get(name) or bpy.data.objects.new(name,None); coll('Debris').objects.link(e) if name not in coll('Debris').objects else 0; g,out,fr=tree('BushPart'); oi=g.nodes.new('GeometryNodeObjectInfo'); oi.transform_space='RELATIVE'; oi.inputs['Object'].default_value=e; pos=g.nodes.new('GeometryNodeInputPosition').outputs[0]; isl=g.nodes.new('GeometryNodeInputMeshIsland').outputs['Island Index']; av=g.nodes.new('GeometryNodeFieldAverage'); av.data_type='FLOAT_VECTOR'; av.domain='POINT'; g.links.new(pos,next(s for s in av.inputs if s.type=='VECTOR' and s.enabled)); g.links.new(isl,av.inputs['Group ID']); ctr=next(s for s in av.outputs if s.type=='VECTOR' and s.enabled); rnd=g.nodes.new('FunctionNodeRandomValue'); rnd.data_type='FLOAT'; g.links.new(isl,rnd.inputs['ID']); rv=next(s for s in rnd.outputs if s.type=='VALUE' and s.enabled)      # every leaf moves as one piece
    sc=g.nodes.new('ShaderNodeSeparateXYZ'); g.links.new(oi.outputs['Scale'],sc.inputs[0]); d=gvec(g,'SUBTRACT',ctr,oi.outputs['Location']); l=gvec(g,'LENGTH',d); far=gmath(g,'MULTIPLY',gmath(g,'EXPONENT',gmath(g,'MULTIPLY',gmath(g,'POWER',gmath(g,'DIVIDE',l,gmath(g,'MAXIMUM',sc.outputs[0],1.)),2.),-1.2)),gmath(g,'MULTIPLY',sc.outputs[0],gmath(g,'ADD',.35,rv))); p=gvec(g,'ADD',pos,gvec(g,'SCALE',gvec(g,'NORMALIZE',d),far)); no=g.nodes.new('ShaderNodeTexNoise'); no.noise_dimensions='4D'; no.inputs['Scale'].default_value=.018; no.inputs['Detail'].default_value=2; g.links.new(ctr,no.inputs['Vector']); g.links.new(gmath(g,'MULTIPLY',fr,.17),no.inputs['W']); p=gvec(g,'ADD',p,gvec(g,'SCALE',gvec(g,'SUBTRACT',no.outputs['Color'],(.5,.5,.5)),sc.outputs[1])); g.links.new(p,out); o.modifiers.new('Part','NODES').node_group=g; e.scale=(.01,.01,1); return e
def trample(path,width=46.,left=.16,ground=height):
    """grass and small plants along the path (list of x,y) are pressed flat; the edges lean outwards"""
    P=np.asarray(path,float); lo,hi=P.min(0)-width*2.2,P.max(0)+width*2.2; n=0
    for o in list(bpy.data.objects):
        if o.type!='MESH' or not o.name.startswith(('Grass_','Shore')) or 'Mud' in o.name: continue
        me=o.data; v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); M=np.array(o.matrix_world); w=v@M[:3,:3].T+M[:3,3]; q=np.nonzero(((w[:,:2]>lo)&(w[:,:2]<hi)).all(1))[0]
        if not len(q): continue
        x=w[q]; best=np.full(len(q),1e9); D=np.zeros((len(q),2))
        for a,b in zip(P[:-1],P[1:]): e=b-a; t=np.clip(((x[:,:2]-a)@e)/max(e@e,1e-6),0,1); d=x[:,:2]-a-t[:,None]*e; l=np.linalg.norm(d,axis=1); k=l<best; best[k]=l[k]; D[k]=d[k]
        wob=width*(1+.28*np.sin(x[:,0]/23.)+.2*np.sin(x[:,1]/17.+x[:,0]/41.)); k=ss(1.35,.75,best/wob); g=ground(x[:,0],x[:,1]); h=np.maximum(x[:,2]-g,0); x[:,2]=g+h*(1-k*(1-left)); x[:,:2]+=D/np.maximum(best,1.)[:,None]*(h*.45*k)[:,None]; w[q]=x; v=(w-M[:3,3])@np.linalg.inv(M[:3,:3]).T; me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.update(); n+=len(q)
    return n
def wet_ground(prints=(),names=('SkidMud_Clean','SkidMud_Clawed'),dark=.62):
    """rain-soaked trail; prints=[(frame,(x,y),heading,size)] : every paw presses its own hole when it lands"""
    for o in [bpy.data.objects.get(n) for n in names]:
        if not o: continue
        me=o.data; m=me.materials[0]
        if m.name!='MudSoaked':                             # the same mud after heavy rain: darker, richer, shiny
            m=bpy.data.materials.get('MudSoaked') or m.copy()
            if m.name!='MudSoaked':
                m.name='MudSoaked'; t=m.node_tree; b=t.nodes['Principled BSDF']; q=b.inputs['Base Color'].links[0].from_socket; h=node(t,'ShaderNodeHueSaturation'); h.inputs['Saturation'].default_value=1.25; h.inputs['Value'].default_value=.52; t.links.new(q,h.inputs['Color']); t.links.new(h.outputs[0],b.inputs['Base Color']); q=b.inputs['Roughness'].links[0].from_socket; t.links.new(calc(t,'MULTIPLY',q,.62),b.inputs['Roughness'])
            me.materials[0]=m
        n=len(me.vertices); v=np.empty(n*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); c=np.empty(n*4,np.float32); a=me.attributes['col'].data; a.foreach_get('color',c); c=c.reshape(-1,4); w=.5+.25*np.sin(v[:,0]/19+np.sin(v[:,1]/13)*1.4)+.25*np.sin(v[:,1]/11+v[:,0]/37); c[:,:3]*=(dark*(1.12-.34*w))[:,None]*[1.04,.97,.90]; a.foreach_set('color',c.ravel()); g=me.attributes.get('glow') or me.attributes.new('glow','FLOAT','POINT'); g.data.foreach_set('value',np.clip(.35+.75*w,0,1).astype(np.float32)); me.update()
        if not len(prints): continue
        if not me.shape_keys: o.shape_key_add(name='Basis')
        for f,p,h,s in prints:
            q=v[:,:2]-np.array(p[:2]); x=(q[:,0]*math.cos(h)+q[:,1]*math.sin(h))/s; y=(-q[:,0]*math.sin(h)+q[:,1]*math.cos(h))/s
            if np.hypot(x,y).min()>1: continue
            pit=ss(1.25,.55,np.hypot(x/6.2,y/7.2)); 
            for tx,ty in ((8.2,-6.6),(11.2,-2.4),(11.2,2.4),(8.2,6.6)): pit=np.maximum(pit,ss(1.3,.5,np.hypot((x-tx)/3.1,(y-ty)/2.5))); pit=np.maximum(pit,.8*ss(1.4,.4,np.hypot((x-tx-4.4)/2.2,(y-ty*1.08)/.8)))
            rim=np.exp(-((np.hypot((x-3)/1.12,y)-14.5)/3.0)**2)*(1+.8*np.clip(-x/10,-.6,1.2))*(1+.35*np.sin(np.arctan2(y,x)*7+f)); dz=(-4.6*pit+1.9*rim*(1-pit))*s; k=o.shape_key_add(name=f'Print{f}'); u=v.copy(); u[:,2]+=dz; k.data.foreach_set('co',u.astype(np.float32).ravel())
            for fr_,z in ((f-1,0.),(f+1,1.)): k.value=z; k.keyframe_insert('value',frame=fr_)
def contacts(arm,bones,f0,f1,low=None,gap=4,setf=None):
    sc=bpy.context.scene; W=[]
    for f in range(f0,f1+1): (setf or sc.frame_set)(f); m=arm.matrix_world; W.append([list(m@arm.pose.bones[b].head) for b in bones])
    W=np.array(W); out=[]
    for j,b in enumerate(bones):
        z=W[:,j,2]-height(W[:,j,0],W[:,j,1]); v=np.r_[0,np.linalg.norm(np.diff(W[:,j,:2],axis=0),axis=1)]; lo=np.percentile(z,10); on=z<lo+(low or (np.percentile(z,90)-lo)*.18); last=-99
        for i in range(1,len(z)):
            if on[i] and not on[i-1] and i-last>=gap: out.append((f0+i,b,tuple(W[i,j]))); last=i
    return sorted(out)
