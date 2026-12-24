"""Small life for any scene of ours: Frog(), Dragonfly(), pollen(). Build them in the open scene, then tell them what to do (units: cm, 24 fps)."""
import bpy,math,numpy as np
from mathutils import Vector as V,Matrix,Quaternion
from env_lib import rgb,mesh,put,coll,nrm,ss,grid,Build,tube
UP=V((0,0,1))
# ---------- materials (they use the scene's own mist) ----------
def material(name,make):
    m=bpy.data.materials.get(name)
    if m: return m
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); s=make(m,t); q=t.nodes.new('ShaderNodeGroup'); q.node_tree=bpy.data.node_groups['Mist']; t.links.new(s,q.inputs[0]); t.links.new(q.outputs[0],o.inputs['Surface']); return m
def node(t,k,**kw):
    n=t.nodes.new(k)
    for a,b in kw.items(): setattr(n,a,b)
    return n
def attr(t,name,out='Fac',kind='GEOMETRY'): return node(t,'ShaderNodeAttribute',attribute_name=name,attribute_type=kind).outputs[out]
def calc(t,op,*a,clamp=False):
    n=node(t,'ShaderNodeMath',operation=op,use_clamp=clamp)
    for i,x in enumerate(a):
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: t.links.new(x,n.inputs[i])
    return n.outputs[0]
def mixs(t,f,a,b):
    n=node(t,'ShaderNodeMixShader')
    if isinstance(f,(int,float)): n.inputs[0].default_value=f
    else: t.links.new(f,n.inputs[0])
    t.links.new(a,n.inputs[1]); t.links.new(b,n.inputs[2]); return n.outputs[0]
def _skin(m,t):
    """damp skin: soft light inside, small warts, uneven shine"""
    c=attr(t,'col','Color'); P=attr(t,'rest','Vector'); b=node(t,'ShaderNodeBsdfPrincipled'); b.subsurface_method='RANDOM_WALK'; b.inputs['Subsurface Weight'].default_value=.22; b.inputs['Subsurface Radius'].default_value=(.55,.60,.22); b.inputs['Subsurface Scale'].default_value=.45; b.inputs['Specular IOR Level'].default_value=.45
    def tex(k,sc,**kw): n=node(t,k,**kw); n.inputs['Scale'].default_value=sc; t.links.new(P,n.inputs['Vector']); return n
    fine=tex('ShaderNodeTexNoise',9.); big=tex('ShaderNodeTexNoise',.9); wart=tex('ShaderNodeTexVoronoi',2.6,feature='SMOOTH_F1'); sp=tex('ShaderNodeTexVoronoi',4.6); wt=calc(t,'MULTIPLY',calc(t,'SUBTRACT',.34,wart.outputs['Distance'],clamp=True),calc(t,'MULTIPLY',attr(t,'back'),calc(t,'MULTIPLY',calc(t,'SUBTRACT',big.outputs[0],.36),5.,clamp=True)))
    def tint(f,a,col): n=node(t,'ShaderNodeMix',data_type='RGBA'); t.links.new(f,n.inputs['Factor']); t.links.new(a,n.inputs['A']); n.inputs['B'].default_value=(*col,1); return n.outputs['Result']
    c=tint(calc(t,'MULTIPLY',calc(t,'MULTIPLY',calc(t,'SUBTRACT',big.outputs[0],.50),3.2,clamp=True),calc(t,'MULTIPLY',attr(t,'back'),.42)),c,rgb(58,104,40)); c=tint(calc(t,'MULTIPLY',calc(t,'MULTIPLY',calc(t,'SUBTRACT',.20,sp.outputs['Distance']),9.,clamp=True),calc(t,'MULTIPLY',attr(t,'back'),.50)),c,rgb(206,210,96)); t.links.new(c,b.inputs['Base Color'])
    t.links.new(calc(t,'ADD',.26,calc(t,'MULTIPLY',fine.outputs[0],.34)),b.inputs['Roughness']); bp=node(t,'ShaderNodeBump'); bp.inputs['Strength'].default_value=.55; bp.inputs['Distance'].default_value=.22; t.links.new(calc(t,'ADD',calc(t,'MULTIPLY',wt,1.5),calc(t,'MULTIPLY',fine.outputs[0],.14)),bp.inputs['Height']); t.links.new(bp.outputs[0],b.inputs['Normal']); return b.outputs[0]
def _eye(m,t):
    b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.25; b.inputs['Specular IOR Level'].default_value=.6; b.inputs['Coat Weight'].default_value=1.; b.inputs['Coat Roughness'].default_value=.02; t.links.new(attr(t,'col','Color'),b.inputs['Base Color']); t.links.new(attr(t,'col','Color'),b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value=.10; return b.outputs[0]
def _wing(m,t):
    """clear film held in dark veins; it only shows where it catches the light"""
    m.surface_render_method='BLENDED'; v=attr(t,'glow'); show=attr(t,'show',kind='OBJECT'); b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.35; t.links.new(attr(t,'col','Color'),b.inputs['Base Color']); clear=node(t,'ShaderNodeBsdfTransparent'); film=node(t,'ShaderNodeBsdfTransparent'); film.inputs[0].default_value=(*rgb(240,246,244),1); gl=node(t,'ShaderNodeBsdfPrincipled'); gl.inputs['Roughness'].default_value=.10; gl.inputs['Base Color'].default_value=(*rgb(206,226,236),1); gl.inputs['Thin Film Thickness'].default_value=420.; gl.inputs['Specular IOR Level'].default_value=1.; lw=node(t,'ShaderNodeLayerWeight'); lw.inputs[0].default_value=.35
    f=mixs(t,calc(t,'ADD',.07,calc(t,'MULTIPLY',lw.outputs['Facing'],.22),clamp=True),film.outputs[0],gl.outputs[0]); f=mixs(t,v,f,b.outputs[0]); return mixs(t,show,clear.outputs[0],f)
def _mote(m,t):
    e=node(t,'ShaderNodeEmission'); t.links.new(attr(t,'col','Color'),e.inputs[0]); e.inputs[1].default_value=1.15; m.surface_render_method='BLENDED'; tr=node(t,'ShaderNodeBsdfTransparent'); lw=node(t,'ShaderNodeLayerWeight'); lw.inputs[0].default_value=.35; return mixs(t,calc(t,'SUBTRACT',.80,calc(t,'POWER',lw.outputs['Facing'],1.3),clamp=True),tr.outputs[0],e.outputs[0])
# ---------- soft shapes ----------
def ell(P,c,r): q=(P-c)/r; k0=np.linalg.norm(q,axis=-1); k1=np.linalg.norm(q/r,axis=-1); return k0*(k0-1)/np.maximum(k1,1e-6)
def cap(P,a,b,ra,rb): a,b=np.asarray(a,float),np.asarray(b,float); d=b-a; h=np.clip(((P-a)@d)/(d@d),0,1); return np.linalg.norm(P-a-h[...,None]*d,axis=-1)-(ra+(rb-ra)*h)
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def ball(c,r,nu=14,nv=20):
    u,v=np.meshgrid(np.linspace(0,math.pi,nu),np.arange(nv)/nv*2*math.pi,indexing='ij'); return np.asarray(c)+np.asarray(r)*np.stack([np.sin(u)*np.cos(v),np.sin(u)*np.sin(v),np.cos(u)],-1).reshape(-1,3),grid(nu,nv,0,True)[:,::-1]
# ---------- frog ----------
J0={'hip':(-2.9,.8,.05),'knee':(-6.5,2.3,0),'ankle':(-10.1,1.5,0),'toe':(-12.2,2.1,0),'foot':(-14.4,2.5,0),'sho':(1.2,1.5,-.4),'elb':(.3,3.1,-.6),'wri':(2.0,3.9,-.6),'hand':(3.2,4.2,-.6)}      # left side, stretched out as in a leap
LEG=(('Thigh','hip','knee'),('Shin','knee','ankle'),('Heel','ankle','toe'),('Foot','toe','foot'),('Arm','sho','elb'),('Fore','elb','wri'),('Hand','wri','hand')); LEN={n:math.dist(J0[a],J0[b]) for n,a,b in LEG}
sgn=lambda p,s:np.array(p,float)*[1,s,1]
def _frame(o,y,z):
    y=V(y).normalized(); z=V(z); z=(z-y*z.dot(y)).normalized(); x=y.cross(z); return Matrix(((x.x,y.x,z.x,o[0]),(x.y,y.y,z.y,o[1]),(x.z,y.z,z.z,o[2]),(0,0,0,1)))
def _frog_mesh(vox=.062):
    import openvdb as vdb
    lo,hi=np.array([-17.2,-6.2,-2.6]),np.array([5.8,6.2,2.9]); n=((hi-lo)/vox).astype(int); X=[lo[i]+np.arange(n[i])*vox for i in range(3)]; Y=X[1][X[1]>=-1.0]; P=np.stack(np.meshgrid(X[0],Y,X[2],indexing='ij'),-1).astype(np.float32); A=lambda k:np.array(J0[k])
    ab=P*[1,1,1]; ab[...,1]=np.abs(P[...,1])                                  # model one half, mirror it
    body=smin(ell(P,(-.7,0,0),(3.2,2.15,1.45)),ell(P,(-2.7,0,.05),(1.7,1.35,1.05)),.8); head=smin(ell(P,(2.4,0,.2),(2.4,2.05,1.12)),ell(P,(4.05,0,.02),(1.15,1.35,.72)),.7); head=smin(head,ell(P,(2.5,0,-.55),(1.75,1.6,.78)),.5); head=smin(head,ell(ab,(2.75,1.2,1.0),(.98,.80,.82)),.35); head=np.maximum(head,-(cap(P,(4.8,0,.08),(1.,0,.0),2.6,2.6)*0+np.maximum(np.abs(P[...,2]-(.02+.05*np.cos(P[...,0]*1.1)))-.035,-(head+.10))) if 0 else head)
    ed=nrm(np.array([.62,.78,.02])); q=ab-np.array([2.95,1.46,1.18]); lid=np.maximum(np.linalg.norm(q,axis=-1)-.87,np.maximum(q@ed-.20,-(q@ed+.75))); top=np.maximum(np.linalg.norm(q,axis=-1)-.86,q@nrm(np.array([.80,.95,-.62]))-.02); head=smin(head,np.minimum(lid,top),.10)       # eyelids: a hood of skin round each eye
    d=smin(body,head,.9); h,k,a,t=A('hip'),A('knee'),A('ankle'),A('toe'); m1=h+(k-h)*.42; m2=k+(a-k)*.34; leg=smin(cap(ab,h,m1,.80,1.02),cap(ab,m1,k,1.02,.52),.25); shin=smin(cap(ab,k,m2,.50,.66),cap(ab,m2,a,.66,.30),.2); d=smin(d,leg,.45); d=smin(d,shin,.18); d=smin(d,cap(ab,a,t,.31,.30),.15)
    for ang,L,w in ((-.62,1.7,.12),(-.30,2.4,.13),(.0,2.9,.13),(.30,2.4,.13),(.62,1.5,.12)): q=t+np.array([-math.cos(ang),math.sin(ang)+.12,0])*L; d=smin(d,cap(ab,t,q,.17,w),.12); d=smin(d,ell(ab,q,(.22,.20,.15)),.08)
    d=smin(d,ell(ab,t+np.array([-1.0,.12,0]),(1.25,.95,.085)),.10); s,e,w=A('sho'),A('elb'),A('wri'); d=smin(d,cap(ab,s,e,.66,.42),.40); d=smin(d,cap(ab,e,w,.44,.26),.12)
    for ang,L in ((-.75,1.05),(-.22,1.35),(.25,1.4),(.75,1.1)): q=w+np.array([math.cos(ang),math.sin(ang)+.1,0])*L; d=smin(d,cap(ab,w,q,.17,.11),.10); d=smin(d,ell(ab,q,(.21,.21,.15)),.07)
    j=np.searchsorted(X[1],Y[0]); D=np.full(tuple(n),1.,np.float32); D[:,j:]=d; my=np.interp(-X[1][:j],Y,np.arange(len(Y))); i0=np.clip(my.astype(int),0,len(Y)-2); f=(my-i0)[None,:,None]; D[:,:j]=d[:,i0]*(1-f)+d[:,i0+1]*f; g=vdb.FloatGrid(1.); g.copyFromArray(np.clip(D,-1,1)); p,q=g.convertToQuads(isovalue=0.); return lo+np.asarray(p,float)*vox,np.asarray(q)
def _weights(v):
    ab=v*[1,1,1]; ab[:,1]=np.abs(v[:,1]); A=lambda k:np.array(J0[k]); L={'Body':np.minimum(ell(v,(-.7,0,0),(3.2,2.15,1.45)),ell(v,(-2.7,0,.05),(1.7,1.35,1.05))),'Head':np.minimum(ell(v,(2.4,0,.2),(2.4,2.05,1.12)),ell(v,(4.05,0,.02),(1.15,1.35,.72)))}
    R={'Thigh':.95,'Shin':.55,'Heel':.3,'Foot':.2,'Arm':.5,'Fore':.33,'Hand':.2}
    for n,a,b in LEG: L[n]=cap(ab,A(a),A(b) if n not in('Foot','Hand') else A(b),R[n],R[n]*(1 if n not in ('Foot','Hand') else 5))
    K=list(L); W=np.exp(-np.stack([L[k] for k in K],1)/.20); W/=W.sum(1,keepdims=True); W[W<.02]=0; W/=W.sum(1,keepdims=True); th=.95*np.exp(-(((v-[2.3,0,-1.0])/[1.7,1.5,.75])**2).sum(1)); th[v[:,2]>-.1]=0; return K,W,th
def frog_data(kind=0):
    if bpy.data.meshes.get(f'Frog_{kind}'): return bpy.data.meshes[f'Frog_{kind}'],bpy.data.meshes[f'FrogEyes_{kind}']
    v,f=_frog_mesh(); r=np.random.default_rng(kind+3); K,W,th=_weights(v); ab=v.copy(); ab[:,1]=np.abs(ab[:,1])
    top,dark,side,belly,gold=((rgb(122,172,52),rgb(52,92,34),rgb(150,180,74),rgb(238,232,190),rgb(214,196,84)),(rgb(150,126,66),rgb(80,60,36),rgb(168,146,88),rgb(236,224,186),rgb(214,176,96)),(rgb(84,146,62),rgb(36,74,38),rgb(120,166,80),rgb(232,232,196),rgb(178,196,92)))[kind]
    lg=ab[:,0]<-3.4; bz=np.where(lg|(ab[:,1]>2.2),.55*np.sin(0),0.); z=v[:,2]; low=ss(-.15,-.75,z); mid=ss(.75,.05,z); C=np.repeat(top[None],len(v),0); C=C*(1-mid[:,None]*.6)+side*mid[:,None]*.6
    sp=np.zeros(len(v))
    for _ in range(46): c=np.array([r.uniform(-11,2.2),r.uniform(0,2.6),r.uniform(.3,1.5)]); q=r.uniform(.22,.52); sp=np.maximum(sp,ss(1.15,.8,np.linalg.norm((v if r.random()<.5 else ab)[:,:2]-c[:2],axis=1)/q)*(z>-.15))
    band=ss(.35,.75,np.sin(ab[:,0]*2.6+ab[:,1]*.8))*lg*(z>-.2)*ss(-12.6,-11.8,ab[:,0]); sp=np.maximum(sp,band*.8); C=C*(1-.75*sp[:,None])+dark*.75*sp[:,None]
    rid=np.exp(-((ab[:,1]-(1.42+.12*np.sin(ab[:,0]*.9)))/.15)**2)*(z>.35)*ss(-3.9,-3.,ab[:,0])*ss(2.0,1.3,ab[:,0]); C=C*(1-.8*rid[:,None])+gold*.8*rid[:,None]; C=C*(1-low[:,None])+belly*low[:,None]
    ty=np.linalg.norm((ab-[1.15,1.75,.35])*[1,.35,1],axis=1); a=ss(.52,.42,ty)*(ab[:,1]>1.2); C=C*(1-.45*a[:,None]); a=np.exp(-((ty-.46)/.07)**2)*(ab[:,1]>1.2); C=C*(1-.6*a[:,None])+dark*.6*a[:,None]
    mz=.02-.045*(ab[:,0]-3.)-.10*ss(2.4,1.3,ab[:,0]); mk=ss(.34,.16,np.abs(z-(.62-.10*(3.2-ab[:,0]))))*ss(.2,1.1,ab[:,0])*ss(4.75,4.2,ab[:,0])*(ab[:,1]>.55); C=C*(1-.72*mk[:,None])+dark*.62*mk[:,None]; e_=np.linalg.norm(ab-[2.95,1.46,1.18],axis=1); rim=ss(.98,.86,e_)*(((ab-[2.95,1.46,1.18])@nrm(np.array([.62,.78,.02])))>.06); C=C*(1-.8*rim[:,None])+gold*.8*rim[:,None]; mo=np.exp(-((z-mz)/.065)**2)*(ab[:,0]>1.5)*(ab[:,0]>1.2); C=C*(1-.82*mo[:,None])+rgb(46,44,26)*.82*mo[:,None]; no=ss(.17,.08,np.linalg.norm(ab-[4.75,.42,.50],axis=1)); C=C*(1-.85*no[:,None]); lip=np.exp(-((z-mz+.24)/.16)**2)*(ab[:,0]>1.9); C=C*(1-.5*lip[:,None])+belly*.5*lip[:,None]
    me=mesh(f'Frog_{kind}',v,f,C*(.94+.12*r.random((len(v),1))),material('FrogSkin',_skin)); me.use_fake_user=True; fattr(me,'rest',v); fattr(me,'back',np.clip((1-low)*ss(-.35,.45,z),0,1))
    me.attributes.new('wthr','FLOAT','POINT').data.foreach_set('value',th.astype(np.float32))
    for i,k in enumerate(K): me.attributes.new('w'+k,'FLOAT','POINT').data.foreach_set('value',W[:,i].astype(np.float32))
    B=Build()
    for s in (1,-1):
        c=np.array([2.95,1.46*s,1.18]); P,F=ball((0,0,0),(.78,.78,.78),90,110); d=nrm(np.array([.66,.74*s,.10])); u=np.cross([0,0,1.],d); u/=np.linalg.norm(u); w=np.cross(d,u); P=P@np.stack([u,w,d]);  x,y,q=P@u/.78,P@w/.78,P@d/.78; an=np.arctan2(y,x); pr=np.hypot(x/.60,y/.36)**1.15-.06*(x*x); fib=.5+.5*np.sin(an*34+3*np.sin(an*7))*np.sin(an*19+1.3); ir=np.hypot(x/.93,y/.93); C=np.where((ir<1)[:,None],(rgb(222,150,36)*(1-.62*ss(.45,1.,ir))[:,None]*(.62+.62*fib[:,None]))+rgb(255,214,96)*.55*np.exp(-((pr-1.12)/.12)**2)[:,None],rgb(60,52,24)); C[(pr<1)&(q>0)]=rgb(8,8,8); C[q<.2]=rgb(70,70,34); B.add(P+c,F,C)
    e=B.mesh(f'FrogEyes_{kind}',material('LifeEye',_eye)); e.use_fake_user=True; return me,e
class Frog:
    """f=Frog((x,y,z),heading); f.sit(1,60); f.jump(60,(x2,y2,z2),water=True) -> returns the frame it lands on"""
    n=0
    def __init__(s,loc,heading=0.,size=1.,kind=0):
        Frog.n+=1; s.p=V(loc); s.h=heading; s.k=size; s.r=np.random.default_rng(Frog.n*7+1); me,ey=frog_data(kind); ar=bpy.data.armatures.new('FrogRig'); s.o=o=bpy.data.objects.new(f'Frog{Frog.n}_Rig',ar); coll('Life').objects.link(o); vl=bpy.context.view_layer; vl.objects.active=o; bpy.ops.object.mode_set(mode='EDIT'); s.rest={}
        def bone(n,a,b,z=(0,0,1)): e=ar.edit_bones.new(n); e.head=a; e.tail=b; e.align_roll(V(z)); s.rest[n]=None
        bone('Body',(-3.5,0,0),(1.2,0,0)); bone('Head',(1.0,0,.1),(4.6,0,.1)); bone('Throat',(2.3,0,-.4),(2.3,0,-1.4),(1,0,0))
        for S,q in ((1,'L'),(-1,'R')):
            bone('Eye'+q,(2.6,1.0*S,.9),(2.95,1.52*S,1.2))
            for n,a,b in LEG: bone(n+q,sgn(J0[a],S),sgn(J0[b],S))
        bpy.ops.object.mode_set(mode='OBJECT'); s.rest={b.name:b.matrix_local.copy() for b in ar.bones}
        for m,nm in ((me,'Skin'),(ey,'Eyes')):
            b=bpy.data.objects.new(f'Frog{Frog.n}_{nm}',m); coll('Life').objects.link(b); b.parent=o; md=b.modifiers.new('Rig','ARMATURE'); md.object=o; md.use_deform_preserve_volume=True; n=len(m.vertices); co=np.empty(n*3,np.float32); m.vertices.foreach_get('co',co); left=co.reshape(-1,3)[:,1]
            if nm=='Eyes':
                for q,ok in (('L',left>0),('R',left<=0)): b.vertex_groups.new(name='Eye'+q).add(np.nonzero(ok)[0].tolist(),1.,'REPLACE')
                continue
            g=lambda a:(lambda x:(m.attributes[a].data.foreach_get('value',x),x)[1])(np.empty(n,np.float32)); th=g('wthr'); T=b.vertex_groups.new(name='Throat'); [T.add([int(i)],float(th[i]),'REPLACE') for i in np.nonzero(th>.02)[0]]
            for k in ['Body','Head']+[l[0] for l in LEG]:
                w=g('w'+k)*(1-th)
                for q,ok in ((('L',left>=0),('R',left<0)) if k not in ('Body','Head') else (('',left==left),)):
                    G=b.vertex_groups.new(name=k+q)
                    for lv in np.unique(np.round(w[ok],2)):
                        if lv>0: G.add(np.nonzero(ok&(np.round(w,2)==lv))[0].tolist(),float(lv),'REPLACE')
        o.rotation_mode='QUATERNION'; o.scale=(size,)*3
        for b in o.pose.bones: b.rotation_mode='QUATERNION'
        s.last={}
    SIT=dict(z=2.15,pitch=.50,head=-.30,knee=(.7,3.1,1.7),ankle=(-2.9,2.5,.42),toe=(-.95,3.35,.22),foot=(1.2,4.1,.14),elb=(1.0,2.95,1.35),wri=(2.2,2.5,.28),hand=(3.3,2.25,.16))
    CROUCH=dict(z=1.55,pitch=.20,head=-.04,knee=(1.3,3.2,1.5),ankle=(-2.6,2.6,.42),toe=(-.95,3.35,.22),foot=(1.2,4.1,.14),elb=(.5,3.1,1.0),wri=(2.0,2.8,.28),hand=(3.1,2.6,.16))
    AIR=dict(z=0.,pitch=0.,head=-.05,knee=(-6.4,2.1,-.3),ankle=(-10.0,1.4,-.4),toe=(-12.1,1.9,-.4),foot=(-14.2,2.2,-.5),elb=(-.3,2.7,-.9),wri=(-1.9,2.5,-1.2),hand=(-3.0,2.5,-1.3))
    LAND=dict(z=0.,pitch=0.,head=.05,knee=(-4.9,3.5,-.4),ankle=(-6.6,1.2,-1.2),toe=(-8.4,2.2,-1.3),foot=(-10.2,2.9,-1.3),elb=(2.4,2.7,-1.3),wri=(3.9,2.6,-1.9),hand=(5.0,2.7,-2.1))
    def pose(s,f,P,loc,rot,puff=0.,blink=0.,squash=0.):
        o=s.o; o.location=loc; o.rotation_quaternion=rot
        if s.last.get('q') is not None and s.last['q'].dot(rot)<0: o.rotation_quaternion=-rot
        s.last['q']=o.rotation_quaternion.copy(); o.keyframe_insert('location',frame=f); o.keyframe_insert('rotation_quaternion',frame=f); B=Matrix.Translation((0,0,P['z']))@Matrix.Rotation(-P['pitch'],4,'Y'); br=1+.018*math.sin(f*.55); M={'Body':B@s.rest['Body']@Matrix.Diagonal((br,1,br-squash,1))}; H=B@Matrix.Translation((1.0,0,.1))@Matrix.Rotation(-P['head'],4,'Y')@Matrix.Translation((-1.0,0,-.1)); M['Head']=H@s.rest['Head']; M['Throat']=H@s.rest['Throat']@Matrix.Diagonal((1+.30*puff,1+.85*puff,1+.35*puff,1))
        for S,q in ((1,'L'),(-1,'R')):
            M['Eye'+q]=H@Matrix.Translation(V((-.12,-.50*S,-.52))*blink)@s.rest['Eye'+q]
            for ch,st in ((LEG[:4],'hip'),(LEG[4:],'sho')):
                a=B@V(sgn(J0[st],S))
                for n,_,b in ch: d=V(sgn(P[b],S))-a; d.normalize(); M[n+q]=_frame(a,d,(0,0,1) if n[:4]!='Fore' else (.6,0,1)); a=a+d*LEN[n]
        for n,m in M.items():
            b=o.pose.bones[n]; l,r,c=(s.rest[n].inverted()@m).decompose(); w=s.last.get(n)
            if w is not None and w.dot(r)<0: r=-r
            s.last[n]=r; b.location,b.rotation_quaternion,b.scale=l,r,c
            for k in ('location','rotation_quaternion','scale'): b.keyframe_insert(k,frame=f)
    rot=property(lambda s:Quaternion((0,0,1),s.h))
    def sit(s,f0,f1,croak=()):
        bl=set(); f=f0+int(s.r.integers(8,40))
        while f<f1: bl|={f:.6,f+1:1.,f+2:1.,f+3:.5}.items(); f+=int(s.r.integers(40,95))
        bl=dict(bl)
        for f in range(f0,f1+1):
            p=.16+.16*math.sin(f*.95)*max(0,math.sin(f*.11))
            for c in croak: x=f-c; p=max(p,(1.9*math.sin(min(x/3,1)*math.pi/2)*(1-ss(6,11,x))) if 0<=x<11 else 0)
            s.pose(f,s.SIT,s.p,s.rot,puff=float(p),blink=bl.get(f,0))
    def jump(s,f,to,arc=None,water=False,turn=None):
        """crouch, push off, fly along an arc, land. water=True: dives in"""
        to=V(to); d=to-s.p; h1=math.atan2(d.y,d.x); dh=(h1-s.h+math.pi)%(2*math.pi)-math.pi; h0=s.h; L=lambda A,B,t:{k:(lambda x:x if x.ndim else float(x))(np.asarray(np.asarray(A[k],float)*(1-float(t))+np.asarray(B[k],float)*float(t))) for k in A}; D=math.hypot(d.x,d.y); H=arc or max(9,.30*D); up=math.sqrt(2*981*H); g=981; T=(up+math.sqrt(max(up*up-2*g*d.z,0)))/g; N=max(6,round(T*24)); T=N/24; vz=(d.z+.5*g*T*T)/T
        for i in range(6): t=ss(0,4,i); s.h=h0+dh*float(ss(0,5,i)); s.pose(f+i,L(s.SIT,s.CROUCH,t),s.p,s.rot,squash=.05*t,blink=0)
        s.h=h1; z0=1.9*s.k; f+=6
        for i in range(N+1):
            t=i/24; q=s.p+V((d.x*t/T,d.y*t/T,vz*t-.5*g*t*t)); w=V((D/T,0,vz-g*t)); pit=math.atan2(w.z,w.x)*(1 if water else .8); a=ss(-.8,2.2,i); b=ss(N*.55,N-1,i)*(0 if water else 1); P=L(L(s.CROUCH,s.AIR,a),s.LAND,b); P['z']=s.CROUCH['z']*(1-a); s.pose(f+i,P,q+V((0,0,z0*a*(1-(b if not water else 0)*.4))),s.rot@Quaternion((0,1,0),-pit*a),squash=-.03*a)
            if water and q.z+z0*a<-6 and i>N*.5: break
        f+=i; s.p=to
        if water:
            for h,k in ((False,f+3),(True,f+4)):
                for c in s.o.children: c.hide_render=h; c.keyframe_insert('hide_render',frame=k)
            for j in range(1,4): s.pose(f+j,P,q+V((d.x/D*j*3,d.y/D*j*3,-j*5)),s.rot@Quaternion((0,1,0),-pit))
            return round(f-N*.0)-1
        e=s.rot@Quaternion((0,1,0),-pit)
        for j in range(1,8): t=float(ss(0,4,j)); c=math.sin(j/7*math.pi); P1=L(s.LAND,s.SIT,t); P1['z']=P1['z']-.45*c; s.pose(f+j,P1,s.p+V((0,0,z0*.6*(1-t))),e.slerp(s.rot,t),squash=.10*c)
        return f+1
# ---------- dragonfly ----------
def _wing_mesh(name,L,W,back,tint):
    """outline, main veins running out from the root, and a net of small cells between them"""
    r=np.random.default_rng(7+back); nu,nv=230,70; u=np.linspace(0,1,nu)[:,None]; v=np.linspace(0,1,nv)[None]; w=W*(np.sin(np.pi*np.clip(u*.93+.05,0,1)**(.62 if back else .85))**.62)*(1 if back else .92); lead=.10*L*np.sin(np.pi*u)*.35; X=lead-w*v+.04*L; Y=L*u*np.ones_like(v); Z=.045*np.sin(v*22)*np.sin(np.pi*u)-.10*u**2+.05*np.sin(u*9); P=np.stack([X,Y],-1).reshape(-1,2); V_=(v*np.ones_like(u)).ravel(); U_=(u*np.ones_like(v)).ravel()
    n=330; su,sv=r.random(n)**.85,r.random(n); si=np.minimum((su*(nu-1)).astype(int),nu-1); S=np.stack([np.interp(su,u[:,0],lead[:,0])-w[si,0]*sv+.04*L,L*su],1); D=np.sort(np.stack([np.hypot(P[:,0]-a,(P[:,1]-b)*.8) for a,b in S],1),1)[:,:2]; net=ss(.030,.008,(D[:,1]-D[:,0])*.5)*.62; lv=net
    ww=np.repeat(w[:,0],nv)
    for c0,c1,q in ((.015,.012,.045),(.10,.055,.032),(.22,.20,.026),(.36,.42,.024),(.50,.66,.022),(.64,.90,.020),(.985,.985,.026)): c=c0+(c1-c0)*U_**.8; lv=np.maximum(lv,ss(1.5,.5,np.abs(V_-c)*ww/q))
    lv=np.maximum(lv,ss(1.5,.5,(1-U_)*L/.03)); st=(np.abs(U_-.86)<.035)*(V_<.055+.02); C=rgb(48,34,24)*np.ones((len(P),1)); C[st>0]=rgb(120,44,20); am=.42*ss(.16,.0,U_)*(tint[2]<.75); a=np.maximum(np.clip(lv*.92,0,1),st*1.); C=np.where((am>a)[:,None],rgb(226,150,40),C); a=np.maximum(a,am); return mesh(name,np.c_[P,Z.ravel()],grid(nu,nv),C,material('Wing',_wing),glow=a)
def dragonfly_data(kind=0):
    n=f'Dragonfly_{kind}'
    if bpy.data.meshes.get(n): return [bpy.data.meshes[k] for k in (n,n+'_F',n+'_B')]
    a,b,e,tint=((rgb(40,150,190),rgb(22,40,48),rgb(70,190,170),rgb(214,238,246)),(rgb(214,70,42),rgb(66,24,18),rgb(150,40,30),rgb(255,232,190)))[kind]; B=Build(); B.add(*ball((0,0,0),(1.05,.62,.70)),a*.75); P,F=ball((.15,0,.25),(.8,.42,.55)); B.add(P,F,b)
    for s in (1,-1): P,F=ball((1.30,.33*s,.10),(.50,.45,.50),40,48); C=e*(.40+.95*np.clip((P[:,2:3]+.05)/.5,0,1))*(.86+.14*np.sign(np.sin(P[:,0:1]*60)*np.sin(P[:,2:3]*60))); B.add(P,F,C); P,F=tube(np.array([[.3,.35*s,-.4],[.9,.7*s,-.9],[1.2,.55*s,-1.35]]),[.05,.045,.03],6); B.add(P,F,b); P,F=tube(np.array([[0,.35*s,-.45],[-.1,.95*s,-.9],[.2,.95*s,-1.4]]),[.05,.045,.03],6); B.add(P,F,b); P,F=tube(np.array([[-.3,.35*s,-.4],[-1.0,.9*s,-.85],[-1.2,.8*s,-1.4]]),[.05,.045,.03],6); B.add(P,F,b)
    r=np.random.default_rng(3)
    for s in (1,-1):
        for x0 in (-.35,.20): P,F=tube(np.array([[x0+.25,.40*s,.55],[x0+.05,.62*s,.10],[x0-.15,.52*s,-.38]]),[.05,.10,.05],6); B.add(P*[1,1.01,1],F,rgb(226,206,96) if kind==0 else rgb(236,176,70))
    for _ in range(260): q=nrm(r.normal(size=3)); c=q*[1.05,.62,.70]; t_=c+(q+r.normal(0,.25,3))*r.uniform(.10,.24); e=nrm(np.cross(q,[.3,.2,.9]))*.012; B.add(np.array([c-e,c+e,t_,t_]),np.array([[0,1,2,3]]),b*.6+rgb(200,170,120)*.4)
    P,F=ball((1.42,0,-.10),(.32,.30,.30)); B.add(P,F,a*1.1); x=np.linspace(0,6.6,90); R=.34-.10*np.exp(-((x-1.2)/.8)**2)+.05*np.sin(x*2*math.pi/.82)**8-.018*x; R[-6:]*=np.linspace(1,.25,6); P,F=tube(np.stack([-.7-x,0*x,.08-.018*x**1.6+.10*np.sin(x*.5)],1),R,14); sg=(x%.82)/.82; q=np.repeat(((sg>.80)|(sg<.06)),14)[:,None]; tp=np.repeat(x>5.0,14)[:,None]; C=np.where(q,b,np.where(tp,a*1.25,a)); B.add(P,F,C)
    out=[B.mesh(n,material('LifeShell',_eye2)),_wing_mesh(n+'_F',6.5,1.5,False,tint),_wing_mesh(n+'_B',6.1,2.0,True,tint)]
    for m in out: m.use_fake_user=True
    return out
def _eye2(m,t):
    b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.24; b.inputs['Specular IOR Level'].default_value=.7; t.links.new(attr(t,'col','Color'),b.inputs['Base Color']); b.inputs['Emission Strength'].default_value=.12; t.links.new(attr(t,'col','Color'),b.inputs['Emission Color']); return b.outputs[0]
class Dragonfly:
    """d=Dragonfly(size); d.fly([(frame,(x,y,z)),...],perch=[(f0,f1)]): hovers at each point, darts to the next; wings rest while perched"""
    n=0
    def __init__(s,size=1.,kind=0):
        Dragonfly.n+=1; s.r=np.random.default_rng(Dragonfly.n+50); b,f,k=dragonfly_data(kind); s.o=o=bpy.data.objects.new(f'Dragonfly{Dragonfly.n}',b); coll('Life').objects.link(o); o.rotation_mode='QUATERNION'; o.scale=(size,)*3; s.w=[]
        for i,(m,x) in enumerate(((f,.42),(k,-.28))):
            for S in (1,-1):
                for g in range(3):                                                  # two faint copies make the beating wings shimmer
                    w=bpy.data.objects.new(f'{o.name}_Wing',m); coll('Life').objects.link(w); w.parent=o; w.location=(x,.22*S,.42); w.scale=(1,S,1); w['show']=1.; w.visible_shadow=g==0; w.location.z+=.012*g; s.w.append((w,i,S,g))
    def fly(s,pts,perch=(),face=None,dart=9):
        F0,F1=pts[0][0],pts[-1][0]; ph=s.r.uniform(0,6.28,6); K=[(f,V(p)) for f,p in pts]; pos=[]
        rest=lambda f:max([float(ss(a-2,a+3,f)*ss(b+1,b-2,f)) for a,b in perch] or [0.])
        for f in range(F0,F1+1):
            i=max(j for j,(k,_) in enumerate(K) if k<=f); p=K[i][1].copy()
            if i+1<len(K):
                n=min(dart,K[i+1][0]-K[i][0]); t=float(ss(K[i+1][0]-n,K[i+1][0],f)); p=p.lerp(K[i+1][1],t)+V((0,0,math.sin(t*math.pi)*4))
            t=f/24; q=1-rest(f); pos.append(p+V((.9*math.sin(t*5.1+ph[0])+.5*math.sin(t*11+ph[1]),.9*math.sin(t*4.3+ph[2])+.4*math.sin(t*9.7+ph[3]),.7*math.sin(t*6.3+ph[4])+.35*math.sin(t*13+ph[5])))*q)
        pos=np.array(pos); ve=np.gradient(pos,axis=0) if len(pos)>1 else pos*0; ac=np.gradient(ve,axis=0); sp=np.linalg.norm(ve[:,:2],axis=1); hd=np.zeros(len(pos)); h=face if face is not None else math.atan2(*(np.array(K[min(1,len(K)-1)][1])-np.array(K[0][1]))[1::-1])
        for i in range(len(pos)):
            if sp[i]>1.2: t=math.atan2(ve[i,1],ve[i,0]); h+=((t-h+math.pi)%(2*math.pi)-math.pi)*min(.55,sp[i]*.12)
            hd[i]=h
        last=None
        for i,f in enumerate(range(F0,F1+1)):
            c,sn=math.cos(hd[i]),math.sin(hd[i]); fw=ac[i,0]*c+ac[i,1]*sn; sd=-ac[i,0]*sn+ac[i,1]*c; q=Quaternion((0,0,1),hd[i])@Quaternion((0,1,0),float(np.clip(fw*.09,-.5,.5))-.10)@Quaternion((1,0,0),float(np.clip(-sd*.12,-.6,.6)))
            if last is not None and last.dot(q)<0: q=-q
            last=q; s.o.location=pos[i]; s.o.rotation_quaternion=q; s.o.keyframe_insert('location',frame=f); s.o.keyframe_insert('rotation_quaternion',frame=f); k=rest(f)
            for w,b,S,g in s.w:
                a=math.radians(38)*math.sin(f*2.4+b*2.2+g*1.05); still=.10-.05*b+.03*math.sin(f*.21); a=a*(1-k)+still*k; w.rotation_euler=(a*S,(.18*math.cos(f*2.4+g))*(1-k),(-.10 if b==0 else .16)*S*(1 if k<.5 else 1)); w['show']=(.62 if g==0 else .17)*(1-k)+(1. if g==0 else 0.)*k; w.keyframe_insert('rotation_euler',frame=f); w.keyframe_insert('["show"]',frame=f)
                if g: w.hide_render=k>.6; w.keyframe_insert('hide_render',frame=f)
# ---------- floating pollen ----------
def gmath(g,op,*a):
    n=g.nodes.new('ShaderNodeMath'); n.operation=op
    for i,x in enumerate(a):
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: g.links.new(x,n.inputs[i])
    return n.outputs[0]
def gvec(g,op,*a):
    n=g.nodes.new('ShaderNodeVectorMath'); n.operation=op
    for i,x in enumerate(a):
        k=n.inputs['Scale'] if (op=='SCALE' and i==1) else n.inputs[i]
        if isinstance(x,(int,float)): k.default_value=x
        elif isinstance(x,tuple): k.default_value=x
        else: g.links.new(x,k)
    return n.outputs['Value'] if op in ('DOT_PRODUCT','LENGTH') else n.outputs['Vector']
def named(g,name,kind='FLOAT_VECTOR'): n=g.nodes.new('GeometryNodeInputNamedAttribute'); n.data_type=kind; n.inputs['Name'].default_value=name; return n.outputs['Attribute']
def tree(name):
    g=bpy.data.node_groups.new(name,'GeometryNodeTree'); g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); g.is_modifier=True; i,o=g.nodes.new('NodeGroupInput'),g.nodes.new('NodeGroupOutput'); sp=g.nodes.new('GeometryNodeSetPosition'); g.links.new(i.outputs[0],sp.inputs['Geometry']); g.links.new(sp.outputs[0],o.inputs[0]); fr=g.nodes.new('GeometryNodeInputSceneTime').outputs['Frame']; return g,sp.inputs['Position'],fr
def lens(g,p,size,far=75.):
    """1 where a drop is far enough from the camera, 0 where it would fill the picture"""
    o=g.nodes.new('GeometryNodeObjectInfo'); o.transform_space='RELATIVE'; g.links.new(g.nodes.new('GeometryNodeInputActiveCamera').outputs[0],o.inputs['Object']); return gmath(g,'GREATER_THAN',gvec(g,'LENGTH',gvec(g,'SUBTRACT',p,o.outputs['Location'])),gmath(g,'MULTIPLY',size,far))
def fattr(me,name,x):
    x=np.asarray(x,np.float32); a=me.attributes.new(name,'FLOAT_VECTOR' if x.ndim==2 else 'FLOAT','POINT'); a.data.foreach_set('vector' if x.ndim==2 else 'value',x.ravel())
_SEED=ball((0,0,0),(.055,.055,.17),6,6)
def pollen(lo,hi,n=700,seed=1,wind=(7.,2.5,.6),size=(.10,.30),fluff=26,name='Pollen'):
    """motes drifting through the box lo..hi for ever (they wrap round), with a few feathery seeds between them"""
    r=np.random.default_rng(seed); lo,hi=np.array(lo,float),np.array(hi,float); L=hi-lo; O=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float); f=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]); B,F=ball((0,0,0),(1,1,1),5,8); V_,F_,C_,Q,H,c0=[],[],[],[],[],0
    for i in range(n+fluff):
        c=lo+r.random(3)*L
        if i<n: s=size[0]+(size[1]-size[0])*r.random()**2.2; q=B*s; fc=F; co=np.repeat((rgb(255,236,170) if r.random()<.6 else rgb(255,250,226))[None],len(q),0)
        else:                                                                        # a seed hanging under a little umbrella of hairs
            s=r.uniform(1.7,2.6); R=Quaternion(V(r.normal(size=3)),r.uniform(0,.5)).to_matrix(); q=[np.array([[-.03,0,-1.1],[.03,0,-1.1],[0,.03,0],[0,.03,0]]),]; fc=[np.array([[0,1,2,3]])]
            q+=[_SEED[0]+[0,0,-1.25]]; fc+=[_SEED[1]+4]
            for a in np.arange(30)/30*6.283+r.uniform(-.08,.08,30):
                d=np.array([math.cos(a),math.sin(a),0]); e=np.array([-d[1],d[0],0]); t=d*r.uniform(.70,1.)+[0,0,r.uniform(.20,.62)]; k=sum(map(len,q)); q.append(np.stack([-e*.016,e*.016,t+e*.008,t-e*.008])); fc.append([[k,k+1,k+2,k+3]])
                for h_ in (.35,.5,.62,.74,.86,.95): g_=t*h_; o_=(e*r.choice([-1,1])+d*.6+[0,0,.35])*.17; k=sum(map(len,q)); q.append(np.stack([g_-[0,0,.012],g_+[0,0,.012],g_+o_,g_+o_])); fc.append([[k,k+1,k+2,k+3]])
            q=np.concatenate(q)@np.array(R).T*s; co=np.repeat(rgb(255,252,240)[None],len(q),0); co[4:4+len(_SEED[0])]=rgb(120,84,46); fc=np.concatenate([np.asarray(x) for x in fc])
        V_.append(q); fc=np.asarray(fc); F_.append((fc if fc.shape[1]==4 else np.c_[fc,fc[:,2]][:,:3])+c0); C_.append(co); Q.append(np.repeat(c[None],len(q),0)); H.append(np.full(len(q),r.random())); c0+=len(q)
    me=mesh(name,np.concatenate(V_),F_,np.concatenate(C_),material('Mote',_mote)); fattr(me,'ctr',np.concatenate(Q)); fattr(me,'ph',np.concatenate(H)); o=put(me,'Life',name=name); o.visible_shadow=False; g,out,fr=tree(name); t=gmath(g,'DIVIDE',fr,24.); c=named(g,'ctr'); ph=named(g,'ph','FLOAT')
    sp=gmath(g,'ADD',.55,gmath(g,'MULTIPLY',ph,.9)); d=gvec(g,'SCALE',tuple(wind),gmath(g,'MULTIPLY',t,sp)); no=g.nodes.new('ShaderNodeTexNoise'); no.noise_dimensions='4D'; no.inputs['Scale'].default_value=.012; no.inputs['Detail'].default_value=1.5; g.links.new(gvec(g,'ADD',c,gvec(g,'SCALE',(900.,400.,0.),ph)),no.inputs['Vector']); g.links.new(gmath(g,'MULTIPLY',t,.16),no.inputs['W']); wob=gvec(g,'SCALE',gvec(g,'SUBTRACT',no.outputs['Color'],(.5,.5,.5)),90.)
    p=gvec(g,'WRAP',gvec(g,'ADD',gvec(g,'ADD',c,d),wob),tuple(hi),tuple(lo)); pos=g.nodes.new('GeometryNodeInputPosition').outputs[0]; g.links.new(gvec(g,'ADD',p,pos),out); md=o.modifiers.new('Drift','NODES'); md.node_group=g; return o
