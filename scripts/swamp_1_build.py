"""blender -b tiger.blend --python swamp_1_build.py -- <out.blend>      units: cm. Water at z=0, pond y<0, bank y>0."""
import bpy,sys,math,numpy as np
from mathutils import Matrix
OUT=sys.argv[-1]; rng=np.random.default_rng(11); sc=bpy.context.scene
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
lin=lambda c:np.where(np.asarray(c)<=.04045,np.asarray(c)/12.92,((np.asarray(c)+.055)/1.055)**2.4)
rgb=lambda *c:lin(np.array(c)/255.)
FOG=rgb(210,227,217)
# ---------- materials ----------
g=bpy.data.node_groups.new('Mist','ShaderNodeTree'); g.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); g.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader')
N=g.nodes.new; L=g.links.new; gi,go,cd,em,mx=N('NodeGroupInput'),N('NodeGroupOutput'),N('ShaderNodeCameraData'),N('ShaderNodeEmission'),N('ShaderNodeMixShader')
def math_(op,a,b=None,c=None):
    n=N('ShaderNodeMath'); n.operation=op
    for i,x in enumerate((a,b,c)):
        if x is None: continue
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: L(x,n.inputs[i])
    return n.outputs[0]
geo=N('ShaderNodeNewGeometry'); sx=N('ShaderNodeSeparateXYZ'); L(geo.outputs['Position'],sx.inputs[0])
d=math_('MAXIMUM',math_('SUBTRACT',cd.outputs['View Distance'],820.),0.)
low=math_('ADD',1.,math_('MULTIPLY',1.1,math_('EXPONENT',math_('DIVIDE',math_('MAXIMUM',sx.outputs[2],0.),-260.))))   # mist hugs the ground
f=math_('SUBTRACT',1.,math_('EXPONENT',math_('MULTIPLY',math_('DIVIDE',d,-3000.),low))); f=math_('MINIMUM',f,.97)
em.inputs[0].default_value=(*FOG,1); L(f,mx.inputs[0]); L(gi.outputs[0],mx.inputs[1]); L(em.outputs[0],mx.inputs[2]); L(mx.outputs[0],go.inputs[0])
def add_mist(m):
    t=m.node_tree; o=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'); src=o.inputs['Surface'].links[0].from_socket; q=t.nodes.new('ShaderNodeGroup'); q.node_tree=g; t.links.new(src,q.inputs[0]); t.links.new(q.outputs[0],o.inputs['Surface'])
for m in list(bpy.data.materials):
    if m.node_tree and m.users: add_mist(m)
def mat(name,attr=True,col=(.1,.1,.1),rough=1.,spec=.05,trans=0):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec; b.inputs['Base Color'].default_value=(*col,1)
    if attr:
        a=m.node_tree.nodes.new('ShaderNodeAttribute'); a.attribute_name='col'; m.node_tree.links.new(a.outputs['Color'],b.inputs['Base Color'])
        ge=m.node_tree.nodes.new('ShaderNodeNewGeometry'); mm=m.node_tree.nodes.new('ShaderNodeMath'); mm.operation='MULTIPLY_ADD'; mm.inputs[1].default_value=-2; mm.inputs[2].default_value=1; vs=m.node_tree.nodes.new('ShaderNodeVectorMath'); vs.operation='SCALE'
        m.node_tree.links.new(ge.outputs['Backfacing'],mm.inputs[0]); m.node_tree.links.new(ge.outputs['Normal'],vs.inputs[0]); m.node_tree.links.new(mm.outputs[0],vs.inputs['Scale']); m.node_tree.links.new(vs.outputs[0],b.inputs['Normal'])
    return m
def mesh(name,V,F,col,m,Nn=None,link=True,sway=None):
    V=np.asarray(V,np.float32); F=np.asarray(F,np.int32); me=bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); k=F.shape[1]
    me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,k,dtype=np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); me.update(calc_edges=True)
    c=np.ones((len(V),4),np.float32); c[:,:3]=col; a=me.color_attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',c.ravel())
    if Nn is not None: me.normals_split_custom_set_from_vertices(np.asarray(Nn,np.float32))
    if sway is not None: a=me.attributes.new('sway','FLOAT','POINT'); a.data.foreach_set('value',np.asarray(sway,np.float32))
    me.materials.append(m); o=bpy.data.objects.new(name,me)
    if link: sc.collection.objects.link(o)
    return o
veg=mat('Foliage'); blade=mat('Grass'); bark=mat('Bark'); soil=mat('Soil'); pad=mat('LilyPad',rough=.6,spec=.2)
for m in (veg,blade,bark,soil,pad): add_mist(m)
for m,amp in ((blade,9.),(veg,5.)):                         # wind: tips drift with a slow travelling noise
    t=m.node_tree; Q=t.nodes.new; at=Q('ShaderNodeAttribute'); at.attribute_name='sway'; ge=Q('ShaderNodeNewGeometry'); no=Q('ShaderNodeTexNoise'); no.noise_dimensions='4D'; no.name='Wind'; no.inputs['Scale'].default_value=.011; no.inputs['Detail'].default_value=1.5
    sb=Q('ShaderNodeVectorMath'); sb.operation='SUBTRACT'; sb.inputs[1].default_value=(.42,.5,.5); sc_=Q('ShaderNodeVectorMath'); sc_.operation='SCALE'; mu=Q('ShaderNodeMath'); mu.operation='MULTIPLY'; mu.inputs[1].default_value=amp*3; fl=Q('ShaderNodeVectorMath'); fl.operation='MULTIPLY'; fl.inputs[1].default_value=(1,.7,.12)
    t.links.new(ge.outputs['Position'],no.inputs['Vector']); t.links.new(no.outputs['Color'],sb.inputs[0]); t.links.new(at.outputs['Fac'],mu.inputs[0]); t.links.new(sb.outputs[0],sc_.inputs[0]); t.links.new(mu.outputs[0],sc_.inputs['Scale']); t.links.new(sc_.outputs[0],fl.inputs[0]); t.links.new(fl.outputs[0],next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').inputs['Displacement']); m.displacement_method='DISPLACEMENT'
# ---------- ground ----------
shore=lambda x:22*np.sin(x/210.)+14*np.sin(x/83.+1.3)+9*np.sin(x/37.)
def height(x,y):
    e=y-shore(x); h=-45+53*ss(-70,28,e); h+=5*np.sin(x/140.)*np.sin(y/170.)*ss(150,400,e)
    far=ss(760,860,y+.12*x)*(1-ss(1250,1400,y+.12*x))*(1-ss(150,700,x)); h=h*(1-far)-30*far        # second pond, back left
    return h+26*ss(1500,3500,y)
gx,gy=np.meshgrid(np.linspace(-5200,5200,360),np.r_[np.linspace(-1500,-100,30),np.linspace(-90,150,60),np.linspace(160,1500,110),np.linspace(1550,7000,60)],indexing='ij')
h=height(gx,gy); V=np.stack([gx,gy,h],-1).reshape(-1,3); nx,ny=gx.shape; i=(np.arange(nx-1)[:,None]*ny+np.arange(ny-1)).ravel(); F=np.stack([i,i+ny,i+ny+1,i+1],1)
n=rng.random(len(V))[:,None]; col=rgb(38,44,26)*(1-n)+rgb(74,88,40)*n; mud=(1-ss(2,9,V[:,2]))[:,None]; col=col*(1-mud)+rgb(34,28,20)*mud
mesh('Ground',V,F,col,soil)
# ---------- water ----------
wm=bpy.data.materials.new('Water'); wm.use_nodes=True; t=wm.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(*rgb(62,72,84),1); b.inputs['Roughness'].default_value=.09; b.inputs['Specular IOR Level'].default_value=.6
tc=t.nodes.new('ShaderNodeNewGeometry'); mp=t.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(.0045,.017,.01); no=t.nodes.new('ShaderNodeTexNoise'); no.noise_dimensions='4D'; no.name='Ripple'; no.inputs['Scale'].default_value=1; no.inputs['Detail'].default_value=4
bu=t.nodes.new('ShaderNodeBump'); bu.inputs['Strength'].default_value=.35; bu.inputs['Distance'].default_value=9; t.links.new(tc.outputs['Position'],mp.inputs['Vector']); t.links.new(mp.outputs[0],no.inputs['Vector']); t.links.new(no.outputs[0],bu.inputs['Height']); t.links.new(bu.outputs[0],b.inputs['Normal']); add_mist(wm)
mesh('Water',[[-6000,-1600,0],[6000,-1600,0],[6000,2500,0],[-6000,2500,0]],[[0,1,2,3]],(0,0,0),wm)
# ---------- grass ----------
def grass(name,P,H,W_,c0,c1,lean=.45,per=1):
    n=len(P); a=rng.random(n)*2*math.pi; d=np.stack([np.cos(a),np.sin(a),0*a],1); s=np.stack([-np.sin(a),np.cos(a),0*a],1); H=H*rng.uniform(.6,1.25,n); l=(H*lean*rng.uniform(.2,1.4,n))[:,None]; w=(W_*rng.uniform(.6,1.4,n))[:,None]; up=np.array([0,0,1.])
    p0=P; p1=P+up*(H*.55)[:,None]+d*l*.3; p2=P+up*H[:,None]+d*l
    V=np.stack([p0-s*w*.5,p0+s*w*.5,p1-s*w*.42,p1+s*w*.42,p2],1).reshape(-1,3); o=np.arange(n)[:,None]*5; F=(o[:,None]+np.array([[0,1,3],[0,3,2],[2,3,4]])).reshape(-1,3)
    m=rng.random((n,1))**1.3; tip=c0*(1-m)+c1*m; root=tip*.28; C=np.stack([root,root,tip*.8,tip*.8,tip*1.15],1).reshape(-1,3); Nn=nrm(np.repeat(up+d*.35,5,0)); return mesh(name,V,F,C,blade,Nn,sway=(np.array([0,0,.35,.35,1.])[None]*np.minimum(H/45,1.6)[:,None]).ravel())
def clumps(n,x0,x1,y0,y1,k,r,keep=lambda x,y:True):
    x,y=rng.uniform(x0,x1,n),y0+(y1-y0)*rng.random(n)**1.4; q=keep(x,y)&(height(x,y)>-7); x,y=x[q],y[q]; X=np.repeat(x,k)+rng.normal(0,r,len(x)*k); Y=np.repeat(y,k)+rng.normal(0,r,len(x)*k); return np.stack([X,Y,height(X,Y)-1],1)
patch=lambda x,y:np.sin(x/95.+np.sin(y/70.))*np.sin(y/60.+x/300.)
lt,md,dk=rgb(146,158,78),rgb(88,112,50),rgb(46,64,34)
P=clumps(5200,-2600,2600,-30,75,15,8,lambda x,y:patch(x,y)>-.55); H=np.where(P[:,1]>18,26,40)*(1+.35*patch(P[:,0],P[:,1])); grass('Grass_Shore',P,H,2.4,md,lt)
P=clumps(8500,-3000,3000,60,620,15,12); grass('Grass_Bank',P,23+20*ss(170,380,P[:,1])*(1-.6*np.exp(-((P[:,0]-40)/110)**2))+9*patch(P[:,0],P[:,1]),2.9,md,lt)
P=clumps(6500,-4200,4200,600,3200,9,26); grass('Grass_Far',P,np.full(len(P),62.),7.5,dk,md)
for nm,cx,cy,r,k in (('FG_Right',330,-560,75,1500),('FG_Left',-520,-470,60,700)):      # dark tufts framing the shot
    P=np.c_[rng.normal(cx,r,k),rng.normal(cy,r*.6,k),np.full(k,-6.)]; grass(nm,P,np.full(k,62.),2.6,dk,md,.6)
# reeds and thin dead stems
P=np.concatenate([np.c_[rng.normal(x,26,16),rng.normal(y,14,16),np.full(16,-2.)] for x,y in ((-520,40),(-900,60),(620,50),(980,30),(-1500,40),(1600,60),(260,300),(-260,330))]); grass('Reeds',P,np.full(len(P),150.),2.6,rgb(70,66,44),rgb(120,120,70),.22)
# ---------- lily pads ----------
n=230; c=rng.choice(9,n); cx=np.array([-330,-120,90,300,-560,560,-900,950,30])[c]; cy=np.array([-170,-120,-190,-140,-260,-300,-160,-200,-420])[c]; X=cx+rng.normal(0,105,n); Y=cy+rng.normal(0,55,n); R=rng.uniform(15,36,n); keep=[]
for i in range(n):
    if Y[i]<shore(X[i])-48-R[i]*.4 and all((X[i]-X[j])**2+(Y[i]-Y[j])**2>(.82*(R[i]+R[j]))**2 for j in keep): keep.append(i)
VV,FF,CC,NN=[],[],[],[]; K=22; off=0
for q,i in enumerate(keep):
    a0=rng.random()*6.28; th=a0+np.linspace(.16,2*math.pi-.16,K); wob=1+.035*np.sin(th*5+q); tilt=rng.normal(0,.035,2); curl=rng.random()<.09; base=rgb(*[(84,124,54),(112,150,60),(62,102,54),(138,164,72),(52,88,54)][rng.integers(5)]); base=rgb(150,120,52) if rng.random()<.04 else base
    ring=lambda f:np.stack([X[i]+R[i]*f*wob*np.cos(th),Y[i]+R[i]*f*wob*np.sin(th),1.2+rng.random()*.8+0*th],1); v=np.concatenate([[[X[i],Y[i],1.3]],ring(.55),ring(1.)]); rel=v[:,:2]-[X[i],Y[i]]; v[:,2]+=rel@tilt+1.5
    if curl: s_=np.maximum(rel@np.array([math.cos(a0),math.sin(a0)]),0)/R[i]; v[:,2]+=R[i]*.55*s_**2+4
    else: v[1+K:,2]+=1.1
    f=[[0,1+j,2+j] for j in range(K-1)]+[t_ for j in range(K-1) for t_ in ([1+j,1+K+j,2+K+j],[1+j,2+K+j,2+j])]
    ray=.88+.2*(np.r_[0,np.arange(K)%2,np.arange(K)%2]); cc=base*ray[:,None]; cc[1+K:]*=1.12; VV.append(v); FF.append(np.array(f)+off); CC.append(cc); off+=len(v)
V=np.concatenate(VV); mesh('LilyPads',V,np.concatenate(FF),np.concatenate(CC),pad,np.tile([0,0,1.],(len(V),1))); print('lily pads',len(keep))
# ---------- trees ----------
def tubes(S,sides=8):
    p0,p1,r0,r1,d0,d1=[np.array(q,float) for q in zip(*S)]; a=np.arange(sides)/sides*2*math.pi
    def rg(ax): u=nrm(np.cross(ax,np.array([.31,.95,.05]))); return u[:,None]*np.cos(a)[:,None]+np.cross(ax,u)[:,None]*np.sin(a)[:,None]
    ring,ring1=rg(nrm(d0)),rg(nrm(d1))
    V=np.stack([p0[:,None]+ring*r0[:,None,None],p1[:,None]+ring1*r1[:,None,None]],1).reshape(-1,3); Nn=np.stack([ring,ring1],1).reshape(-1,3); o=np.arange(len(S))[:,None,None]*2*sides; j=np.arange(sides); F=(o+np.stack([j,(j+1)%sides,(j+1)%sides+sides,j+sides],1)[None]).reshape(-1,4); return V,F,Nn
def dabs(C,rad,n,size,c0,c1,flat=.6):
    """painterly leaf dabs in blobs around centres C; normals follow the blob so it shades like a mass"""
    k=rng.integers(len(C),size=n); d=nrm(rng.normal(size=(n,3))); r=rng.random(n)**.45; p=C[k]+d*(rad[k]*r)[:,None]*np.array([1,1,flat]); Nn=nrm(d+np.array([0,0,.55])); a=nrm(np.cross(nrm(d+rng.normal(0,.5,(n,3))),rng.normal(size=(n,3)))); b_=nrm(np.cross(a,d+1e-3)); s=(size*rng.uniform(.5,1.4,n))[:,None]
    V=np.stack([p-a*s,p+b_*s*.55,p+a*s,p-b_*s*.55],1).reshape(-1,3); F=np.arange(4*n).reshape(-1,4); m=np.clip(.5+.45*Nn[:,2:3]+rng.normal(0,.18,(n,1)),0,1); c=c0*(1-m)+c1*m; return V,F,np.repeat(c,4,0),np.repeat(Nn,4,0)
def tree(seed,H,r,leafy,size):
    global rng; keep_=rng; rng=np.random.default_rng(seed); S=[]; tips=[]
    def grow(p,d,l,r,dep):
        q=p; pd=d; K_=7 if dep==0 else 4
        for z_ in range(K_):
            d=nrm((d+rng.normal(0,.10,3)+[0,0,.04])[None])[0]; e=q+d*l/K_; r2=r*(.95 if dep==0 else .9); r0_=r*(1.7 if dep==0 and z_==0 else 1.15 if dep==0 and z_==1 else 1); S.append((q,e,r0_,r2*(1.15 if dep==0 and z_==0 else 1),pd,d)); q,r,pd=e,r2,d
            if dep>=1 and rng.random()<.42: tips.append(e)
        if dep==4: tips.append(q); return
        for _ in range(2 if dep else 3): 
            nd=nrm((d+rng.normal(0,.55,3)*[1,1,.6])[None])[0]; grow(q,nd,l*rng.uniform(.55,.8),r*.62,dep+1)
    grow(np.zeros(3),np.array([rng.normal(0,.12),rng.normal(0,.12),1.]),H*.42,r,0); V,F,Nn=tubes(S); c=np.tile(rgb(66,66,54),(len(V),1))*rng.uniform(.7,1.2,(len(V),1)); T=mesh(f'Tree{seed}_wood',V,F,c,bark,Nn,False)
    C=np.array(tips); lv=dabs(C,np.full(len(C),H*.085)*rng.uniform(.6,1.3,len(C)),leafy,size,rgb(36,54,38),rgb(96,120,74)); Lf=mesh(f'Tree{seed}_leaf',*lv[:2],lv[2],veg,lv[3],False,sway=np.full(len(lv[0]),.8)); rng=keep_; return T.data,Lf.data
kinds=[tree(s,H,r,n,sz) for s,H,r,n,sz in ((1,1050,30,15000,11),(2,1300,34,18000,12),(3,900,17,10000,10),(4,1200,24,6000,11),(5,1500,42,20000,13))]
def put(k,x,y,s,rot):
    for d_ in kinds[k]:
        o=bpy.data.objects.new(d_.name,d_); o.matrix_world=Matrix.Translation((x,y,height(np.float64(x),np.float64(y))-8))@Matrix.Rotation(rot,4,'Z')@Matrix.Scale(s,4); sc.collection.objects.link(o)
hero=[(0,-620,900,1.),(3,-900,640,.9),(1,-1500,1300,1.),(4,720,880,1.05),(2,1050,560,1.),(0,1500,700,1.1),(1,420,1500,1.),(3,-250,1750,1.05),(4,-1050,2300,1.2),(2,-2100,800,1.),(1,2200,900,1.),(4,-2700,1500,1.1),(0,2900,1400,1.2)]
for k,x,y,s in hero: put(k,x,y,s,rng.random()*6.28)
for _ in range(46): x=rng.uniform(-4600,4600); y=rng.uniform(2100,5200); put(rng.integers(5),x,y,rng.uniform(.9,1.5),rng.random()*6.28)
# bushes: bright mass on the right like the painting, darker ones behind
def bush(name,cs,n,size,c0,c1):
    C=np.array([c[:3] for c in cs],float); C[:,2]+=height(C[:,0],C[:,1]); lv=dabs(C,np.array([c[3] for c in cs],float),n,size,c0,c1,.85); mesh(name,*lv[:2],lv[2],veg,lv[3],sway=np.full(len(lv[0]),.6))
def blobs(x,y,w,dp,hh,k,r0,r1):
    a=rng.uniform(-1,1,k); z=rng.random(k)**.8; return [(x+w*a_*(1-.45*z_),y+rng.normal(0,dp),hh*z_*(1-.5*a_*a_)+15,rng.uniform(r0,r1)) for a_,z_ in zip(a,z)]
bush('Bush_Right',blobs(470,480,210,55,430,46,26,62)+blobs(860,540,230,70,360,40,30,66)+blobs(330,400,90,30,110,12,18,36),60000,5.2,rgb(42,60,32),rgb(134,154,76))
bush('Bush_Back',sum([blobs(x,y,220,60,h_,20,40,85) for x,y,h_ in ((-1300,900,200),(-1050,980,150),(-60,1500,220),(260,1600,260),(1500,800,320),(1850,850,280),(2400,700,260),(-2000,1000,260),(-2500,900,220),(-1700,1150,240),(620,1350,280))],[]),52000,8.5,rgb(38,56,38),rgb(100,122,72))
# ---------- light ----------
w=bpy.data.worlds.new('Swamp'); sc.world=w; w.use_nodes=True; t=w.node_tree; bg=next(n for n in t.nodes if n.type=='BACKGROUND'); tc=t.nodes.new('ShaderNodeTexCoord'); sp=t.nodes.new('ShaderNodeSeparateXYZ'); cr=t.nodes.new('ShaderNodeValToRGB'); t.links.new(tc.outputs['Generated'],sp.inputs[0]); t.links.new(sp.outputs[2],cr.inputs[0]); t.links.new(cr.outputs[0],bg.inputs[0])
e=cr.color_ramp.elements; e[0].position=0; e[0].color=(*FOG,1); e[1].position=.55; e[1].color=(*rgb(246,251,248),1); bg.inputs[1].default_value=1.12
for nm,en,r,a in (('Key',2.3,(.85,-.45,0),.35),('Back',1.1,(-1.05,.5,0),.4)):
    l=bpy.data.lights.new(nm,'SUN'); l.energy=en; l.angle=a; l.color=(1,.97,.88); l.specular_factor=.25 if nm=='Key' else 0; o=bpy.data.objects.new(nm,l); o.rotation_euler=r; sc.collection.objects.link(o)
cam=bpy.data.objects.new('Cam',bpy.data.cameras.new('Cam')); sc.collection.objects.link(cam); sc.camera=cam; cam.data.clip_end=2e4; cam.data.clip_start=5
bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved scene')
