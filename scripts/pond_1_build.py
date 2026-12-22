"""blender -b swamp.blend --python pond_1_build.py -- <out.blend> : pond set (hero lily, small lilies, sinking pads, cattails, water). No tiger."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from env_lib import *
OUT=sys.argv[-1]; rng=np.random.default_rng(21); sc=bpy.context.scene
for o in list(bpy.data.objects):
    if o.name.startswith('Tiger') or o.name in ('LilyPads','Reeds','Water','FG_Left','FG_Right'): bpy.data.objects.remove(o,do_unlink=True)
for a in list(bpy.data.actions): bpy.data.actions.remove(a)
bpy.data.orphans_purge(do_recursive=True)
# ---------- mist group also handles "seen through murky water" (z<0) ----------
g=bpy.data.node_groups['Mist']; N,L=g.nodes.new,g.links.new; gi=next(n for n in g.nodes if n.type=='GROUP_INPUT'); mx=next(n for n in g.nodes if n.type=='MIX_SHADER'); sx=next(n for n in g.nodes if n.type=='SEPXYZ')
def M(op,a,b=None):
    n=N('ShaderNodeMath'); n.operation=op
    for i,x in enumerate((a,b)):
        if x is None: continue
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: L(x,n.inputs[i])
    return n.outputs[0]
uw=M('SUBTRACT',1.,M('EXPONENT',M('DIVIDE',M('MINIMUM',sx.outputs[2],0.),17.))); em=N('ShaderNodeEmission'); em.inputs[0].default_value=(*rgb(38,50,46),1); m2=N('ShaderNodeMixShader'); L(uw,m2.inputs[0]); L(gi.outputs[0],m2.inputs[1]); L(em.outputs[0],m2.inputs[2]); L(m2.outputs[0],mx.inputs[1])
def material(name): m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); return m,t,o
def finish(t,o,shader): q=t.nodes.new('ShaderNodeGroup'); q.node_tree=g; t.links.new(shader,q.inputs[0]); t.links.new(q.outputs[0],o.inputs['Surface'])
def attr(t,n): a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name=n; return a
# petals: soft, light passes through, centre glows
def petal_mat(name,glow):
    m,t,o=material(name); c=attr(t,'col'); gl=attr(t,'glow'); b=t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.55; b.inputs['Specular IOR Level'].default_value=.25; tr=t.nodes.new('ShaderNodeBsdfTranslucent'); k=t.nodes.new('ShaderNodeMixShader'); k.inputs[0].default_value=.38
    t.links.new(c.outputs['Color'],b.inputs['Base Color']); t.links.new(c.outputs['Color'],tr.inputs['Color']); mu=t.nodes.new('ShaderNodeMath'); mu.operation='MULTIPLY'; mu.inputs[1].default_value=glow; t.links.new(gl.outputs['Fac'],mu.inputs[0]); t.links.new(c.outputs['Color'],b.inputs['Emission Color']); t.links.new(mu.outputs[0],b.inputs['Emission Strength'])
    t.links.new(b.outputs[0],k.inputs[1]); t.links.new(tr.outputs[0],k.inputs[2]); finish(t,o,k.outputs[0]); return m
hero_m=petal_mat('Petal_Hero',.42); small_m=petal_mat('Petal_Small',.12)
# pads: waxy top, purple-red underside
pad_m,t,o=material('Pad'); c=attr(t,'col'); b=t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.42; b.inputs['Specular IOR Level'].default_value=.35; ge=t.nodes.new('ShaderNodeNewGeometry'); mi=t.nodes.new('ShaderNodeMix'); mi.data_type='RGBA'; t.links.new(ge.outputs['Backfacing'],mi.inputs['Factor']); t.links.new(c.outputs['Color'],mi.inputs['A']); mi.inputs['B'].default_value=(*rgb(122,72,66),1); t.links.new(mi.outputs['Result'],b.inputs['Base Color']); finish(t,o,b.outputs[0])
stem_m,t,o=material('PlantSolid'); c=attr(t,'col'); b=t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=.8; b.inputs['Specular IOR Level'].default_value=.1; t.links.new(c.outputs['Color'],b.inputs['Base Color']); finish(t,o,b.outputs[0])
drop_m,t,o=material('Droplet'); b=t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Base Color'].default_value=(*rgb(190,215,190),1); b.inputs['Roughness'].default_value=.03; b.inputs['Specular IOR Level'].default_value=.9; finish(t,o,b.outputs[0])
# ---------- flowers ----------
def flower(name,m,R,rings,c_base,c_mid,c_tip,stamens,glow=1.,sepals=4,sa=(4,16)):
    """rings: list of (count, length factor, width factor, start angle, end angle, phase) - angles in degrees above the water"""
    B=Build(); nu,nv=16,9; u=np.linspace(0,1,nu)[:,None]; v=np.linspace(-1,1,nv)[None]
    def petal(az,Ln,Wd,a0,a1,cb,cm,ct,gk):
        a0,a1=a0+rng.normal(0,3),a1+rng.normal(0,5); az+=rng.normal(0,.05); Ln*=rng.uniform(.94,1.06); an=np.radians(a0+(a1-a0)*u[:,0]**1.2-10*ss(.75,1.,u[:,0])); d=Ln/(nu-1); r=R*.06+np.r_[0,np.cumsum(np.cos(an[:-1])*d)]; z=np.r_[0,np.cumsum(np.sin(an[:-1])*d)]
        w=Wd*np.sin(np.pi*np.clip(u[:,0],0,1)**.72)**.8*(1-.15*u[:,0])+Wd*.16*(1-u[:,0]); w[-1]=0; cup=.42*w[:,None]*v**2+.025*Ln*np.sin(u*9+rng.random()*6)*v*u; x=r[:,None]-np.sin(an)[:,None]*cup; zz=z[:,None]+np.cos(an)[:,None]*cup; y=w[:,None]*v
        ca,sa=math.cos(az),math.sin(az); V=np.stack([x*ca-y*sa,x*sa+y*ca,zz],-1).reshape(-1,3); vein=1-.07*(np.cos(v*17)>.55)*np.sin(np.pi*u); k1,k2=ss(0,.42,u)*np.ones_like(v),ss(.55,1.,u+.10*np.abs(v)); C=((cb*(1-k1[...,None])+cm*k1[...,None])*(1-k2[...,None])+ct*k2[...,None])*vein[...,None]
        B.add(V,grid(nu,nv),C.reshape(-1,3),(gk*(1-ss(.0,.75,u))*np.ones_like(v)+.10*gk).ravel())
    for i in range(sepals): petal(i/sepals*2*math.pi+.3,R*(1.0 if sa[0]<30 else .62),R*(.24 if sa[0]<30 else .20),*sa,rgb(150,170,96),rgb(128,150,84),rgb(150,104,92),0)
    for n,l,w,a0,a1,ph in rings:
        for i in range(n): petal((i+ph)/n*2*math.pi,R*l,R*w,a0,a1,c_base,c_mid,c_tip,glow)
    if stamens:
        for i in range(stamens):
            f=math.sqrt((i+.5)/stamens); az=i*2.39996; l=R*(.20+.17*f)*rng.uniform(.9,1.1); r0=R*.10*f; lean=.15+.75*f; s=np.linspace(0,1,5); rr=r0+l*np.sin(lean*s**.8)*s; P=np.stack([rr*math.cos(az),rr*math.sin(az),R*.03+l*np.cos(lean*.6)*s],1); V,F=tube(P,R*np.array([.010,.010,.011,.019,.008]),5); cc=np.repeat(np.stack([rgb(236,170,40)]*3+[rgb(255,206,84),rgb(255,226,130)]),5,0); B.add(V,F,cc,glow*1.3)
        P=np.array([[0,0,0],[0,0,R*.06],[0,0,R*.09],[0,0,R*.10]]); V,F=tube(P,R*np.array([.11,.11,.07,.004]),12); B.add(V,F,rgb(240,190,60),glow)
    z=np.linspace(-46,R*.02,8); V,F=tube(np.stack([3*np.sin(z/14),2*np.cos(z/19)-2,z],1),np.full(8,R*.035),7); B.add(V,F,rgb(96,112,62))
    return B.mesh(name,m)
W=rgb(255,250,244)
hero=flower('HeroLily',hero_m,19,[(9,1.0,.23,6,24,0),(9,.94,.215,18,40,.5),(8,.82,.19,32,56,.25),(7,.64,.155,46,70,.6)],rgb(255,206,112),rgb(250,232,228),rgb(238,128,164),110)
sm=[flower('SmallLily_White',small_m,8.5,[(8,1,.23,14,38,0),(7,.86,.21,40,64,.5),(5,.62,.17,60,84,.2)],rgb(246,236,170),rgb(248,246,238),rgb(244,240,236),34),
    flower('SmallLily_Pink',small_m,7.5,[(8,1,.22,18,44,0),(7,.86,.20,44,68,.5),(5,.6,.16,64,86,.2)],rgb(250,232,190),rgb(244,190,204),rgb(214,110,146),30),
    flower('SmallLily_HalfOpen',small_m,7.5,[(7,1,.23,48,74,0),(6,.92,.21,62,86,.5)],rgb(240,232,180),rgb(250,240,236),rgb(236,176,192),14,sa=(40,62)),
    flower('LilyBud',small_m,6.5,[(6,1,.27,72,99,0),(5,.95,.24,78,100,.5)],rgb(168,186,110),rgb(226,222,190),rgb(232,160,176),0,sepals=5,sa=(66,92))]
# ---------- pads ----------
def pad(name,R,base,seed,key=False,rim=1.):
    r_=np.random.default_rng(seed); K,Q=64,13; notch=.13+.05*r_.random(); th=notch+np.linspace(0,2*math.pi-2*notch,K); f=np.linspace(0,1,Q)**.85; wob=1+.022*np.sin(th*3+seed)+.014*np.sin(th*7+2*seed); pinch=1-.5*np.exp(-((np.minimum(th,2*math.pi-th)-notch)/.09)**2)*.25
    rr=R*f[:,None]*wob*(1-(1-pinch)*f[:,None]); vein=np.abs(((th*11/math.pi)%1)-.5)*2; ridge=np.exp(-(vein/.16)**2)
    z=.9+R*(.030*f[:,None]**2+rim*.085*ss(.86,1.,f)[:,None]*(1+.4*np.sin(th*4+seed)))+.12*ridge*f[:,None]*(1-f[:,None])*4+R*.018*np.sin(th*3+seed)*f[:,None]**2; V=np.stack([rr*np.cos(th),rr*np.sin(th),z],-1)
    n=.5+.5*np.sin(th*5+seed*3)*np.cos(f[:,None]*7); C=base*(.80+.28*n[...,None]); C=C*(1-.55*(ridge*np.sin(np.pi*np.clip(f[:,None],.08,1)**.8).clip(0,1))[...,None])+rgb(186,200,120)*.55*(ridge*np.sin(np.pi*np.clip(f[:,None],.08,1)**.8).clip(0,1))[...,None]; e=ss(.90,1.,f)[:,None,None]; C=C*(1-.6*e)+rgb(140,92,58)*.6*e; ce=np.exp(-(f/.07)**2)[:,None,None]; C=C*(1-ce)+rgb(190,196,120)*ce
    me=mesh(name,V.reshape(-1,3),grid(Q,K),C.reshape(-1,3),pad_m); me['R']=R; return me
GR=[rgb(84,128,56),rgb(108,146,62),rgb(66,108,58),rgb(132,158,70),rgb(58,96,56),rgb(150,132,62)]
pads=[pad(f'Pad_{i}',R,GR[i%6],i+3) for i,R in enumerate((30,24,34,20,27,22,38,17))]
def sinking(name,R,base,seed,loc,rot):
    """step pad: shape keys Dent (foot pushes the middle down), Tip (tilts to one side); object property 'sink' 0..1 drives all of it"""
    o=put(pad(name,R,base,seed),'SinkingPads',loc,rot,name=name); o.shape_key_add(name='Basis'); n=len(o.data.vertices); co=np.empty(n*3); o.data.vertices.foreach_get('co',co); co=co.reshape(-1,3); r=np.hypot(co[:,0],co[:,1])/R
    d=co.copy(); d[:,2]+=-R*.30*np.exp(-(r/.42)**2)+R*.10*ss(.55,1.,r); d[:,:2]*=(1-.10*ss(.3,1,r))[:,None]; k=o.shape_key_add(name='Dent'); k.data.foreach_set('co',d.ravel()); t_=co.copy(); t_[:,2]+=co[:,0]*.26-R*.05*np.abs(co[:,1]/R); k=o.shape_key_add(name='Tip'); k.data.foreach_set('co',t_.ravel())
    o['sink']=0.; o.id_properties_ui('sink').update(min=0.,max=1.,description='0 floating, 1 under water')
    def drv(id_,path,ex,idx=-1): fc=id_.driver_add(path,idx) if idx>=0 else id_.driver_add(path); v=fc.driver.variables.new(); v.name='s'; v.targets[0].id=o; v.targets[0].data_path='["sink"]'; fc.driver.expression=ex
    ks=o.data.shape_keys; drv(ks,'key_blocks["Dent"].value','min(1,s*1.8)*(1-0.45*max(0,s-0.6)/0.4)'); drv(ks,'key_blocks["Tip"].value','0.75*sin(min(s,1)*3.1416)'); drv(o,'location','%f-15*max(0,s-0.22)**1.35'%loc[2],2); return o
# ---------- layout: hero further out, a trail of step pads leading to it ----------
HERO=(70,-235); shore=lambda x:22*np.sin(x/210.)+14*np.sin(x/83.+1.3)+9*np.sin(x/37.)
steps=[(-150,-430,31),(-88,-385,29),(-22,-345,32),(28,-296,28)]; used=[(HERO[0],HERO[1],30)]+steps
for i,(x,y,R) in enumerate(steps): sinking(f'StepPad_{i+1}',R,GR[(1,0,3,2)[i]],40+i,(x,y,.2),rng.random()*6.28)
hp=pad('HeroPad',44,rgb(78,124,58),77); put(hp,'HeroLily',(HERO[0]+31,HERO[1]+14,.1),2.4); hp2=pad('HeroPad2',33,rgb(104,144,62),78); put(hp2,'HeroLily',(HERO[0]-34,HERO[1]+22,.35),.6); hp3=pad('HeroPad3',25,rgb(68,110,58),79); put(hp3,'HeroLily',(HERO[0]+20,HERO[1]-46,.3),4.4)
h=put(hero,'HeroLily',(*HERO,6.2),.2,name='HeroLily',tilt=(.13,-.05)); l=bpy.data.lights.new('HeroGlow','POINT'); l.energy=5200; l.color=(1,.80,.50); l.shadow_soft_size=5; lo=bpy.data.objects.new('HeroGlow',l); lo.location=(*HERO,17); coll('HeroLily').objects.link(lo); used+=[(HERO[0]+31,HERO[1]+14,46),(HERO[0]-34,HERO[1]+22,35),(HERO[0]+20,HERO[1]-46,26)]
# dew on the hero pads
s_u,s_v=np.meshgrid(np.linspace(.02,math.pi/2+.25,7),np.arange(10)/10*2*math.pi,indexing='ij'); sph=np.stack([np.sin(s_u)*np.cos(s_v),np.sin(s_u)*np.sin(s_v),np.cos(s_u)*.72],-1).reshape(-1,3); dw=mesh('Dew',sph,grid(7,10,0,True),(1,1,1),drop_m)
for px,py,pr in ((HERO[0]+31,HERO[1]+14,44),(HERO[0]-34,HERO[1]+22,33),(HERO[0]+20,HERO[1]-46,25)):
    for _ in range(9): a=rng.random()*6.28; q=pr*rng.uniform(.3,.8); put(dw,'HeroLily',(px+q*math.cos(a),py+q*math.sin(a),1.6+pr*.03*(q/pr)**2),0,rng.uniform(.35,1.15))
C_=[(-330,-150),(-150,-130),(240,-150),(400,-260),(-430,-310),(560,-140),(-640,-190),(820,-180),(-960,-170),(1150,-200),(-260,-560),(300,-470),(150,-90)]; np_=nf=0
for _ in range(900):
    k=rng.integers(len(C_)); x=C_[k][0]+rng.normal(0,95); y=C_[k][1]+rng.normal(0,48); i=rng.integers(8); s=rng.uniform(.75,1.12); R=pads[i]['R']*s
    if y>shore(x)-50-R*.5 or any((x-a)**2+(y-b_)**2<(.88*(R+c_))**2 for a,b_,c_ in used): continue
    used.append((x,y,R)); put(pads[i],'Pads',(x,y,rng.uniform(0,.6)),rng.random()*6.28,s,(rng.normal(0,.02),rng.normal(0,.02))); np_+=1
    if rng.random()<.30:
        a=rng.random()*6.28; f=[0,0,1,1,2,3,3][rng.integers(7)]; put(sm[f],'SmallLilies',(x+R*1.0*math.cos(a),y+R*1.0*math.sin(a),rng.uniform(1.5,4) if f<2 else rng.uniform(4,9)),rng.random()*6.28,rng.uniform(.85,1.25),(rng.normal(0,.14),rng.normal(0,.14))); nf+=1
# one group close to the first step pad: the flower she picks first
for f,x,y,s,z in ((0,-196,-398,1.25,1.0),(1,-226,-428,1.1,2.6),(3,-178,-374,1.2,8),(2,-243,-392,1.15,6),(3,-214,-366,1.05,10)): put(sm[f],'SmallLilies',(x,y,z),rng.random()*6.28,s,(rng.normal(0,.1),rng.normal(0,.1)))
for x,y,i in ((-232,-412,4),(-196,-358,1)): put(pads[i],'Pads',(x,y,.3),rng.random()*6.28,.9)
# ---------- cattails ----------
def cattail(name,seed,stalks,leaves,H):
    r_=np.random.default_rng(seed); B=Build(); u=np.linspace(0,1,9)
    for _ in range(leaves):
        a=r_.random()*6.28; h=H*r_.uniform(.65,1.12); ln=h*r_.uniform(.06,.38); x0,y0=r_.normal(0,7,2); bend=ss(.35,1.,u)*r_.choice([0,0,.25,.5]); P=np.stack([x0+math.cos(a)*ln*u**2,y0+math.sin(a)*ln*u**2,-30+(h+30)*(u-bend*.45*u**2)],1); w=1.5*r_.uniform(.7,1.25)*(1-u**3)*(.6+.8*np.sin(np.pi*np.clip(u+.12,0,1))); sd=np.array([-math.sin(a+.6),math.cos(a+.6),0]); V=np.stack([P-sd*w[:,None],P+np.array([math.cos(a),math.sin(a),0])*w[:,None]*.35,P+sd*w[:,None]],1).reshape(-1,3); mc=r_.random(); c=rgb(74,98,48)*(1-mc)+rgb(136,152,82)*mc; tipc=rgb(168,150,92); C=c*(.42+.62*u[:,None])*(1-ss(.8,1,u)[:,None]*.6)+tipc*(ss(.8,1,u)[:,None]*.6); B.add(V,grid(9,3),np.repeat(C,3,0),0,np.repeat(1.3*u**1.6,3))
    for _ in range(stalks):
        a=r_.random()*6.28; h=H*r_.uniform(.82,1.15); ln=h*r_.uniform(.02,.10); x0,y0=r_.normal(0,6,2); p=lambda t:np.stack([x0+math.cos(a)*ln*t**2,y0+math.sin(a)*ln*t**2,-30+(h+30)*t],1); t0=np.linspace(0,1,8); V,F=tube(p(t0),np.linspace(.62,.36,8),6); B.add(V,F,np.repeat((rgb(108,124,66)*(.55+.5*t0[:,None])),6,0),0,np.repeat(1.3*t0**1.6,6))
        hl=r_.uniform(13,19)/(h+30); t1=.86-hl+np.linspace(0,hl,9); prof=np.array([.3,1.25,1.6,1.7,1.72,1.7,1.58,1.2,.3]); V,F=tube(p(t1),prof,9); cc=rgb(98,58,34)*r_.uniform(.8,1.25)*(.8+.35*np.linspace(0,1,9)[:,None]); B.add(V,F,np.repeat(cc,9,0),0,np.repeat(1.3*t1**1.6,9)); t2=np.linspace(.86,1.0,4); V,F=tube(p(t2),np.array([.35,.5,.4,.06]),5); B.add(V,F,rgb(170,146,88),0,np.repeat(1.3*t2**1.6,5))
    return B.mesh(name,bpy.data.materials['Grass_Solid'])
gm=bpy.data.materials['Grass'].copy(); gm.name='Grass_Solid'
bs=next(n for n in gm.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
cat=[cattail('Cattail_A',1,5,26,165),cattail('Cattail_B',2,3,20,140),cattail('Cattail_C',3,7,34,185)]
for i,x,y,s in ((2,-330,-52,1),(0,-392,-40,1),(1,-278,-46,.95),(0,-455,-36,.9),(0,430,-55,1),(2,492,-42,1.05),(1,378,-50,.9),(1,560,-40,1),(0,-820,-40,1.1),(2,-900,-48,1),(2,980,-40,1),(0,1060,-44,1),(1,-1500,-40,1.1),(2,1600,-40,1.1),(0,-20,-28,.72),(1,40,-30,.66),(0,330,-590,.62),(1,372,-570,.6)): put(cat[i],'Cattails',(x,y+shore(x)*(y>-100),0),rng.random()*6.28,s)
# ---------- water: clear near the camera, mirror far away, silver brush streaks, ripple rings ----------
m,t,o=material('Water2'); Q,K=t.nodes.new,t.links.new
def MM(op,a,b=None,c=None,clamp=False):
    n=Q('ShaderNodeMath'); n.operation=op; n.use_clamp=clamp
    for i,x in enumerate((a,b,c)):
        if x is None: continue
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: K(x,n.inputs[i])
    return n.outputs[0]
geo=Q('ShaderNodeNewGeometry')
def noise(name,scale,detail):
    mp=Q('ShaderNodeMapping'); mp.inputs['Scale'].default_value=scale; n=Q('ShaderNodeTexNoise'); n.noise_dimensions='4D'; n.name=name; n.inputs['Scale'].default_value=1; n.inputs['Detail'].default_value=detail; K(geo.outputs['Position'],mp.inputs[0]); K(mp.outputs[0],n.inputs['Vector']); return n.outputs[0]
rip=noise('Ripple',(.006,.024,.01),4); h_=MM('MULTIPLY',rip,9.); sep=Q('ShaderNodeSeparateXYZ'); K(geo.outputs['Position'],sep.inputs[0])
for i in range(3):                                      # expanding rings: set Ring{i} = (x, y, radius), RingAmp{i}
    v=Q('ShaderNodeCombineXYZ'); v.name=f'Ring{i}'; v.inputs[2].default_value=1; s_=Q('ShaderNodeSeparateXYZ'); K(v.outputs[0],s_.inputs[0]); am=Q('ShaderNodeValue'); am.name=f'RingAmp{i}'; am.outputs[0].default_value=0
    dx,dy=MM('SUBTRACT',sep.outputs[0],s_.outputs[0]),MM('SUBTRACT',sep.outputs[1],s_.outputs[1]); dd=MM('SUBTRACT',MM('SQRT',MM('ADD',MM('MULTIPLY',dx,dx),MM('MULTIPLY',dy,dy))),s_.outputs[2]); env=MM('EXPONENT',MM('MULTIPLY',MM('MULTIPLY',dd,dd),-1/260.)); h_=MM('ADD',h_,MM('MULTIPLY',MM('MULTIPLY',MM('SINE',MM('MULTIPLY',dd,.62)),env),am.outputs[0]))
bu=Q('ShaderNodeBump'); bu.inputs['Strength'].default_value=.40; bu.inputs['Distance'].default_value=1.; K(h_,bu.inputs['Height'])
gl=Q('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value=.06; gl.inputs['Color'].default_value=(.90,.95,1,1); K(bu.outputs[0],gl.inputs['Normal']); tp=Q('ShaderNodeBsdfTransparent'); tp.inputs[0].default_value=(*rgb(214,226,220),1)
fr=Q('ShaderNodeFresnel'); fr.inputs['IOR'].default_value=1.33; K(bu.outputs[0],fr.inputs['Normal']); st=noise('Streak',(.0034,.026,.01),5); band=MM('SMOOTHSTEP',st) if False else MM('MULTIPLY',MM('SUBTRACT',st,.525),5.5,clamp=True)
fac=MM('ADD',MM('MULTIPLY',fr.outputs[0],1.0),MM('MULTIPLY',band,.20)); fac=MM('ADD',fac,.015,clamp=True); a1=Q('ShaderNodeMixShader'); K(fac,a1.inputs[0]); K(tp.outputs[0],a1.inputs[1]); K(gl.outputs[0],a1.inputs[2])
e_=Q('ShaderNodeEmission'); e_.inputs[0].default_value=(*rgb(196,206,226),1); a2=Q('ShaderNodeMixShader'); K(MM('MULTIPLY',band,.46),a2.inputs[0]); K(a1.outputs[0],a2.inputs[1]); K(e_.outputs[0],a2.inputs[2]); finish(t,o,a2.outputs[0])
wo=put(mesh('WaterPlane',[[-6000,-1600,0],[6000,-1600,0],[6000,2500,0],[-6000,2500,0]],np.array([[0,1,2,3]]),(0,0,0),m),'Water',name='WaterPlane'); wo.visible_shadow=False
bpy.data.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved pond: pads',np_,'small lilies',nf)
