"""stage_1_build.py -- <water map.npz> <out.blend> : the misty swamp of the painting. Trunks, bushes, grass and pads are placed by their pixels in the painting and pushed back to a chosen depth, so the picture lines up. Units: cm; camera in shot_cam.py."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WM,OUT=sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True); import shot_cam as C
from env_lib import *; from tree_lib import limb,pale,path,noise3,ovals,OAK,WARM,PALE,up; import tree_lib
D=bpy.data; sc=bpy.context.scene; rng=np.random.default_rng(5); F=C.F
at=lambda px,py,d:C.CAM+d*C.ray(px,py)                                        # painting pixel at depth d
# ---------- materials: everything dissolves into cool mist with distance ----------
def group_mist():
    g=D.node_groups.new('Mist','ShaderNodeTree'); g.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); g.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); N=g.nodes.new; L=g.links.new; i,o=N('NodeGroupInput'),N('NodeGroupOutput')
    def m(op,a,b=None,c=None,cl=False):
        n=N('ShaderNodeMath'); n.operation=op; n.use_clamp=cl
        for k,v in enumerate((a,b,c)):
            if v is None: continue
            if hasattr(v,'is_linked'): L(v,n.inputs[k])
            else: n.inputs[k].default_value=v
        return n.outputs[0]
    ge=N('ShaderNodeNewGeometry'); sp=N('ShaderNodeSeparateXYZ'); L(ge.outputs['Position'],sp.inputs[0]); x,y,z=sp.outputs; d=m('SUBTRACT',y,float(C.CAM[1])); no=N('ShaderNodeTexNoise'); mp=N('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(.0011,.0006,.0032); L(ge.outputs['Position'],mp.inputs[0]); L(mp.outputs[0],no.inputs['Vector']); no.inputs['Scale'].default_value=1; no.inputs['Detail'].default_value=2
    dens=m('ADD',m('MULTIPLY',m('EXPONENT',m('DIVIDE',m('MAXIMUM',z,0.),-260.)),1.0),.62); dens=m('MULTIPLY',dens,m('ADD',m('MULTIPLY',no.outputs[0],1.5),.25)); t=m('MULTIPLY',m('DIVIDE',m('MAXIMUM',m('SUBTRACT',d,1420.),0.),4300.),dens); f0=m('EXPONENT',m('MULTIPLY',t,-1.)); ax=m('DIVIDE',x,m('MAXIMUM',d,100.)); az=m('DIVIDE',m('SUBTRACT',z,float(C.CAM[2])),m('MAXIMUM',d,100.))
    for px,py,rx,ry,am,d0 in ((742,330,72,62,.46,1750.),(196,396,190,20,.62,2600.),(330,372,120,26,.40,2600.),(610,392,60,30,.30,1750.),(110,520,250,70,.24,1150.),(790,545,120,55,.20,1150.)): u_=m('MULTIPLY',m('SUBTRACT',ax,(px-C.W/2)/C.F),C.F/rx); v_=m('MULTIPLY',m('SUBTRACT',az,(C.HORIZON-py)/C.F),C.F/ry); w_=m('MULTIPLY',m('EXPONENT',m('MULTIPLY',m('ADD',m('MULTIPLY',u_,u_),m('MULTIPLY',v_,v_)),-1.)),m('MULTIPLY',am,m('GREATER_THAN',d,d0))); f0=m('MULTIPLY',f0,m('SUBTRACT',1.,m('MULTIPLY',w_,m('ADD',m('MULTIPLY',no.outputs[0],1.1),.45)),None,True))
    f=m('SUBTRACT',1.,f0)
    # colour: bright where the light breaks in (upper left), teal-grey elsewhere
    gx=m('MULTIPLY',m('ADD',ax,.17),3.2); gz=m('MULTIPLY',m('SUBTRACT',az,.13),5.0); gl=m('EXPONENT',m('MULTIPLY',m('ADD',m('MULTIPLY',gx,gx),m('MULTIPLY',gz,gz)),-1.)); mx=N('ShaderNodeMix'); mx.data_type='RGBA'; L(gl,mx.inputs[0]); mx.inputs[6].default_value=(*rgb(150,175,168),1); mx.inputs[7].default_value=(*rgb(210,222,219),1); lw=m('MULTIPLY',m('DIVIDE',m('SUBTRACT',-.012,az),.055,None,True),m('DIVIDE',m('SUBTRACT',.10,ax),.25,None,True)); my=N('ShaderNodeMix'); my.data_type='RGBA'; L(m('MULTIPLY',lw,.85),my.inputs[0]); L(mx.outputs[2],my.inputs[6]); my.inputs[7].default_value=(*rgb(184,204,152),1); e=N('ShaderNodeEmission'); L(my.outputs[2],e.inputs[0]); s=N('ShaderNodeMixShader'); L(f,s.inputs[0]); L(i.outputs[0],s.inputs[1]); L(e.outputs[0],s.inputs[2]); L(s.outputs[0],o.inputs[0]); return g
MIST=group_mist()
def mat(name,rough=.8,spec=.2,trans=0.,val=1.):
    m=D.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); N=t.nodes.new; L=t.links.new; o=N('ShaderNodeOutputMaterial'); a=N('ShaderNodeAttribute'); a.attribute_name='col'; b=N('ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec; L(a.outputs['Color'],b.inputs['Base Color']); s=b.outputs[0]
    if trans: tr=N('ShaderNodeBsdfTranslucent'); hs=N('ShaderNodeHueSaturation'); hs.inputs['Value'].default_value=1.5; hs.inputs['Saturation'].default_value=1.15; L(a.outputs['Color'],hs.inputs['Color']); L(hs.outputs[0],tr.inputs[0]); x=N('ShaderNodeMixShader'); x.inputs[0].default_value=trans; L(s,x.inputs[1]); L(tr.outputs[0],x.inputs[2]); s=x.outputs[0]
    q=N('ShaderNodeGroup'); q.node_tree=MIST; L(s,q.inputs[0]); L(q.outputs[0],o.inputs[0]); return m
def underside(m):
    t=m.node_tree; N=t.nodes.new; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); a=next(n for n in t.nodes if n.type=='ATTRIBUTE'); g=N('ShaderNodeNewGeometry'); mx=N('ShaderNodeMix'); mx.data_type='RGBA'; h=N('ShaderNodeHueSaturation'); h.inputs['Value'].default_value=.30; h.inputs['Saturation'].default_value=.55; t.links.new(a.outputs['Color'],h.inputs['Color']); t.links.new(g.outputs['Backfacing'],mx.inputs[0]); t.links.new(a.outputs['Color'],mx.inputs[6]); t.links.new(h.outputs[0],mx.inputs[7]); t.links.new(mx.outputs[2],b.inputs['Base Color'])
Leaf,Grass,Bark,Soil,Pad=mat('Foliage',.55,.25,.35),mat('Grass',.55,.25,.35),mat('Bark',.9,.1),mat('Soil',.95,.1),mat('Pad',.30,.6,.10)
underside(Pad)
t_=Grass.node_tree; b_=next(n for n in t_.nodes if n.type=='BSDF_PRINCIPLED'); h_=t_.nodes.new('ShaderNodeHueSaturation'); h_.inputs['Value'].default_value=1.28; h_.inputs['Saturation'].default_value=.92; a_=next(n for n in t_.nodes if n.type=='ATTRIBUTE'); t_.links.new(a_.outputs['Color'],h_.inputs['Color']); t_.links.new(h_.outputs[0],b_.inputs['Base Color'])
import env_fix
# ---------- ground ----------
def shoreY(x):
    """near edge of the tiger's bank: comes towards us on the right, like the painting"""
    x=np.asarray(x,float); return 2+18*np.sin(x/170.)+10*np.sin(x/61.+1)+ss(-40,-200,x)*(16*np.sin(x/47.)+12*np.sin(x/23.+2))-215*ss(120,420,x)-60*ss(-250,-650,x)
def ground(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float); e=y-shoreY(x); h=np.interp(e,[-900,-260,-60,0,22,70,200],[-60,-42,-20,1,14,25,28]); lake=ss(2500,2750,y+.35*x)*ss(9200,8200,y)*ss(1500,700,x-.12*y); h=h*(1-lake)-40*lake; h=h+60*ss(9000,16000,y); isl=np.exp(-(((x-150)/92)**2+((y+862)/64)**2)**1.6); return np.maximum(h,-60+66*isl)
G=lambda x,y:float(ground(x,y))
ax=np.unique(np.r_[np.linspace(-9000,-900,60),np.arange(-900,900,9.),np.linspace(900,9000,60)]); ay=np.unique(np.r_[np.arange(-1250,-560,9.),np.linspace(-560,-300,14),np.arange(-300,420,7.),np.linspace(420,3000,90),np.linspace(3000,22000,60)]); X,Y=np.meshgrid(ax,ay,indexing='ij'); P=np.stack([X,Y,ground(X,Y)],-1).reshape(-1,3); n1=noise3(P*[1,1,0],.05,4); n2=noise3(P*[1,1,0],.2,5); nr=ss(1500,500,P[:,1]); P[:,2]+=nr*(1.6*n1+.6*n2)*(P[:,2]>-10); k=np.clip(.5+.5*n2+.3*n1,0,1)[:,None]; w=ss(12,2,P[:,2])[:,None]; isd=np.exp(-(((P[:,0]-150)/120)**2+((P[:,1]+862)/86)**2))[:,None]; col=(rgb(48,52,30)*(1-k)+rgb(84,96,48)*k)*(1-w)+(rgb(46,36,28)*(1-k)+rgb(72,56,42)*k)*w; far=ss(700,2400,P[:,1])[:,None]*(1-w); col=(col*(1-far)+rgb(104,126,66)*far)*(1-.9*isd); put(mesh('Ground',P,grid(len(ax),len(ay)),col,Soil),'Stage',name='Ground')
# ---------- water ----------
_p=C.on_plane(441,872,0); FEET=[(_p[0]+11,_p[1]-1),(_p[0]-13,_p[1]-22)]
def water():
    m=D.materials.new('Water'); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); N=t.nodes.new; L=t.links.new
    def ma(op,a,b=None,c=None,cl=False):
        n=N('ShaderNodeMath'); n.operation=op; n.use_clamp=cl
        for k,v in enumerate((a,b,c)):
            if v is None: continue
            if hasattr(v,'is_linked'): L(v,n.inputs[k])
            else: n.inputs[k].default_value=v
        return n.outputs[0]
    def noise(sc_,det=3,w=0.):
        mp=N('ShaderNodeMapping'); mp.name='Flow%.4f'%sc_[1]; mp.inputs['Scale'].default_value=sc_; L(ge.outputs['Position'],mp.inputs[0]); n=N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1; n.inputs['Detail'].default_value=det; n.noise_dimensions='4D'; n.inputs['Distortion'].default_value=.55; n.inputs['W'].default_value=w; n.name='Wave'+str(len(t.nodes)); L(mp.outputs[0],n.inputs['Vector']); return n.outputs[0]
    def mr(x,a,b,c=0.,d=1.): n=N('ShaderNodeMapRange'); n.interpolation_type='SMOOTHSTEP'; L(x,n.inputs[0]); [setattr(n.inputs[i],'default_value',v) for i,v in zip((1,2,3,4),(a,b,c,d))]; return n.outputs[0]
    ge=N('ShaderNodeNewGeometry'); sp=N('ShaderNodeSeparateXYZ'); L(ge.outputs['Position'],sp.inputs[0]); px=sp.outputs[0]
    st=noise((.0062,.060,1),6); fine=noise((.034,.30,1),4); rip=noise((.05,.22,1),3); at_=N('ShaderNodeAttribute'); at_.attribute_name='col'; br=N('ShaderNodeSeparateColor'); L(at_.outputs['Color'],br.inputs[0]); lum=br.outputs[2]
    streak=ma('MULTIPLY',mr(lum,.05,.36),mr(ma('ADD',ma('MULTIPLY',st,.74),ma('MULTIPLY',fine,.26)),.445,.545,.06,1.),None,True)
    rt=N('ShaderNodeValue'); rt.name='RippleT'; rings=None
    for fx_,fy_ in FEET:
        dv=N('ShaderNodeVectorMath'); dv.operation='DISTANCE'; L(ge.outputs['Position'],dv.inputs[0]); dv.inputs[1].default_value=(fx_,fy_,0); rr=dv.outputs['Value']; w_=ma('MULTIPLY',ma('SINE',ma('MULTIPLY_ADD',rr,.62,ma('MULTIPLY',rt.outputs[0],-5.2))),ma('EXPONENT',ma('MULTIPLY',rr,-.036))); rings=w_ if rings is None else ma('ADD',rings,w_)
    streak=ma('ADD',streak,ma('MULTIPLY',rings,.55),None,True); bu=N('ShaderNodeBump'); bu.inputs['Distance'].default_value=1.; L(ma('ADD',ma('ADD',rip,ma('MULTIPLY',fine,.6)),ma('MULTIPLY',rings,.55)),bu.inputs['Height']); L(ma('ADD',ma('MULTIPLY',streak,.12),.05),bu.inputs['Strength'])
    df=N('ShaderNodeBsdfDiffuse'); dkc=N('ShaderNodeVectorMath'); dkc.operation='SCALE'; L(at_.outputs['Color'],dkc.inputs[0]); dkc.inputs['Scale'].default_value=.46; L(dkc.outputs[0],df.inputs[0]); gl=N('ShaderNodeBsdfGlossy'); L(ma('ADD',ma('MULTIPLY',streak,.20),.05),gl.inputs['Roughness']); gl.inputs[0].default_value=(.90,.94,1,1); L(bu.outputs[0],gl.inputs['Normal']); fr=N('ShaderNodeFresnel'); fr.inputs[0].default_value=1.38; L(bu.outputs[0],fr.inputs['Normal']); a=N('ShaderNodeMixShader'); L(ma('MULTIPLY',ma('ADD',ma('MULTIPLY',fr.outputs[0],1.5),.03,None,True),mr(lum,.03,.26,.40,1.)),a.inputs[0]); L(df.outputs[0],a.inputs[1]); L(gl.outputs[0],a.inputs[2])
    sk=N('ShaderNodeEmission'); sc_=N('ShaderNodeVectorMath'); sc_.operation='SCALE'; sc_.inputs['Scale'].default_value=1.22; L(at_.outputs['Color'],sc_.inputs[0]); L(sc_.outputs[0],sk.inputs[0]); b=N('ShaderNodeMixShader'); L(ma('ADD',ma('MULTIPLY',streak,.66),.07),b.inputs[0]); L(a.outputs[0],b.inputs[1]); L(sk.outputs[0],b.inputs[2]); q=N('ShaderNodeGroup'); q.node_tree=MIST; L(b.outputs[0],q.inputs[0]); o=N('ShaderNodeOutputMaterial'); fs=noise((.0011,.0021,1),3); fe=N('ShaderNodeEmission'); fm=N('ShaderNodeMix'); fm.data_type='RGBA'; L(mr(fs,.36,.66),fm.inputs[0]); fm.inputs[6].default_value=(*rgb(176,198,196),1); fm.inputs[7].default_value=(*rgb(238,245,247),1); L(fm.outputs[2],fe.inputs[0]); fx=N('ShaderNodeMixShader'); L(ma('MULTIPLY',ma('MULTIPLY',mr(sp.outputs[1],1800.,2700.),.82),mr(sp.outputs[1],3000.,6500.,1.,.05)),fx.inputs[0]); L(q.outputs[0],fx.inputs[1]); L(fe.outputs[0],fx.inputs[2]); L(fx.outputs[0],o.inputs[0]); return m
wmap=np.load(WM)['col']; wx_=np.unique(np.r_[np.linspace(-9000,-800,30),np.arange(-800,801,8.),np.linspace(800,9000,30)]); wy_=np.unique(np.r_[np.arange(-1285,-600,3.),np.arange(-600,160,6.),np.linspace(160,2400,30),np.linspace(2400,12000,40)]); X,Y=np.meshgrid(wx_,wy_,indexing='ij'); P=np.stack([X,Y,0*X],-1).reshape(-1,3); q=C.project(P); iu,iv=np.clip(q[:,0]/2,0,wmap.shape[1]-1.01),np.clip(q[:,1]/2,302,wmap.shape[0]-1.01); a0,b0=iu.astype(int),iv.astype(int); fa,fb_=(iu-a0)[:,None],(iv-b0)[:,None]; wc=(wmap[b0,a0]*(1-fa)+wmap[b0,a0+1]*fa)*(1-fb_)+(wmap[b0+1,a0]*(1-fa)+wmap[b0+1,a0+1]*fa)*fb_
far=ss(200,1500,P[:,1])[:,None]; put(mesh('Water',P,grid(len(wx_),len(wy_)),lin(wc)*(1-far)+rgb(206,220,222)*far,water()),'Stage',name='Water')
# ---------- grass ----------
GL,GM,GD,GY=rgb(180,196,124),rgb(124,146,86),rgb(56,72,42),rgb(176,168,100)
def scatter(n,fx,fy,h,w,name,c0,c1,rows=6,lean=.5,seed=1,clump=10,keep=None,dry=.10,wl=1.):
    r=np.random.default_rng(seed); m=n//clump; x,y=fx(r,m),fy(r,m); x=np.repeat(x,clump)+r.normal(0,5.5*wl,m*clump); y=np.repeat(y,clump)+r.normal(0,5.5*wl,m*clump); z=ground(x,y); q=z>-7
    if keep is not None: q&=keep(x,y)
    x,y,z=x[q],y[q],z[q]; H=h(x,y) if callable(h) else np.full(len(x),float(h)); return put(env_fix.blades(name,np.stack([x,y,z-2],1),H,w,lean,c0,c1,rows=rows,seed=seed,dry=dry),'Grass',name=name)
paws=[C.tiger_matrix()[:3,:3]@np.array(p)+C.tiger_matrix()[:3,3] for p in ((-78,0,0),(-45,34,0))]
def trod(x,y,r=70): return 1-.62*np.maximum.reduce([np.exp(-(((x-p[0])/r)**2+((y-p[1]+18)/(r*.62))**2)) for p in paws])
U=lambda a,b:(lambda r,m:r.uniform(a,b,m)); wav=lambda x,y:.5+.5*np.sin(x/83.+1.7*np.sin(y/57.))*np.sin(y/71.+x/190.)
edge=lambda a,b:(lambda r,m:None)
def bank(n,x0,x1,e0,e1,h,name,seed,c0=GM,c1=GL,w=1.9,**k):
    r=np.random.default_rng(seed+90); xs=r.uniform(x0,x1,n); es=e0+(e1-e0)*r.random(n)**1.5; it=iter((xs,)); return scatter(n*10,lambda r_,m:xs[:m],lambda r_,m:(shoreY(xs)+es)[:m],h,w,name,c0,c1,seed=seed,**k)
def tufts(n,xs,ys,h,name,seed,cols,k=46,rad=9.,w=1.7,lean=.62,rows=6,flop=.6,hv=.45,dry=.08,wet=False):
    """n tussocks of k blades that fan out from the middle; cols = (dark, light) pairs, picked per tussock"""
    r=np.random.default_rng(seed); z=ground(xs,ys); q=z>(-99 if wet else -9); xs,ys=xs[q],ys[q]; n=len(xs); f=np.exp(r.normal(0,hv,n)); H0=(h(xs,ys) if callable(h) else np.full(n,float(h)))*f; pick=r.integers(len(cols),size=n)
    for ci,(c0,c1) in enumerate(cols):
        i=np.where(pick==ci)[0]; m=len(i)*k; a=r.random(m)*6.283; d=np.sqrt(r.random(m))*np.repeat(rad*(.6+.5*np.clip(f[i],0,2)),k); X=np.repeat(xs[i],k)+d*np.cos(a); Y=np.repeat(ys[i],k)+d*np.sin(a); Z=ground(X,Y) if not wet else 0*X; H=np.repeat(H0[i],k)*(1-.35*d/d.max()); me=env_fix.blades(f'{name}_{ci}',np.stack([X,Y,Z-2],1),H,w,lean,c0,c1,rows=rows,az=a,seed=seed+ci,dry=dry,flop=flop); put(me,'Grass',name=me.name)
r=np.random.default_rng(17); COL=[(GD,GM),(GM*.8,GL),(rgb(74,92,44),rgb(168,186,92)),(rgb(66,72,40),rgb(142,146,78))]; DKC=[(GD*.5,GD*1.2),(GD*.6,GM*.8),(rgb(44,48,30),rgb(92,100,56))]
xs=r.uniform(-820,820,1500); ys=shoreY(xs)+r.uniform(-14,150,1500); tufts(0,xs,ys,lambda x,y:17*trod(x,y),'Under',30,DKC,k=60,rad=16,w=1.5,lean=.8,rows=4,hv=.25)
xs=r.uniform(-800,800,900); e=r.random(900)**1.7*150-10; tufts(0,xs,shoreY(xs)+e,lambda x,y:(27+20*wav(x,y))*trod(x,y),'Bank',31,COL,lean=.7,hv=.62)
q_=np.array(paws[1]); xs=q_[0]+r.uniform(-38,38,26); ys=q_[1]-r.uniform(26,62,26); tufts(0,xs,ys,lambda x,y:15+6*wav(x*2,y),'Fore',44,[(GD,GM),(GM*.8,GL)],k=22,rad=7,w=1.4,lean=.5,rows=7,hv=.25)
xs=r.uniform(-760,760,210); tufts(0,xs,shoreY(xs)+r.uniform(-30,8,210),lambda x,y:(30+16*wav(x*1.7,y))*trod(x,y),'Edge',41,[(GD,GM*1.15),(GM*.7,GL),(rgb(82,98,46),rgb(178,192,98))],k=70,rad=12,w=1.8,lean=.95,rows=8,hv=.5,flop=.85)
xs=np.r_[r.uniform(-760,-150,46),r.uniform(190,420,16),r.uniform(-150,190,10)]; ys=shoreY(xs)-10-70*r.random(len(xs))**1.8; tufts(0,xs,ys,lambda x,y:17+17*wav(x*2.1,y),'Emergent',43,[(GM*.8,rgb(178,204,104)),(GD,GL),(GM*.9,rgb(152,180,84))],k=34,rad=9,w=1.3,lean=.5,rows=7,hv=.4,wet=True)
xs=r.uniform(-820,-260,240); e=r.uniform(20,300,240); tufts(0,xs,shoreY(xs)+e,lambda x,y:30+16*wav(x,y),'Sunny',42,[(GM,rgb(196,210,112)),(GM*.9,rgb(172,194,92))],w=1.9)
xs=r.uniform(-900,900,1100); ys=shoreY(xs)+r.uniform(110,470,1100); tufts(0,xs,ys,lambda x,y:(26+14*wav(x,y))*trod(x,y,95),'Mid',32,COL,w=2.2,rows=5)
xs=r.uniform(190,820,330); tufts(0,xs,shoreY(xs)+r.uniform(-16,80,330),lambda x,y:48+44*wav(x*1.3,y),'Reeds',33,[(GD,GM),(GD*1.1,rgb(120,146,66)),(GM*.7,GL*.9)],lean=.36,rad=8,w=1.9,rows=7,hv=.35)
xs=r.uniform(-830,-170,170); tufts(0,xs,shoreY(xs)+r.uniform(-12,60,170),lambda x,y:34+24*wav(x,y),'LeftReeds',34,[(GD,GM*1.1),(GM*.8,GL)],lean=.42,rad=9,w=1.8,rows=7)
xs,ys=r.uniform(-1700,1500,5200),420+2300*r.random(5200)**1.3; tufts(0,xs,ys,lambda x,y:22+16*wav(x,y),'Field',35,[(GM,GL),(rgb(104,132,62),rgb(182,200,112)),(GM*.8,rgb(150,170,88))],k=26,rad=26,w=4.2,rows=4,hv=.35)
a=r.random(150)*6.283; q=np.sqrt(r.random(150)); xs,ys=150+100*q*np.cos(a),-862+70*q*np.sin(a); tufts(0,xs,ys,lambda x,y:11,'IsletLow',36,[(GD*.22,GD*.55),(GD*.25,GM*.36)],k=70,rad=13,w=.7,lean=.9,rows=5,hv=.25); a=r.random(120)*6.283; q=np.sqrt(r.random(120)); xs,ys=152+88*q*np.cos(a),-862+58*q*np.sin(a); tufts(0,xs,ys,lambda x,y:25+17*ss(90,180,x),'Islet',37,[(GD,GM*1.1),(GM*.7,GL*1.0),(rgb(66,84,36),rgb(178,200,96))],k=52,rad=6,w=.62,lean=.66,rows=9,hv=.40,flop=.8)
# ---------- trees: drawn on the painting, pushed back to depth d ----------
def trunk(name,d,pts,pal=OAK,seed=1,res=1.6,silver=False,dd=0.):
    """pts: (px,row,width px)"""
    Q=np.array([at(p[0],p[1],d+dd*i) for i,p in enumerate(pts)]); R=np.array([p[2]*d/F/2 for p in pts]); T,s=path(Q,max(1.6,d/1500*1.6)); r=np.interp(s,np.linspace(0,s[-1],len(R)),R); rs=max(res*d/2300,R.max()*.045)
    V,Fc,Nn,Cc=(pale(T,r,s,seed,res=rs) if silver else limb(T,r,s,seed,w=max(9.,R.max()*.42),asp=3.6,depth=.30,twist=.3,pal=pal,res=rs)); return V,Fc,Cc
def tree(name,d,limbs,pal=OAK,seed=1,silver=False,tw=0,mul=1.,leaf=None):
    B=Build(); r=np.random.default_rng(seed)
    def tip(l):
        a,b=np.array(l[-2][:2],float),np.array(l[-1][:2],float)
        if name.startswith('Post') or not (0<b[0]<C.W and 0<b[1]<C.H): return l
        e=(b-a)*.55+r.normal(0,3,2); return l[:-1]+[(*b,l[-1][2]*.72),(*(b+e*.6),l[-1][2]*.40),(*(b+e),max(l[-1][2]*.10,.35))]
    limbs=[tip(list(l)) for l in limbs]
    for i,l in enumerate(limbs): V,Fc,Cc=trunk(name,d,l,pal,seed+i,silver=silver); B.add(V,Fc,Cc*mul)
    k=d/F                                              # cm per painting pixel at this depth
    for l in limbs[-tw:] if tw else []:                # fine crooked twigs off the thinner limbs
        for _ in range(9):
            j=r.uniform(.35,1)*(len(l)-1); a=int(min(j,len(l)-2)); f=j-a; p=np.array(l[a][:2])*(1-f)+np.array(l[a+1][:2])*f; w=l[a][2]*(1-f)+l[a+1][2]*f; an=r.uniform(-2.9,-.2); L_=r.uniform(14,34); Q=[at(*p,d)]
            for h in range(1,7): an+=r.normal(0,.35); p=p+np.array([math.cos(an),math.sin(an)*.8])*L_/6; Q.append(at(*p,d+r.normal(0,8)))
            V,Fc=tube(np.array(Q),np.linspace(max(w*.22,.7),.35,7)*k,5); B.add(V,Fc,pal['lo']*mul)
    return put(B.mesh(name,Bark),'Trees',name=name)
def leaves(name,d,blobs,n,size,lo,hi,seed=1,depth=.7,flat=.8,sun=(-.55,-.35,.75),holes=.25,bough=(.16,.40),wood=True,reach=1.12):
    """blobs: (px,row,radius px, weight). masses -> boughs -> sprays -> leaves; light on the upper left of every bough, dark inside, gaps between"""
    r=np.random.default_rng(seed); k=d/F; b=np.array([(*x[:3],x[3] if len(x)>3 else 1.) for x in blobs],float); S_=nrm(np.array(sun)); C0,R0,D0=[],[],[]; B=Build()
    for x,y,R,w in b:
        m=max(5,int((13+11*(1-holes))*w)); u=nrm(r.normal(size=(m,3))); q=r.uniform(.25,reach,m)**.8; o=np.array(at(x,y,d)); c=o+u*(q*R*k)[:,None]*[1,depth,flat]; C0.append(c); R0.append(R*k*r.uniform(*bough,m)*(1.15-.35*q)); D0.append(np.clip(.5+.5*(u@S_),0,1)*np.clip(q,0,1))
        if wood:
            for p in c[:: 2]: Q=np.stack([o+(p-o)*t+np.array([0,0,-1])*R*k*.10*math.sin(t*3.1)*r.uniform(-1,1) for t in np.linspace(0,1.05,7)]); V,Fc=tube(Q,np.linspace(max(.010*R*k,.5),.25,7),4); B.add(V,Fc,rgb(44,42,34))
    C0,R0,D0=np.concatenate(C0),np.concatenate(R0),np.concatenate(D0); ns=n//12; i=r.choice(len(C0),ns,p=R0**2/(R0**2).sum()); u=nrm(r.normal(size=(ns,3))+[0,0,.35]); rad=r.random(ns)**.33; Pn=C0[i]+u*(rad*R0[i])[:,None]*[1.25,1.05,.62]+r.normal(0,.10,(ns,3))*R0[i][:,None]
    dr=nrm(u*[1,1,.35]+r.normal(0,.35,(ns,3))-up*.15); tt=np.tile(np.linspace(0,1,12),ns); DR=np.repeat(dr,12,0); sd=nrm(np.cross(DR,up+1e-3)); sg=np.tile([1,-1]*6,ns)[:,None]; L_=size*r.uniform(2.0,4.2,ns); P_=np.repeat(Pn,12,0)+DR*(tt*np.repeat(L_,12))[:,None]-up*(tt**2*np.repeat(L_,12)*.28)[:,None]
    lit=np.clip(.5+.5*(np.repeat(u,12,0)@S_),0,1)*np.repeat(rad,12); t=np.clip(.62*lit+.55*np.repeat(D0[i],12)-.10+.12*tt+r.normal(0,.10,len(P_)),0,1)[:,None]**1.25; c=lo*(1-t)+hi*t; V,Fc,c=ovals(P_,DR*.55+sd*sg*.85+r.normal(0,.25,P_.shape),nrm(up*.9+np.repeat(u,12,0)*.45+r.normal(0,.35,P_.shape)),r.uniform(.65,1.35,len(P_))*size,c); put(mesh(name,V,Fc,c,Leaf),'Trees',name=name)
    if wood: put(B.mesh(name+'_Wood',Bark),'Trees',name=name+'_Wood')
DK=dict(crack=rgb(26,26,22),lo=rgb(62,62,52),hi=rgb(100,98,82),odd=rgb(76,84,66)); GR=dict(crack=rgb(40,46,40),lo=rgb(74,84,74),hi=rgb(104,114,98),odd=rgb(84,98,80)); TAN=dict(crack=rgb(66,62,52),lo=rgb(116,112,94),hi=rgb(160,156,134),odd=rgb(126,122,100))
LD,LM=rgb(58,76,58),rgb(124,146,104)
# left tree, near and dark
tree('LeftTree',2300,[[(20,510,30),(23,400,25),(28,300,24),(35,210,22),(43,140,20),(58,92,16),(78,48,12),(98,-10,8)],[(36,200,13),(16,160,9),(-14,118,6)],[(42,152,11),(72,128,9),(110,110,7),(152,74,4)],[(56,96,10),(36,54,8),(18,-10,5)],[(74,56,8),(112,44,6),(150,18,4)],[(30,268,8),(56,236,6),(70,196,3)],[(6,500,12),(8,380,11),(-4,250,9)]],DK,11,tw=5)
leaves('LeftTree_L',2300,[(40,28,44),(92,18,46),(140,34,34),(8,60,34),(12,140,26,.6),(100,78,28,.7),(168,12,34),(60,-10,50),(26,205,18,.4),(150,70,18,.5)],25000,9,rgb(72,92,72),rgb(140,162,120),21,holes=1.0,bough=(.10,.25),reach=1.35)
leaves('LeftScrub',2250,[(22,405,26),(48,420,22),(4,360,26),(38,330,18,.5),(75,440,16)],14000,8,LD,rgb(104,130,76),22,holes=.5)
# forked giant in the mist
tree('MistTree',7000,[[(262,384,86),(258,356,78),(252,330,70),(246,300,62),(236,262,46),(214,205,34),(192,150,24),(172,100,16),(160,50,9)],[(256,330,60),(264,270,46),(268,210,40),(282,140,30),(292,70,20),(302,-5,12)],[(268,215,12),(300,196,8),(336,200,4)],[(276,170,12),(312,154,8),(338,160,4)],[(290,86,10),(316,64,7),(338,40,4)],[(200,172,10),(170,166,7),(146,176,4)],[(188,140,10),(196,96,7),(214,50,4)]],GR,31)
leaves('MistTree_L',7000,[(196,58,58),(232,24,50),(158,46,42),(262,56,30,.7),(200,112,34,.6),(150,96,24,.6),(292,18,40),(228,80,40)],52000,26,rgb(66,86,72),rgb(118,142,112),32,holes=.5)
# leaning tree and the dark one behind it
tree('LeanTree',2500,[[(500,430,50),(482,330,44),(458,262,38),(434,206,34),(410,146,31),(390,104,27),(368,66,20),(346,34,13),(318,-14,8)],[(392,108,12),(352,78,9),(326,48,6),(306,42,3)],[(410,150,10),(432,104,8),(452,70,5)],[(440,220,8),(410,206,6),(392,214,3)]],DK,41,tw=3)
tree('DarkTree',2750,[[(572,430,36),(566,300,30),(553,230,28),(544,172,26),(534,112,22),(518,58,18),(504,-10,14)],[(546,186,15),(512,142,12),(488,102,9),(470,62,6)],[(524,440,18),(516,262,14),(510,190,12),(514,110,10),(506,40,8)],[(520,420,15),(500,240,12),(482,184,9),(470,150,5)]],DK,45,tw=3)
leaves('Canopy',2550,[(404,26,48),(452,18,52),(500,26,50),(376,8,40),(548,14,52),(436,56,30,.7),(486,62,34,.6),(592,30,44,.8)],46000,10,rgb(24,34,22),rgb(66,86,48),42,holes=.7,bough=(.12,.29),reach=1.3)
leaves('MidBush',2450,[(398,300,34),(426,262,38),(384,332,24),(446,306,40),(416,206,26,.6),(440,172,26,.5),(470,240,30,.6),(404,160,22,.4),(372,300,18,.6)],32000,8,rgb(44,62,46),rgb(104,128,88),43,holes=.7,bough=(.10,.26),reach=1.35)
# pale trunks on the right
tree('PaleBig',2250,[[(784,470,70),(778,330,58),(770,250,52),(766,180,48),(774,100,46),(784,40,44),(794,-30,42)],[(792,50,16),(826,10,12),(850,-20,9)]],TAN,51); tree('PaleMid',2650,[[(622,420,30),(620,250,27),(616,150,26),(622,60,25),(628,-30,24)]],TAN,55); tree('PaleBranch',2420,[[(590,150,10),(576,104,9),(552,70,9),(516,42,8),(476,16,7),(436,-12,6)],[(556,74,6),(548,40,5),(560,0,4)]],TAN,57,tw=2)
tree('Saplings',1750,[[(818,580,13),(830,470,12),(840,400,10),(856,330,9),(866,250,7)],[(836,430,6),(812,380,5),(800,330,3)],[(812,470,8),(822,260,6),(834,170,5),(840,90,4),(852,-10,4)],[(850,520,9),(846,440,8),(858,360,6)]],TAN,61,tw=3)
# right-hand thicket: dark behind, sunlit spray in front
leaves('Thicket',2900,[(600,120,70),(680,60,80),(760,60,90),(840,80,80),(840,200,80),(780,220,80),(700,180,80),(620,240,70),(700,310,80),(800,330,80),(860,330,70),(560,320,50),(640,360,60),(740,400,60),(840,430,60),(560,170,40,.6)],120000,13,rgb(30,44,28),rgb(104,130,64),62,holes=.0,wood=False)
leaves('SunBush',2050,[(622,122,46),(586,200,36),(640,186,52),(692,240,46),(600,250,34),(650,268,52),(562,222,22),(718,196,34),(668,320,46),(728,300,44),(622,322,34),(612,158,40),(700,372,40),(646,384,36),(768,372,36),(748,250,30,.6)],110000,7.5,rgb(50,74,34),rgb(178,196,106),63,holes=.45)
leaves('RightScrub',1650,[(770,470,34),(820,500,36),(850,440,30),(724,470,26),(690,480,22),(850,560,30)],30000,6.5,rgb(40,58,30),rgb(140,164,80),64,holes=.5)
# old posts, bare twigs, cattails
tree('Posts',1560,[[(690,560,16),(693,470,14),(691,400,12),(696,352,8)],[(778,560,8),(772,460,7),(770,388,4)],[(784,470,4),(806,430,3),(836,384,2)]],DK,71,tw=2); tree('PostLeft',1800,[[(181,540,12),(178,478,11),(174,420,9),(170,372,8),(168,338,5)]],DK,73)
tree('BareLeft',1720,[[(88,535,7),(92,470,6),(98,380,6),(112,310,5),(132,262,4),(152,232,2)],[(118,535,6),(120,470,5),(122,360,5),(126,300,4),(146,250,3),(152,196,2)],[(112,310,3),(96,276,3),(88,232,2)],[(54,540,5),(60,480,4),(74,360,4),(86,240,3)],[(28,540,5),(36,480,4),(56,380,3),(78,276,2)]],DK,75,tw=4)
B=Build(); r=np.random.default_rng(4)
for x0,y0,x1,y1 in ((60,540,84,186),(92,540,126,196),(124,540,142,232),(114,540,158,238)):
    d=1700.; Q=[at(x0+(x1-x0)*t**1.3,y0+(y1-y0)*t,d) for t in np.linspace(0,1,14)]; V,Fc=tube(np.array(Q),np.linspace(1.1,.5,14),6); B.add(V,Fc,rgb(74,80,58)); T_=nrm((np.array(Q[-1])-Q[-2])[None])[0]; s=np.linspace(-1,1,12); hd=np.array(Q[-1])+T_*(s[:,None]*r.uniform(8,13)); V,Fc=tube(hd,r.uniform(2.9,4.2)*np.sqrt(np.clip(1-s**4,.02,1)),9); B.add(V+r.normal(0,.5,V.shape),Fc,rgb(96,88,70)*r.uniform(.8,1.1))
put(B.mesh('Cattails',Bark),'Trees',name='Cattails')
# far shore: soft layered tree line and a hedge
leaves('FarLine',9500,[(x,y,r_) for x,y,r_ in ((40,290,60),(110,300,50),(330,270,62),(400,250,60),(470,270,60),(300,320,44),(370,310,50),(190,330,40),(90,340,40),(440,320,50),(20,340,40))],60000,46,rgb(70,92,78),rgb(116,138,112),81,holes=.2,wood=False)
leaves('FarHedge',7400,[(x,368+4*math.sin(x),14+5*math.sin(x*1.7)) for x in range(40,480,12)],34000,24,rgb(52,74,52),rgb(112,136,90),82,flat=.6,holes=.1,wood=False)
leaves('Overhead',2400,[(690,-20,90),(760,-60,100),(860,-30,110),(660,-190,120),(780,-200,130),(900,-220,130),(700,-370,130),(840,-390,130),(560,-90,90),(700,-130,110),(840,-120,110),(480,-190,100),(640,-280,130),(800,-300,130),(940,-60,110),(360,-330,100),(520,-430,140),(720,-470,150),(900,-460,140),(60,-260,90),(180,-480,130),(20,-520,130),(360,-600,150),(600,-640,160),(840,-660,160)],90000,20,rgb(34,44,30),rgb(78,90,58),83,holes=.1,wood=False)
# ---------- lily pads, straight off the painting: centre px,row,width px ----------
PADS=[(80,598,60),(150,592,45),(190,605,40),(220,612,36),(268,600,50),(290,614,44),(352,607,44),(290,634,50),(343,633,66),(262,670,50),(317,665,52),(213,685,64),(255,703,40),(203,722,58),(320,694,76),(372,690,60),(380,650,36),(470,608,56),(492,590,32),(535,630,90),(575,661,62),(630,643,76),(628,689,56),(677,672,40),(505,687,50),(550,706,68),(628,732,90),(585,775,66),(513,781,74),(720,771,66),(795,799,84),(765,835,66),(585,883,86),(482,912,90),(525,944,124),(595,976,70),(362,965,108),(445,1036,92),(320,1054,128),(335,1098,124),(430,1095,140),(360,1134,92),(305,1168,114),(565,1160,150),(715,1178,80),(148,1140,112),(20,1080,60),(55,997,66),(128,1003,64),(5,953,44),(232,930,104),(200,914,56),(395,905,60),(262,872,50),(110,620,44),(40,612,50),(700,640,40),(420,668,44),(160,1060,50)]
RAISED=[(220,850,100,12,-.42,.24,.5),(140,890,86,9,-.34,.26,2.5),(300,908,68,12,.30,.24,-.9),(372,916,68,10,-.40,.28,.8),(512,846,76,13,-.36,.24,-.5)]
B=Build(); r=np.random.default_rng(12); PN=[rgb(64,98,62),rgb(82,114,64),rgb(52,86,62),rgb(74,106,58),rgb(94,122,70)]; PFAR=[rgb(118,142,76),rgb(104,130,70),rgb(134,156,88),rgb(94,122,70)]; PG=PN
# many more small ones crowd the far bank, where the painter dabbed them in
q=[(x,y,w) for x,y,w in PADS]
for _ in range(900):
    y=588+118*r.random()**1.25; x=r.choice([r.normal(110,70),r.normal(320,90),r.normal(540,90),r.uniform(20,700)]); w=r.uniform(24,56)*(.75+.5*(y-588)/118)
    if x<-10 or x>720 or (400<x<500 and y>640) or (x<190 and r.random()<.6): continue
    if all(math.hypot((x-a)/((w+b)*.47),(y-c_)/((w+b)*.135))>1 for a,c_,b in q): q.append((x,y,w))
    if len(q)>len(PADS)+46: break
PADS=PADS+q[len(PADS):]
def pad(c,R,col,rot,wav=.02,fold=0.,lift=0.,tilt=0.):
    nr,na=13,104; rr=np.linspace(0,1,nr)[1:]; g_=r.uniform(.02,.11); a=np.linspace(g_,2*math.pi-g_,na); rim=1+r.uniform(.02,.07)*np.sin(a*2+rot*5)+r.uniform(.015,.045)*np.sin(a*3+rot*2)+.022*np.sin(a*7+rot)+.012*np.sin(a*17+rot*3)-r.uniform(0,.16)*np.exp(-((a-r.uniform(1.,5.3))/.16)**2); X_=np.concatenate([[0],(rr[:,None]*rim*np.cos(a)).ravel()])*R; Y_=np.concatenate([[0],(rr[:,None]*rim*np.sin(a)).ravel()])*R; q=np.hypot(X_,Y_)/R; th=np.arctan2(Y_,X_); Z_=R*(wav*np.sin(th*3+rot*2)*q**2+.022*q**7)
    if fold: k=np.maximum(X_/R+.10,0); Z_+=R*fold*k**1.5; X_=X_-R*.32*fold*k**2; k2=np.maximum(-X_/R-.15,0); Z_+=R*fold*.6*k2**1.6
    Z_=Z_+tilt*Y_; cs,sn=math.cos(rot),math.sin(rot); V=np.stack([c[0]+X_*cs-Y_*sn,c[1]+X_*sn+Y_*cs,c[2]+Z_+lift],1); ve=.5+.5*np.cos(th*11+.5*np.sin(q*6)); fk=.5+.5*np.cos(th*22+1.2*np.sin(q*5)); ble=noise3(np.stack([X_/R,Y_/R,0*X_],1),2.6,int(rot*100)%997); cc=col*(1+(.20*ve**14*(q>.04)*(1-.4*q)+.10*fk**16*ss(.45,.7,q)-.10*q+.20*ble)[:,None])*(1-.0*q[:,None]); yl=(np.clip(ble-.25,0,1)*.38*ss(.55,.95,q+.3*ble))[:,None]; cc=cc*(1-yl)+rgb(176,178,88)*yl; ed=ss(.93,1.,q)[:,None]*.35; cc=cc*(1-ed)+rgb(150,146,74)*ed
    f=[[0,1+j,2+j] for j in range(na-1)]; T_=[[1+i*na+j,1+(i+1)*na+j,1+(i+1)*na+j+1] for i in range(nr-2) for j in range(na-1)]+[[1+i*na+j,1+(i+1)*na+j+1,1+i*na+j+1] for i in range(nr-2) for j in range(na-1)]; B.add(V,np.array(f+T_),cc)
for i,(px,py,w) in enumerate(PADS):
    p=C.on_plane(px,py,.6); R=w*C.project(p)[0,2]/F/2*1.02; fr_=ss(860,660,py)*.9; col=(PN[r.integers(5)]*(1-fr_)+PFAR[r.integers(4)]*fr_)*r.uniform(.86,1.14); col=rgb(122,134,70) if i==45 else rgb(168,120,56) if i==53 else col; pad(p+np.array([0,0,r.uniform(0,.1)+.16*((i*7)%9)]),R,col,r.random()*6.28,r.uniform(.001,.005))
for px,py,w,h,ti,fo,ro in RAISED:
    p=C.on_plane(px,py+h*2.2,0); d=C.project(p)[0,2]; R=w*d/F/2; pad(p,R,PG[r.integers(5)]*1.05,ro,.07,fo,h,ti); V,Fc=tube(np.stack([p+[0,0,-8],p+[1,0,h*.5],p+[0,0,h]]),[.8,.7,.6],7); B.add(V,Fc,rgb(52,60,40))
put(B.mesh('Pads',Pad),'Stage',name='Pads')
# thin dark stems in front, lower left
B=Build()
for l in ([(52,1184),(100,1040),(127,926)],[(118,1184),(146,1060),(152,930)],[(95,1184),(160,1080),(228,992)],[(20,1184),(60,1060),(106,950)],[(150,1184),(180,1120),(198,1062)],[(4,1140),(30,1030),(58,920)],[(70,1184),(92,1120),(112,1060)],[(0,1060),(24,1000),(34,960)]): Q,s=path([at(*p,300) for p in l],2.); V,Fc=tube(Q,np.linspace(.34,.10,len(Q)),5); B.add(V,Fc,rgb(28,26,22))
put(B.mesh('FrontStems',Bark),'Trees',name='FrontStems')
# ---------- sky, sun, camera ----------
w=D.worlds.new('Mist'); sc.world=w; w.use_nodes=True; t=w.node_tree; t.nodes.clear(); N=t.nodes.new; L=t.links.new; tc=N('ShaderNodeTexCoord'); sp=N('ShaderNodeSeparateXYZ'); L(tc.outputs['Generated'],sp.inputs[0]); cr=N('ShaderNodeValToRGB'); L(sp.outputs[2],cr.inputs[0]); e=cr.color_ramp.elements; e[0].position=.0; e[0].color=(*rgb(176,198,188),1); e[1].position=.9; e[1].color=(*rgb(206,218,222),1); m_=cr.color_ramp.elements.new(.16); m_.color=(*rgb(234,240,238),1); bg=N('ShaderNodeBackground'); L(cr.outputs[0],bg.inputs[0]); lp=N('ShaderNodeLightPath'); mu=N('ShaderNodeMapRange'); L(lp.outputs['Is Camera Ray'],mu.inputs[0]); mu.inputs['To Min'].default_value=.80; mu.inputs['To Max'].default_value=1.; mv=N('ShaderNodeMath'); mv.operation='MULTIPLY_ADD'; L(lp.outputs['Is Glossy Ray'],mv.inputs[0]); mv.inputs[1].default_value=-.50; L(mu.outputs[0],mv.inputs[2]); L(mv.outputs[0],bg.inputs[1]); o=N('ShaderNodeOutputWorld'); L(bg.outputs[0],o.inputs[0])
def sun(n,e,rx,rz,ang,col): l=D.lights.new(n,'SUN'); l.energy=e; l.angle=math.radians(ang); l.color=col; o=D.objects.new(n,l); o.rotation_euler=(math.radians(rx),0,math.radians(rz)); coll('Light').objects.link(o)
sun('Key',3.3,46,-34,20,(1,.96,.88)); sun('Fill',1.25,72,8,50,(.92,1,.97)); sun('Rim',1.2,60,155,30,(.88,1,.95))
cd=D.cameras.new('Cam'); cam=D.objects.new('Cam',cd); sc.collection.objects.link(cam); sc.camera=cam; cd.lens=C.LENS; cd.clip_end=1e5; cam.location=C.CAM; cam.rotation_euler=(math.pi/2-C.TILT,0,0); sc.view_settings.view_transform='Standard'; sc.render.resolution_x,sc.render.resolution_y=C.W,C.H
bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=False); print('stage saved',sum(len(m.vertices) for m in D.meshes),'verts')
