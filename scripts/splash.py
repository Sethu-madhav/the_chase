"""splash(frame,(x,y),kind,dirn) : a water splash that starts at `frame`. kinds: drip, frog, step (her foot), tiger (huge). Units: cm, 24 fps. slow=2 -> half speed.
Every splash = a crown of real merging liquid + flying drops + fine spray + waves that bend the reflections in the pond + foam."""
import bpy,math,numpy as np
from env_lib import rgb,mesh,put,coll,nrm,ss,grid
from life import material,node,attr,calc,mixs,gmath,gvec,named,tree,fattr,ball,lens
from liquid import liquid,crown
#        drops, speed lo/hi, size lo/hi, sheet height, sheet radius, sheet seconds, ring reach, ring strength, foam radius, jet drops
KIND=dict(drip=(9,(28,75),(.07,.20),1.9,1.1,.20,34,.55,0,3),frog=(95,(70,215),(.09,.40),11,5.5,.34,95,1.,9,14),step=(240,(110,330),(.12,.62),20,13,.40,150,1.,24,10),tiger=(1700,(170,680),(.20,1.2),82,56,.80,430,1.,125,60))
def _water(m,t):
    """clear water that turns white where air is mixed in ('white' on the object)"""
    m.surface_render_method='DITHERED'; m.use_raytrace_refraction=True; b=node(t,'ShaderNodeBsdfPrincipled'); b.inputs['Base Color'].default_value=(*rgb(236,247,250),1); b.inputs['Roughness'].default_value=.03; b.inputs['IOR'].default_value=1.33; b.inputs['Transmission Weight'].default_value=1.; g=node(t,'ShaderNodeNewGeometry'); no=node(t,'ShaderNodeTexNoise'); no.inputs['Detail'].default_value=4; sc=node(t,'ShaderNodeVectorMath',operation='SCALE'); t.links.new(g.outputs['Position'],sc.inputs[0]); t.links.new(attr(t,'grain',kind='OBJECT'),sc.inputs['Scale']); t.links.new(sc.outputs[0],no.inputs['Vector']); no.inputs['Scale'].default_value=1.
    f=node(t,'ShaderNodeBsdfPrincipled'); f.inputs['Base Color'].default_value=(*rgb(238,245,248),1); f.inputs['Roughness'].default_value=.35; f.inputs['Emission Color'].default_value=(*rgb(214,230,242),1); f.inputs['Emission Strength'].default_value=.22; tl=node(t,'ShaderNodeBsdfTranslucent'); tl.inputs[0].default_value=(*rgb(236,246,250),1); W=attr(t,'white',kind='OBJECT'); k=calc(t,'MULTIPLY',W,calc(t,'ADD',.35,calc(t,'MULTIPLY',calc(t,'SUBTRACT',no.outputs[0],.42),5.,clamp=True)),clamp=True); return mixs(t,k,b.outputs[0],mixs(t,.4,f.outputs[0],tl.outputs[0]))
def _mist(m,t):
    """soft balls of fine spray"""
    m.surface_render_method='BLENDED'; lw=node(t,'ShaderNodeLayerWeight'); lw.inputs[0].default_value=.5; a=calc(t,'MULTIPLY',calc(t,'POWER',calc(t,'SUBTRACT',1.,lw.outputs['Facing'],clamp=True),2.2),.045); e=node(t,'ShaderNodeEmission'); e.inputs[0].default_value=(*rgb(232,240,244),1); return mixs(t,a,node(t,'ShaderNodeBsdfTransparent').outputs[0],e.outputs[0])
def _rings(m,t):
    """light and dark circles running outwards, plus a patch of foam in the middle"""
    m.surface_render_method='BLENDED'; O=lambda k:attr(t,k,kind='OBJECT'); age,r=O('age'),attr(t,'rad'); g=node(t,'ShaderNodeNewGeometry'); no=node(t,'ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.05; no.inputs['Detail'].default_value=2; t.links.new(g.outputs['Position'],no.inputs['Vector']); r=calc(t,'ADD',r,calc(t,'MULTIPLY',calc(t,'SUBTRACT',no.outputs[0],.5),O('wob'))); wl=O('wave'); fr=calc(t,'ADD',O('r0'),calc(t,'MULTIPLY',age,O('speed'))); x=calc(t,'DIVIDE',calc(t,'SUBTRACT',r,fr),wl)
    env=calc(t,'EXPONENT',calc(t,'MULTIPLY',calc(t,'POWER',calc(t,'ABSOLUTE',calc(t,'ADD',x,1.15)),2.),-.55)); w=calc(t,'MULTIPLY',calc(t,'SINE',calc(t,'MULTIPLY',x,6.2832)),env); fade=calc(t,'MULTIPLY',O('power'),calc(t,'MULTIPLY',calc(t,'EXPONENT',calc(t,'DIVIDE',age,calc(t,'MULTIPLY',O('life'),-.45))),calc(t,'MULTIPLY',age,14.,clamp=True))); hi=calc(t,'MULTIPLY',calc(t,'MULTIPLY',calc(t,'SUBTRACT',w,.12),1.5,clamp=True),fade,clamp=True); lo=calc(t,'MULTIPLY',calc(t,'MULTIPLY',calc(t,'SUBTRACT',calc(t,'MULTIPLY',w,-1.),.12),1.1,clamp=True),fade,clamp=True)
    n2=node(t,'ShaderNodeTexVoronoi'); n2.feature='DISTANCE_TO_EDGE'; sc=node(t,'ShaderNodeVectorMath',operation='SCALE'); t.links.new(g.outputs['Position'],sc.inputs[0]); t.links.new(O('foamscale'),sc.inputs['Scale']); w2=node(t,'ShaderNodeVectorMath',operation='ADD'); t.links.new(sc.outputs[0],w2.inputs[0]); n3=node(t,'ShaderNodeTexNoise'); n3.inputs['Scale'].default_value=1.1; n3.inputs['Detail'].default_value=3; t.links.new(sc.outputs[0],n3.inputs['Vector']); w3=node(t,'ShaderNodeVectorMath',operation='SCALE'); w3.inputs['Scale'].default_value=2.6; t.links.new(n3.outputs['Color'],w3.inputs[0]); t.links.new(w3.outputs[0],w2.inputs[1]); n4=node(t,'ShaderNodeTexNoise'); n4.inputs['Scale'].default_value=.33; t.links.new(sc.outputs[0],n4.inputs['Vector']); t.links.new(w2.outputs[0],n2.inputs['Vector']); n2.inputs['Scale'].default_value=1.; gone=calc(t,'ADD',calc(t,'DIVIDE',calc(t,'ABSOLUTE',r),calc(t,'ADD',calc(t,'MULTIPLY',O('foam'),calc(t,'ADD',.35,calc(t,'MULTIPLY',age,1.6,clamp=True))),.01)),calc(t,'MULTIPLY',age,calc(t,'ADD',calc(t,'DIVIDE',.8,O('life')),0.)))
    gone=calc(t,'ADD',gone,calc(t,'MULTIPLY',calc(t,'SUBTRACT',n4.outputs[0],.5),2.4)); lace=calc(t,'MULTIPLY',calc(t,'SUBTRACT',calc(t,'MULTIPLY',calc(t,'SUBTRACT',1.25,gone,clamp=True),.36),n2.outputs['Distance']),9.,clamp=True); spot=calc(t,'MULTIPLY',calc(t,'SUBTRACT',calc(t,'ADD',n3.outputs[0],.30),gone),4.,clamp=True); foam=calc(t,'MULTIPLY',calc(t,'MAXIMUM',lace,calc(t,'MULTIPLY',spot,.75)),calc(t,'MULTIPLY',age,20.,clamp=True))
    def em(c,s): e=node(t,'ShaderNodeEmission'); e.inputs[0].default_value=(*c,1); e.inputs[1].default_value=s; return e.outputs[0]
    tr=node(t,'ShaderNodeBsdfTransparent').outputs[0]; k=mixs(t,calc(t,'MULTIPLY',lo,.10),tr,em(rgb(66,84,96),1.)); k=mixs(t,calc(t,'MULTIPLY',hi,.22),k,em(rgb(236,243,252),1.05)); return mixs(t,calc(t,'MULTIPLY',foam,.80),k,em(rgb(226,235,240),1.0))
def _show(o,f0,f1):
    for h,f in ((True,f0-1),(False,f0),(True,f1)): o.hide_render=o.hide_viewport=h; o.keyframe_insert('hide_render',frame=f)
    o.hide_viewport=False
def _drops(name,f0,c,V0,T0,S,slow,seed,life,mist=False):
    r=np.random.default_rng(seed); B,F=ball((0,0,0),(1,1,1),6,8); n,k=len(S),len(B); q=(B[None]*(S[:,None]*r.uniform(.8,1.2,(n,3)))[:,None]).reshape(-1,3); me=mesh(name,q,(np.arange(n)[:,None,None]*k+F).reshape(-1,4),(1,1,1),material('SplashMist',_mist) if mist else material('SplashWater',_water)); rep=lambda x:np.repeat(x,k,0); fattr(me,'c0',rep(c)); fattr(me,'v0',rep(V0)); fattr(me,'sz',rep(S*(.05 if mist else 1))); fattr(me,'t0',rep(f0+np.asarray(T0)*24*slow)); fattr(me,'fps',np.full(n*k,24.*slow)); fattr(me,'kd',rep(np.full(n,2.3) if mist else np.clip(.42/np.maximum(S,.05),.35,3.2)))
    o=put(me,'Splashes',name=name); o.visible_shadow=False; g,out,fr=tree('SplashDrops') if not bpy.data.node_groups.get('SplashDrops') else (None,)*3
    if g:
        G=981.
        t=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',fr,named(g,'t0','FLOAT')),named(g,'fps','FLOAT')); on=gmath(g,'GREATER_THAN',t,0.); t=gmath(g,'MAXIMUM',t,0.); k_=named(g,'kd','FLOAT'); E=gmath(g,'EXPONENT',gmath(g,'MULTIPLY',gmath(g,'MULTIPLY',k_,t),-1.)); e1=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',1.,E),k_); v0=named(g,'v0'); fall=gmath(g,'DIVIDE',gmath(g,'MULTIPLY',gmath(g,'SUBTRACT',e1,t),G),k_)
        def zv(x): n=g.nodes.new('ShaderNodeCombineXYZ'); g.links.new(x,n.inputs[2]); return n.outputs[0]
        p=gvec(g,'ADD',gvec(g,'ADD',named(g,'c0'),gvec(g,'SCALE',v0,e1)),zv(fall)); ve=gvec(g,'SUBTRACT',gvec(g,'SCALE',v0,E),zv(gmath(g,'MULTIPLY',e1,G))); sp=gvec(g,'LENGTH',ve); vh=gvec(g,'NORMALIZE',ve); off=g.nodes.new('GeometryNodeInputPosition').outputs[0]; st=gmath(g,'MINIMUM',gmath(g,'DIVIDE',sp,170.),1.9); off=gvec(g,'ADD',off,gvec(g,'SCALE',vh,gmath(g,'MULTIPLY',gvec(g,'DOT_PRODUCT',off,vh),st))); x=g.nodes.new('ShaderNodeSeparateXYZ'); g.links.new(p,x.inputs[0]); al=gmath(g,'MULTIPLY',gmath(g,'MULTIPLY',on,lens(g,p,named(g,'sz','FLOAT'))),gmath(g,'GREATER_THAN',x.outputs[2],-.6)); g.links.new(gvec(g,'ADD',p,gvec(g,'SCALE',off,al)),out)
    md=o.modifiers.new('Fly','NODES'); md.node_group=bpy.data.node_groups['SplashDrops']; _show(o,f0,f0+round(life*24*slow)); return o
def _ripple():
    """height of one ring of waves: distance from the middle, age -> bump"""
    g=bpy.data.node_groups.get('RippleWave')
    if g: return g
    g=bpy.data.node_groups.new('RippleWave','ShaderNodeTree'); [g.interface.new_socket(k,in_out='INPUT',socket_type='NodeSocketFloat') for k in ('X','Y','Age','R0','Speed','Wave','Life','Amp')]; g.interface.new_socket('Height',in_out='OUTPUT',socket_type='NodeSocketFloat'); T=type('T',(),dict(nodes=g.nodes,links=g.links)); i=g.nodes.new('NodeGroupInput').outputs; o=g.nodes.new('NodeGroupOutput'); p=node(T,'ShaderNodeSeparateXYZ'); T.links.new(node(T,'ShaderNodeNewGeometry').outputs['Position'],p.inputs[0]); c=lambda *a,**k:calc(T,*a,**k); r=c('SQRT',c('ADD',c('POWER',c('ABSOLUTE',c('SUBTRACT',p.outputs[0],i['X'])),2.),c('POWER',c('ABSOLUTE',c('SUBTRACT',p.outputs[1],i['Y'])),2.)))
    no=node(T,'ShaderNodeTexNoise'); no.inputs['Scale'].default_value=.03; T.links.new(p.inputs[0].links[0].from_socket,no.inputs['Vector']); r2=c('ADD',r,c('MULTIPLY',c('SUBTRACT',no.outputs[0],.5),c('MULTIPLY',i['Wave'],1.4))); x=c('DIVIDE',c('SUBTRACT',r2,c('ADD',i['R0'],c('MULTIPLY',i['Age'],i['Speed']))),i['Wave']); env=c('EXPONENT',c('MULTIPLY',c('POWER',c('ABSOLUTE',c('ADD',x,1.7)),2.),-.30)); w=c('MULTIPLY',c('SINE',c('MULTIPLY',c('MULTIPLY',x,6.2832),c('SUBTRACT',1.,c('MULTIPLY',x,.10)))),env); fade=c('MULTIPLY',c('EXPONENT',c('DIVIDE',i['Age'],c('MULTIPLY',i['Life'],-.55))),c('MULTIPLY',i['Age'],10.,clamp=True)); T.links.new(c('MULTIPLY',c('MULTIPLY',w,fade),i['Amp']),o.inputs[0]); return g
def ripple(f0,x,y,r0,speed,wave,life,amp,slow=1.):
    """the waves bend the pond's own reflections"""
    for m in bpy.data.materials:
        if not m.name.startswith('Water') or not m.node_tree: continue
        t=m.node_tree; b=t.nodes.get('Bump')
        if not b or not b.inputs['Height'].is_linked: continue
        q=t.nodes.new('ShaderNodeGroup'); q.node_tree=_ripple(); v=t.nodes.new('ShaderNodeValue'); t.links.new(v.outputs[0],q.inputs['Age'])
        for k,z in dict(X=x,Y=y,R0=r0,Speed=speed,Wave=wave,Life=life,Amp=amp).items(): q.inputs[k].default_value=float(z)
        old=b.inputs['Height'].links[0].from_socket; t.links.new(calc(t,'ADD',old,q.outputs[0]),b.inputs['Height']); a=v.outputs[0]
        for f,z in ((f0,0.),(f0+life*2.2*24*slow,life*2.2)): a.default_value=z; a.keyframe_insert('default_value',frame=f)
        straight(t)
def straight(o):
    for l in o.animation_data.action.layers:
        for s in l.strips:
            for cb in s.channelbags:
                for c in cb.fcurves:
                    for k in c.keyframe_points: k.interpolation='LINEAR' if 'hide' not in c.data_path else 'CONSTANT'
def splash(f0,at,kind='step',dirn=(0,0),power=1.,slow=1.,seed=None,z=0.):
    n,(v0,v1),(s0,s1),H,R,T,reach,ring,foam,jet=KIND[kind]; seed=int(f0*7+abs(at[0])*3)%9973 if seed is None else seed; r=np.random.default_rng(seed); x,y=at[:2]; d=np.array(dirn[:2],float); lean=min(1.,np.linalg.norm(d)); d=d/max(np.linalg.norm(d),1e-6); H,R=H*power,R*math.sqrt(power); q=q_p=math.sqrt(power); out=[]
    a=r.random(n)*2*math.pi; e=np.radians(np.clip(r.normal(61,14,n),18,88)); sp=(v0+(v1-v0)*r.random(n)**1.7)*q; dv=np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],1); V0=dv*sp[:,None]; k=(1+.55*lean*(np.cos(a)*d[0]+np.sin(a)*d[1])); V0*=k[:,None]; V0[:,:2]+=d*lean*sp[:,None]*.35; S=s0+(s1-s0)*r.random(n)**3.2; S*=np.where(sp>.75*v1*q,.7,1); T0=r.random(n)**1.5*T*.42; rr=R*(.35+.75*T0/T); C=np.stack([x+rr*np.cos(a),y+rr*np.sin(a),z+T0/T*H*.9*r.random(n)],1)
    b=r.random(jet)*6.28; J=np.stack([np.cos(b)*r.uniform(0,.10,jet),np.sin(b)*r.uniform(0,.10,jet),np.ones(jet)],1)*(math.sqrt(2*981*H*1.15)*r.uniform(.45,1.,jet))[:,None]; C=np.r_[C,np.repeat([[x,y,z]],jet,0)+r.normal(0,R*.06,(jet,3))*[1,1,0]]; V0=np.r_[V0,J*(1 if kind!='tiger' else .35)]; T0=np.r_[T0,T*.62+r.random(jet)*T*.25]; S=np.r_[S,s1*r.uniform(.35,.95,jet)]
    nj,per={'drip':(0,0),'frog':(9,7),'step':(24,11),'tiger':(150,24)}[kind]
    if nj:
        a=np.repeat(r.random(nj)*6.283+(.5*np.sin(r.random(nj)*40) if kind=='tiger' else 0),per)+r.normal(0,.018,nj*per); e=np.repeat(np.radians(np.clip(r.normal(63,13 if kind!='tiger' else 20,nj),22,88)),per)+r.normal(0,.012,nj*per); w=np.tile(np.linspace(.35,1,per),nj); sj=np.repeat(r.uniform(.45,1.,nj) if kind!='tiger' else .22+.78*r.random(nj)**1.8,per)*w*v1*q*.88; sj=sj*(1-(.6 if kind=='tiger' else 0)*np.exp(-(((a-math.atan2(d[1],d[0])+math.pi)%(2*math.pi)-math.pi)/.62)**2)); t0=np.repeat(r.random(nj)**1.4*T*.30,per); V1=np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],1)*sj[:,None]*(1+.5*lean*(np.cos(a)*d[0]+np.sin(a)*d[1]))[:,None]; V1[:,:2]+=d*lean*sj[:,None]*.35; rr=R*(.5+.6*t0/T); PJ=np.stack([rr*np.cos(a),rr*np.sin(a),0*a],1)
    if kind=='tiger':
        nm=200; a=r.random(nm)*6.283; e=np.radians(r.uniform(35,88,nm)); sm=r.uniform(120,560,nm)*q; rr=R*r.uniform(.2,1.1,nm); out.append(_drops('Spray',f0,np.stack([x+rr*np.cos(a),y+rr*np.sin(a),np.full(nm,z+2)],1),np.stack([np.cos(a)*np.cos(e)+d[0]*lean*.3,np.sin(a)*np.cos(e)+d[1]*lean*.3,np.sin(e)],1)*sm[:,None],r.random(nm)*T*.35,r.uniform(5,17,nm),slow,seed+9,1.9,mist=True))
    hz=H*(.021 if kind!='drip' else .034); vx=hz*.40; W=[]
    for (h_,r_,dl,ns_,fg) in {'drip':((1.,1.,0,170,13),),'frog':((1.,1.,0,60,13),),'step':((1.,1.,0,60,17),(.55,1.30,.10,34,13)),'tiger':((1.,1.,0,60,27),(.62,1.38,.10,40,31),(.95,.60,.05,40,15))}[kind]: p,v,t,q,l=crown(r,H*h_,R*r_,hz,d,lean,fg,T,380,ns_,ragged={'drip':.10,'frog':.7,'step':.9,'tiger':2.}[kind],pull={'drip':.17,'frog':.27,'step':.32,'tiger':.42}[kind],front=.55 if kind=='tiger' else 0.); W.append((p,v,t+dl*T,q,l))
    if nj: m=len(PJ); k0=np.repeat(r.uniform(.55,1.25,nj),per); W.append((PJ,V1,t0,hz*k0*(1.25-.75*w)*r.uniform(.8,1.2,m),np.full(m,9.)))
    b=520 if kind!='tiger' else 2; u=r.random(b); Jv=np.stack([r.normal(0,.035,b),r.normal(0,.035,b),np.ones(b)],1)*(math.sqrt(2*981*H*{'drip':1.5,'frog':1.15}.get(kind,.75))*(1-.85*u**.8))[:,None]; W.append((r.normal(0,R*.045,(b,3))*[1,1,0],Jv,T*(.80+.35*u),hz*(1.15+1.3*u)*r.uniform(.8,1.1,b),np.full(b,9.)))      # the thin column that jumps up in the middle afterwards
    P,V_,t_,q,l=[np.concatenate(x) for x in zip(*W)]; P=P+[x,y,z]; o=liquid(f'Water_{kind}',f0,P,V_,t_,q,l,np.clip(.42/np.maximum(q,.05),.3,1.4),material('SplashWater',_water),vx,slow=slow,floor=z-hz*2,secs=2*v1*math.sqrt(power)/981+T+.3); o['white']={'drip':.0,'frog':.10,'step':.22,'tiger':.38}[kind]; o['grain']=1.1/hz**.6*.22; out.append(o)
    dr=_drops(f'Drops_{kind}',f0,C,V0,T0,S,slow,seed,2*v1*q_p/981+T+.3); dr['white']=.25 if kind!='tiger' else .55; dr['grain']=1.; out.append(dr)
    nf={'drip':0,'frog':260,'step':900,'tiger':8000}[kind]
    if nf: a=r.random(nf)*6.283; e=np.radians(np.clip(r.normal(62,16,nf),12,88)); sm=r.uniform(.25,1.15,nf)*v1*q_p; rr=R*r.uniform(.3,1.1,nf); f_=_drops(f'Fine_{kind}',f0,np.stack([x+rr*np.cos(a),y+rr*np.sin(a),np.full(nf,z)],1),(np.stack([np.cos(a)*np.cos(e)+d[0]*lean*.3,np.sin(a)*np.cos(e)+d[1]*lean*.3,np.sin(e)],1)*sm[:,None]),r.random(nf)**1.3*T*.5,hz*r.uniform(.10,.34,nf),slow,seed+17,2*v1*q_p/981+T+.3); f_['white']=.8; f_['grain']=1.; out.append(f_)
    nu,nv=60,72; u=np.linspace(0,1,nu); A=np.arange(nv)/nv*2*math.pi; q_=np.stack([np.outer(u,np.cos(A)),np.outer(u,np.sin(A)),np.zeros((nu,nv))],-1).reshape(-1,3)*reach; me=mesh(f'Rings_{kind}',q_,grid(nu,nv,0,True),(1,1,1),material('SplashRings',_rings)); fattr(me,'rad',np.repeat(u*reach,nv)); o=put(me,'Splashes',(x,y,z+.28),name=f'Rings_{kind}'); o.visible_shadow=False; life={'drip':1.1,'frog':1.7,'step':1.9,'tiger':3.4}[kind]
    for k,v in dict(r0=R*.5,speed=reach/life*.92,wave={'drip':3.2,'frog':7.5,'step':10.,'tiger':30.}[kind],power=ring,life=life,foam=float(foam)*q_p,foamscale=.95 if foam<30 else .11,wob=reach*.035).items(): o[k]=float(v)
    ripple(f0,x,y,R*.4,o['speed'],o['wave'],life,o['wave']*.10*ring*min(q_p,1.3),slow)
    o['age']=0.; o.keyframe_insert('["age"]',frame=f0); o['age']=float(life); o.keyframe_insert('["age"]',frame=f0+life*24*slow); straight(o); _show(o,f0,round(f0+life*24*slow)); out.append(o); return out
def drip(f0,at,z0,z1=0.,size=.34,hang=14,slow=1.,ring=True):
    """one drop swells at height z0 (a leaf tip, a finger), lets go at frame f0, falls to z1 and makes a small splash. Returns the frame it lands"""
    P,F=ball((0,0,0),(1,1,1),16,20); P[:,2]=np.where(P[:,2]>0,P[:,2]*(1+.9*P[:,2]**2),P[:,2]); P[:,:2]*=np.where(P[:,2:3]>0,1-.45*np.clip(P[:,2:3]/1.9,0,1),1); me=bpy.data.meshes.get('Drip') or mesh('Drip',P,F,(1,1,1),material('SplashWater',_water)); o=put(me,'Splashes',(*at[:2],z0),name='Drip'); o['white']=0.; o['grain']=1.; o.visible_shadow=False; T=math.sqrt(2*max(z0-z1,.1)/981); n=max(1,round(T*24*slow))
    for i in range(hang+1): k=.25+.75*(i/hang)**1.6; o.scale=(size*k,size*k,size*k*(1+.25*(i/hang)**4)); o.location.z=z0-size*k*1.2; o.keyframe_insert('scale',frame=f0-hang+i); o.keyframe_insert('location',frame=f0-hang+i)
    for i in range(1,n+1): t=i/24/slow; o.location.z=max(z1,z0-size*1.2-.5*981*t*t); st=1+min(t*2.2,.9); o.scale=(size/math.sqrt(st),size/math.sqrt(st),size*st); o.keyframe_insert('scale',frame=f0+i); o.keyframe_insert('location',frame=f0+i)
    _show(o,f0-hang,f0+n); 
    if ring: splash(f0+n,at,'drip',power=max(.5,size/.34),slow=slow,z=z1)
    return f0+n
