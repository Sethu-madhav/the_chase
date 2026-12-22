"""Sunbreak light: bright sun through the clouds right after rain. apply() can be run on any of our environment files."""
import bpy,math,numpy as np
from mathutils import Vector
from env_lib import rgb,mesh,put,nrm,height,shore
D=Vector((.66,.40,-.64)).normalized(); SUN=Vector((-.80,.55,.5))   # light travels along D (front left); SUN is where the haze glows
HAZE_SUN,HAZE_SKY=rgb(255,247,220),rgb(210,232,238)
def _m(t,op,a,b=None,c=None,clamp=False):
    n=t.nodes.new('ShaderNodeMath'); n.operation=op; n.use_clamp=clamp
    for i,x in enumerate((a,b,c)):
        if x is None: continue
        if isinstance(x,(int,float)): n.inputs[i].default_value=x
        else: t.links.new(x,n.inputs[i])
    return n.outputs[0]
def _dot(t,v,d): n=t.nodes.new('ShaderNodeVectorMath'); n.operation='DOT_PRODUCT'; t.links.new(v,n.inputs[0]); n.inputs[1].default_value=d; return n.outputs['Value']
def _mix(t,f,a,b):
    n=t.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; t.links.new(f,n.inputs['Factor'])
    for k,x in (('A',a),('B',b)):
        if hasattr(x,'is_linked'): t.links.new(x,n.inputs[k])
        else: n.inputs[k].default_value=(*x,1)
    return n.outputs['Result']
def world():
    w=bpy.data.worlds.new('Sunbreak'); w.use_nodes=True; bpy.context.scene.world=w; t=w.node_tree; t.nodes.clear(); N=t.nodes.new; o,bg,tc=N('ShaderNodeOutputWorld'),N('ShaderNodeBackground'),N('ShaderNodeTexCoord'); v=tc.outputs['Generated']; s=N('ShaderNodeSeparateXYZ'); t.links.new(v,s.inputs[0])
    up=_m(t,'MULTIPLY',s.outputs[2],1.9,clamp=True); sky=_mix(t,_m(t,'POWER',up,.7),HAZE_SKY,rgb(98,164,226)); mp=N('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(2.2,2.2,6.); no=N('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=1.5; no.inputs['Detail'].default_value=6; t.links.new(v,mp.inputs[0]); t.links.new(mp.outputs[0],no.inputs['Vector'])
    cl=_m(t,'MULTIPLY',_m(t,'SUBTRACT',no.outputs[0],.47),6.,clamp=True); sky=_mix(t,_m(t,'MULTIPLY',cl,.85),sky,rgb(252,252,250)); c=_m(t,'MAXIMUM',_dot(t,v,Vector((SUN.x,SUN.y,.22)).normalized()),0.); sky=_mix(t,_m(t,'POWER',c,5.),sky,HAZE_SUN)
    t.links.new(sky,bg.inputs[0]); bg.inputs[1].default_value=1.22; t.links.new(bg.outputs[0],o.inputs[0])
def haze():
    t=bpy.data.node_groups['Mist']; em=next(n for n in t.nodes if n.type=='EMISSION' and any(l.to_node.type=='MIX_SHADER' and l.to_node.outputs[0].links and l.to_node.outputs[0].links[0].to_node.type=='GROUP_OUTPUT' for l in n.outputs[0].links))
    g=t.nodes.new('ShaderNodeNewGeometry'); c=_m(t,'MAXIMUM',_m(t,'MULTIPLY',_dot(t,g.outputs['Incoming'],Vector((SUN.x,SUN.y,.1)).normalized()),-1.),0.); t.links.new(_mix(t,_m(t,'POWER',c,2.5),HAZE_SKY,HAZE_SUN),em.inputs[0]); em.inputs[1].default_value=1.04
    for n in t.nodes:                                       # thinner, further away
        if n.type=='MATH' and n.operation=='SUBTRACT' and abs(n.inputs[1].default_value-820)<1: n.inputs[1].default_value=900
        if n.type=='MATH' and n.operation=='DIVIDE' and abs(n.inputs[1].default_value+3000)<1: n.inputs[1].default_value=-5200
        if n.type=='EMISSION' and n!=em: n.inputs[0].default_value=(*rgb(74,98,98),1)
def lights():
    for o in list(bpy.data.objects):
        if o.type=='LIGHT' and o.data.type=='SUN': bpy.data.objects.remove(o,do_unlink=True)
    for nm,e,d,col,an,sp,sh in (('Sun',7.2,D,(1,.90,.68),.03,.5,True),('BackLight',3.0,Vector((.55,-.62,-.56)),(1,.93,.74),.2,.5,False),('SkyFill',.8,Vector((-.4,.6,-.7)),(.86,.94,1),.5,0,False)):
        l=bpy.data.lights.new(nm,'SUN'); l.energy=e; l.color=col; l.angle=an; l.specular_factor=sp; l.use_shadow=sh; o=bpy.data.objects.new(nm,l); o.rotation_euler=d.to_track_quat('-Z','Y').to_euler(); bpy.context.scene.collection.objects.link(o)
    for o in bpy.data.objects:                              # the forest does not black out the glade
        if o.name.startswith('Tree') or o.name.startswith('Bush_Back'): o.visible_shadow=False
def wet(names=('Foliage','Grass','Grass_Solid'),trans=.42):
    """sun shines through leaves, rain-wet sheen on top"""
    for nm in names:
        m=bpy.data.materials.get(nm)
        if not m or 'wet' in m: continue
        m['wet']=1; t=m.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); to=[l.to_socket for l in b.outputs[0].links]; tr=t.nodes.new('ShaderNodeBsdfTranslucent'); a=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name=='col'); hs=t.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value=1.12; hs.inputs['Value'].default_value=1.7; t.links.new(a.outputs['Color'],hs.inputs['Color']); t.links.new(hs.outputs[0],tr.inputs[0]); k=t.nodes.new('ShaderNodeMixShader'); k.inputs[0].default_value=trans
        t.links.new(b.outputs[0],k.inputs[1]); t.links.new(tr.outputs[0],k.inputs[2]); b.inputs['Roughness'].default_value=.45; b.inputs['Specular IOR Level'].default_value=.35; h2=t.nodes.new('ShaderNodeHueSaturation'); h2.inputs['Saturation'].default_value=1.08; h2.inputs['Value'].default_value=1.55 if nm!='Foliage' else 1.25; t.links.new(a.outputs['Color'],h2.inputs['Color']); t.links.new(h2.outputs[0],b.inputs['Base Color'])
        for s in to: t.links.new(k.outputs[0],s)
def water():
    m=bpy.data.materials['Water2']; t=m.node_tree; st=t.nodes['Streak']; gl=next(n for n in t.nodes if n.type=='BSDF_GLOSSY'); gl.inputs['Color'].default_value=(1,1,1,1); e=next(n for n in t.nodes if n.type=='EMISSION'); e.inputs[0].default_value=(*rgb(206,216,246),1); e.inputs[1].default_value=1.
    fr=next(n for n in t.nodes if n.type=='FRESNEL'); fr.inputs['IOR'].default_value=1.55; a1=next(l.to_node for l in gl.outputs[0].links); a2=next(l.to_node for l in a1.outputs[0].links); old=a1.inputs[0].links[0].from_socket; t.links.new(_m(t,'ADD',old,.16,clamp=True),a1.inputs[0]); ob=a2.inputs[0].links[0].from_socket
    geo=next(n for n in t.nodes if n.type=='NEW_GEOMETRY'); mp=t.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(.10,.34,.1); no=t.nodes.new('ShaderNodeTexNoise'); no.noise_dimensions='4D'; no.name='Glint'; no.inputs['Scale'].default_value=1; no.inputs['Detail'].default_value=1; t.links.new(geo.outputs['Position'],mp.inputs[0]); t.links.new(mp.outputs[0],no.inputs['Vector'])
    gt=_m(t,'MULTIPLY',_m(t,'MULTIPLY',_m(t,'SUBTRACT',no.outputs[0],.665),16.,clamp=True),_m(t,'MULTIPLY',_m(t,'SUBTRACT',st.outputs[0],.44),7.,clamp=True)); base=_m(t,'ADD',_m(t,'MULTIPLY',ob,1.25),.21,clamp=True); t.links.new(base,a2.inputs[0]); e3=t.nodes.new('ShaderNodeEmission'); e3.inputs[0].default_value=(1,.97,.88,1); e3.inputs[1].default_value=1.5; a3=t.nodes.new('ShaderNodeMixShader'); to=[l.to_socket for l in a2.outputs[0].links]; t.links.new(gt,a3.inputs[0]); t.links.new(a2.outputs[0],a3.inputs[1]); t.links.new(e3.outputs[0],a3.inputs[2])
    # near the bank the water mirrors the dark green grass
    sp=t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(geo.outputs['Position'],sp.inputs[0]); sh=None
    for amp,per,ph in ((22.,210.,0.),(14.,83.,1.3),(9.,37.,0.)): w=_m(t,'MULTIPLY',_m(t,'SINE',_m(t,'ADD',_m(t,'DIVIDE',sp.outputs[0],per),ph)),amp); sh=w if sh is None else _m(t,'ADD',sh,w)
    rp=t.nodes['Ripple'].outputs[0]; e_=_m(t,'ADD',_m(t,'SUBTRACT',sp.outputs[1],sh),_m(t,'MULTIPLY',_m(t,'SUBTRACT',rp,.5),90.)); k=_m(t,'MULTIPLY',_m(t,'DIVIDE',_m(t,'ADD',e_,105.),75.,clamp=True),_m(t,'LESS_THAN',sp.outputs[1],300.)); k=_m(t,'MULTIPLY',_m(t,'POWER',k,1.6),.72)
    e4=t.nodes.new('ShaderNodeEmission'); e4.inputs[0].default_value=(*rgb(92,120,70),1); a4=t.nodes.new('ShaderNodeMixShader'); t.links.new(k,a4.inputs[0]); t.links.new(a3.outputs[0],a4.inputs[1]); t.links.new(e4.outputs[0],a4.inputs[2])
    for s in to: t.links.new(a4.outputs[0],s)
def beams(seed=4):
    m=bpy.data.materials.new('Sunbeam'); m.use_nodes=True; m.surface_render_method='BLENDED'; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='glow'; e=t.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value=(*rgb(255,238,186),1); e.inputs[1].default_value=1.15; tr=t.nodes.new('ShaderNodeBsdfTransparent'); k=t.nodes.new('ShaderNodeMixShader'); t.links.new(a.outputs['Fac'],k.inputs[0]); t.links.new(tr.outputs[0],k.inputs[1]); t.links.new(e.outputs[0],k.inputs[2]); t.links.new(k.outputs[0],o.inputs[0])
    r=np.random.default_rng(seed); d=np.array(D); V,F,G=[],[],[]; nu,nv=9,9; w_=nrm(np.cross(d,[0,1.,0])[None])[0]
    for i in range(24):
        x,y=r.uniform(-900,900),r.uniform(260,1000); p=np.array([x,y,0])-d*r.uniform(900,1150); L=np.linspace(0,1,nu)[:,None,None]; q=np.linspace(-1,1,nv)[None,:,None]; W=r.uniform(24,95); P=p+d*L*1500+w_*q*W*(.55+.75*L); g=(1-q**2)**2*np.minimum(1,(L*3.5))*(1-L*.55)*r.uniform(.16,.42); g=g*np.clip((P[...,2:3]+5)/90,0,1); a=np.arange(nu-1)[:,None]*nv+np.arange(nv-1); F.append((np.stack([a,a+nv,a+nv+1,a+1],-1)+i*nu*nv).reshape(-1,4)); V.append(P.reshape(-1,3)); G.append(g.ravel())
    o=put(mesh('Sunbeams',np.concatenate(V),np.concatenate(F),(1,1,1),m,glow=np.concatenate(G)),'Light',name='Sunbeams'); o.visible_shadow=False
def sparkle(seed=5,n=1500):
    m=bpy.data.materials.new('RainSparkle'); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); e=t.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value=(1,.98,.90,1); e.inputs[1].default_value=1.7; t.links.new(e.outputs[0],o.inputs[0]); r=np.random.default_rng(seed)
    x=r.uniform(-1500,1500,n); y=shore(x)+r.uniform(-12,330,n); z=height(x,y)+r.uniform(14,36,n); s=r.uniform(.10,.24,n)[:,None]; c=np.stack([x,y,z],1); O=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1.3],[0,0,-1.3]]); V=(c[:,None]+O[None]*s[:,None]).reshape(-1,3); f=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]); F=(np.arange(n)[:,None,None]*6+f).reshape(-1,3); ob=put(mesh('RainSparkle',V,F,(1,1,1),m),'Light',name='RainSparkle'); ob.visible_shadow=False
def dew():
    m=bpy.data.materials.get('Droplet')
    if not m: return
    t=m.node_tree; t.nodes.clear(); N=t.nodes.new; o,tr,gl,fr,k=N('ShaderNodeOutputMaterial'),N('ShaderNodeBsdfTransparent'),N('ShaderNodeBsdfGlossy'),N('ShaderNodeFresnel'),N('ShaderNodeMixShader'); tr.inputs[0].default_value=(.80,.92,.80,1); gl.inputs['Roughness'].default_value=.05; fr.inputs['IOR'].default_value=1.5; t.links.new(fr.outputs[0],k.inputs[0]); t.links.new(tr.outputs[0],k.inputs[1]); t.links.new(gl.outputs[0],k.inputs[2]); t.links.new(k.outputs[0],o.inputs[0])
def petals(names=(('Petal_Hero',.60),('Petal_Small',.74),('Pad',.86))):
    for nm,v in names:                                      # keep detail in the flowers under the strong sun
        m=bpy.data.materials.get(nm)
        if not m or 'sun' in m: continue
        m['sun']=1; t=m.node_tree; a=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name=='col'); L=[l.to_socket for l in a.outputs['Color'].links]; h=t.nodes.new('ShaderNodeHueSaturation'); h.inputs['Value'].default_value=v; h.inputs['Saturation'].default_value=1.12; t.links.new(a.outputs['Color'],h.inputs['Color'])
        for q in L: t.links.new(h.outputs[0],q)
    l=bpy.data.lights.get('HeroGlow')
    if l: l.energy=3800
def apply(): petals(); world(); haze(); lights(); wet(); water(); beams(); sparkle(); dew()
