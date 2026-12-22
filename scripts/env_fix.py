"""Better grass, mud, water edge and distant bark. Shared by both banks (units: cm)."""
import bpy,math,numpy as np
from env_lib import *; from tree_lib import up,noise3
LT,MD,DK,DRY=rgb(158,172,82),rgb(92,122,50),rgb(46,68,32),rgb(188,170,104)
def blades(name,P,H,w,lean,c0,c1,rows=5,dry=.10,az=None,seed=1,flop=.55):
    r=np.random.default_rng(seed); n=len(P); a=r.random(n)*2*math.pi if az is None else az+r.normal(0,.5,n); d=np.stack([np.cos(a),np.sin(a),0*a],1); s=np.stack([-np.sin(a),np.cos(a),0*a],1); H=H*r.uniform(.55,1.25,n); L=(H*lean*r.uniform(.3,1.5,n)); w=w*r.uniform(.6,1.35,n); t=np.linspace(0,1,rows)
    V=[]; 
    for i,x in enumerate(t):
        c=P+up*(H*(x-flop*np.minimum(L/H,1.2)*x**3*.55))[:,None]+d*(L*x**1.8)[:,None]; ww=(w*.5*(1-x**2.2)*(.75+.5*math.sin(math.pi*min(x+.15,1))))[:,None]
        V+= [c-s*ww,c+s*ww] if i<rows-1 else [c]
    V=np.stack(V,1); k=V.shape[1]; f=[]
    for i in range(rows-2): f+=[[2*i,2*i+1,2*i+3],[2*i,2*i+3,2*i+2]]
    f.append([2*rows-4,2*rows-3,2*rows-2]); F=(np.arange(n)[:,None,None]*k+np.array(f)).reshape(-1,3); m=r.random((n,1)); tip=c0*(1-m)+c1*m; q=r.random(n)<dry; tip[q]=DRY*r.uniform(.8,1.1,(q.sum(),1)); g=np.r_[np.repeat(t[:-1],2),1.]; C=(tip[:,None]*(.26+.88*g**.8)[None,:,None]).reshape(-1,3); Nn=nrm(np.repeat(up+d*.35,k,0)); return mesh(name,V.reshape(-1,3),F,C,bpy.data.materials['Grass'],normals=Nn,sway=(g[None]**1.5*np.minimum(H/45,1.7)[:,None]).ravel())
def tussock(name,n,R,H,seed,c0,c1):
    r=np.random.default_rng(seed); a=r.random(n)*6.283; q=R*np.sqrt(r.random(n)); P=np.stack([q*np.cos(a),q*np.sin(a),5*(1-(q/R)**2)-4],1); return blades(name,P,H*(1-.35*(q/R)),1.5,.95,c0,c1,rows=7,dry=.16,az=a,seed=seed,flop=.75)

def _n(t,k,**kw):
    n=t.nodes.new(k)
    for a,b in kw.items(): setattr(n,a,b)
    return n
def _noise(t,pos,scale,detail=3):
    mp=_n(t,'ShaderNodeMapping'); mp.inputs['Scale'].default_value=scale; no=_n(t,'ShaderNodeTexNoise'); no.inputs['Scale'].default_value=1; no.inputs['Detail'].default_value=detail; t.links.new(pos,mp.inputs[0]); t.links.new(mp.outputs[0],no.inputs['Vector']); return no.outputs[0]
def _map(t,x,a,b,c=0.,d=1.):
    m=_n(t,'ShaderNodeMapRange',interpolation_type='SMOOTHSTEP'); t.links.new(x,m.inputs[0])
    for i,v in zip((1,2,3,4),(a,b,c,d)): m.inputs[i].default_value=v
    return m.outputs[0]
def _mul(t,a,b):
    m=_n(t,'ShaderNodeMath',operation='MULTIPLY'); t.links.new(a,m.inputs[0])
    if hasattr(b,'is_linked'): t.links.new(b,m.inputs[1])
    else: m.inputs[1].default_value=b
    return m.outputs[0]
def _mixc(t,f,a,b,mode='MIX'):
    m=_n(t,'ShaderNodeMix',data_type='RGBA',blend_type=mode)
    if hasattr(f,'is_linked'): t.links.new(f,m.inputs[0])
    else: m.inputs[0].default_value=f
    for i,v in ((6,a),(7,b)):
        if hasattr(v,'is_linked'): t.links.new(v,m.inputs[i])
        else: m.inputs[i].default_value=(*v,1)
    return m.outputs[2]
def mud_material():
    """dark brown earth: wet and shiny by the water, drier and paler higher up, with grit"""
    m=bpy.data.materials['Mud']
    if 'fixed' in m: return
    m['fixed']=1; t=m.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); src=b.inputs['Base Color'].links[0].from_socket; rough=b.inputs['Roughness'].links[0].from_socket; g=_n(t,'ShaderNodeNewGeometry'); pos=g.outputs['Position']; z=_n(t,'ShaderNodeSeparateXYZ'); t.links.new(pos,z.inputs[0])
    hs=_n(t,'ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value=.66; hs.inputs['Value'].default_value=.74; t.links.new(src,hs.inputs['Color']); big,mid,fin=_noise(t,pos,(.028,.040,.03),4),_noise(t,pos,(.17,.17,.17),4),_noise(t,pos,(1.3,1.3,1.3),2)
    c=_mixc(t,_map(t,big,.40,.62),hs.outputs[0],rgb(142,118,88)); c=_mixc(t,_map(t,mid,.50,.66,0,.55),c,rgb(70,54,40)); c=_mixc(t,_map(t,fin,.60,.70,0,.55),c,rgb(164,146,118)); c=_mixc(t,_map(t,fin,.38,.30,0,.5),c,rgb(44,34,28))
    add=_n(t,'ShaderNodeMath',operation='MULTIPLY_ADD'); t.links.new(mid,add.inputs[0]); add.inputs[1].default_value=7.; t.links.new(z.outputs[2],add.inputs[2]); wet=_map(t,add.outputs[0],9.5,4.0); dark=_mixc(t,1.,c,(.42,.38,.36),'MULTIPLY'); c=_mixc(t,wet,c,dark); t.links.new(c,b.inputs['Base Color'])
    dry=_n(t,'ShaderNodeMath',operation='MAXIMUM'); t.links.new(rough,dry.inputs[0]); r2=_map(t,wet,0,1,.62,.14); t.links.new(r2,dry.inputs[1]); mn=_n(t,'ShaderNodeMix'); gl=next(n for n in t.nodes if n.type=='ATTRIBUTE' and n.attribute_name=='glow'); t.links.new(_map(t,gl.outputs['Fac'],.45,.9),mn.inputs[0]); t.links.new(r2,mn.inputs[2]); t.links.new(rough,mn.inputs[3]); t.links.new(mn.outputs[0],b.inputs['Roughness']); b.inputs['Specular IOR Level'].default_value=.45
    bu=_n(t,'ShaderNodeBump'); bu.inputs['Strength'].default_value=.55; bu.inputs['Distance'].default_value=.9; ad=_n(t,'ShaderNodeMath',operation='MULTIPLY_ADD'); t.links.new(fin,ad.inputs[0]); ad.inputs[1].default_value=.45; t.links.new(mid,ad.inputs[2]); t.links.new(ad.outputs[0],bu.inputs['Height']); t.links.new(bu.outputs[0],b.inputs['Normal'])
def bark_far():
    """the plain grey trunks in the distance get bark, moss and rounder shapes"""
    m=bpy.data.materials.get('BarkFar')
    if not m:
        m=bpy.data.materials['Bark'].copy(); m.name='BarkFar'; t=m.node_tree; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); src=b.inputs['Base Color'].links[0].from_socket; g=_n(t,'ShaderNodeNewGeometry'); pos=g.outputs['Position']
        a,c_,d=_noise(t,pos,(.13,.13,.016),4),_noise(t,pos,(.40,.40,.045),3),_noise(t,pos,(.010,.010,.006),3); w=_mixc(t,.62,src,rgb(134,112,90)); c=_mixc(t,_map(t,a,.52,.40),w,rgb(52,40,34)); c=_mixc(t,_map(t,c_,.54,.68,0,.65),c,rgb(172,156,130)); s=_n(t,'ShaderNodeVectorMath',operation='DOT_PRODUCT'); t.links.new(g.outputs['Normal'],s.inputs[0]); s.inputs[1].default_value=(-.7,-.3,.6)
        ms=_mul(t,_map(t,s.outputs['Value'],-.1,.7),_map(t,d,.42,.60)); c=_mixc(t,_mul(t,ms,.8),c,rgb(98,120,54)); t.links.new(c,b.inputs['Base Color']); bu=_n(t,'ShaderNodeBump'); bu.inputs['Strength'].default_value=.8; bu.inputs['Distance'].default_value=5.; t.links.new(a,bu.inputs['Height'])
        if b.inputs['Normal'].links: t.links.new(b.inputs['Normal'].links[0].from_socket,bu.inputs['Normal'])
        t.links.new(bu.outputs[0],b.inputs['Normal'])
    n=0
    for o in bpy.data.objects:
        if o.type=='MESH' and '_wood' in o.name and 'Tree' in o.name and 'Mossy' not in o.name:
            o.data.materials[0]=m; n+=1
            if not o.modifiers: q=o.modifiers.new('Round','SUBSURF'); q.levels=q.render_levels=1
    return n
def water_material():
    """shallow water turns clear so the brown bed shows, with a thin bright line where it laps the bank"""
    m=bpy.data.materials['Water2']
    if 'shallow' in m: return m
    m['shallow']=1; t=m.node_tree; q=next(n for n in t.nodes if n.type=='GROUP'); old=q.inputs[0].links[0].from_socket; a=_n(t,'ShaderNodeAttribute',attribute_name='dep'); g=_n(t,'ShaderNodeNewGeometry'); pos=g.outputs['Position']; n1=_noise(t,pos,(.045,.075,.05),3); ad=_n(t,'ShaderNodeMath',operation='MULTIPLY_ADD'); t.links.new(n1,ad.inputs[0]); ad.inputs[1].default_value=9.; s=_n(t,'ShaderNodeMath',operation='SUBTRACT'); t.links.new(a.outputs['Fac'],s.inputs[0]); s.inputs[1].default_value=4.5; t.links.new(s.outputs[0],ad.inputs[2]); dep=ad.outputs[0]
    tr=_n(t,'ShaderNodeBsdfTransparent'); tr.inputs[0].default_value=(*rgb(236,226,204),1); gl=_n(t,'ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value=.05; bump=next(n for n in t.nodes if n.type=='BUMP'); t.links.new(bump.outputs[0],gl.inputs['Normal']); fr=_n(t,'ShaderNodeFresnel'); fr.inputs[0].default_value=1.33; t.links.new(bump.outputs[0],fr.inputs['Normal']); k=_n(t,'ShaderNodeMixShader'); t.links.new(_mul(t,fr.outputs[0],.75),k.inputs[0]); t.links.new(tr.outputs[0],k.inputs[1]); t.links.new(gl.outputs[0],k.inputs[2])
    x=_n(t,'ShaderNodeMixShader'); t.links.new(_map(t,dep,20.,3.,0.,.93),x.inputs[0]); t.links.new(old,x.inputs[1]); t.links.new(k.outputs[0],x.inputs[2])
    e=_n(t,'ShaderNodeEmission'); e.inputs[0].default_value=(*rgb(238,240,226),1); n2=_noise(t,pos,(.16,.16,.1),2); ln=_mul(t,_map(t,a.outputs['Fac'],1.5,.2),_map(t,n2,.44,.66,0.,.34)); y=_n(t,'ShaderNodeMixShader'); t.links.new(ln,y.inputs[0]); t.links.new(x.outputs[0],y.inputs[1]); t.links.new(e.outputs[0],y.inputs[2]); t.links.new(y.outputs[0],q.inputs[0]); return m
def water_sheet(bed,near,far=None,x0=-2600,x1=2600,step=9.):
    """one water surface; every point knows how deep it is. bed(x,y) = height of whatever lies underneath. near = [(y0,y1)] bands with fine points"""
    if bpy.data.objects.get('WaterPlane'): bpy.data.objects.remove(bpy.data.objects['WaterPlane'],do_unlink=True)
    ax=np.r_[-6000,-4000,np.arange(x0,x1+1,step),4000,6000]; ay=[np.r_[-4200,-2500],np.arange(-1200,-200,40.),np.array([200,900,2500.])]+[np.arange(a,b+1,3.) for a,b in near]
    if far: ay.append(np.arange(far[0],far[1],8.))
    ay=np.unique(np.concatenate(ay)); X,Y=np.meshgrid(ax,ay,indexing='ij'); dep=np.clip(-bed(X,Y),-3,60).ravel(); o=put(mesh('WaterPlane',np.stack([X,Y,0*X],-1).reshape(-1,3),grid(len(ax),len(ay)),(0,0,0),water_material()),'Water',name='WaterPlane'); a=o.data.attributes.new('dep','FLOAT','POINT'); a.data.foreach_set('value',dep.astype(np.float32)); o.visible_shadow=False; return o
def pebbles(name,P,S,seed):
    """many small smooth stones as one mesh; P points on the ground, S sizes"""
    r=np.random.default_rng(seed); u,v=np.meshgrid(np.linspace(0,math.pi*.62,6),np.arange(9)/9*6.283,indexing='ij'); D=np.stack([np.sin(u)*np.cos(v),np.sin(u)*np.sin(v),np.cos(u)],-1).reshape(-1,3); F=grid(6,9,0,True); B=Build(); pal=np.array([rgb(126,116,102),rgb(94,84,74),rgb(142,124,100),rgb(74,68,64)])
    for p,s in zip(P,S): a=r.random()*6.28; q=D*[1.,r.uniform(.6,.95),r.uniform(.45,.7)]*(1+.10*np.sin(D@r.normal(size=3)*4))[:,None]*s; q=np.stack([q[:,0]*math.cos(a)-q[:,1]*math.sin(a),q[:,0]*math.sin(a)+q[:,1]*math.cos(a),q[:,2]],1); B.add(p+q-[0,0,s*.18],F,pal[r.integers(4)]*r.uniform(.8,1.15))
    return B.mesh(name,bpy.data.materials['Bark'])
