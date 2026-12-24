"""Real merging liquid. liquid(name,f0,...): thousands of flying points melt together into one smooth surface on every frame:
close together they make a sheet, further apart they pull into strings, then beads. Used by splash.py (water) and debris.py (wet mud). Units: cm, 24 fps."""
import bpy,math,numpy as np
from env_lib import coll,ss
from life import gmath,gvec,named,fattr,lens
def _tree(vox,close,mean):
    n=f'Liquid_{vox:.3f}_{close:.2f}_{mean}'; g=bpy.data.node_groups.get(n)
    if g: return g
    g=bpy.data.node_groups.new(n,'GeometryNodeTree'); S=g.interface.new_socket; S('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); S('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); g.is_modifier=True; N=g.nodes.new; L=g.links.new; F=lambda k:named(g,k,'FLOAT'); i,o=N('NodeGroupInput'),N('NodeGroupOutput'); fr=N('GeometryNodeInputSceneTime').outputs['Frame']
    t=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',fr,F('t0')),F('fps')); on=gmath(g,'GREATER_THAN',t,0.); t=gmath(g,'MAXIMUM',t,0.); k=F('kd'); E=gmath(g,'EXPONENT',gmath(g,'MULTIPLY',gmath(g,'MULTIPLY',k,t),-1.)); e1=gmath(g,'DIVIDE',gmath(g,'SUBTRACT',1.,E),k); fall=gmath(g,'DIVIDE',gmath(g,'MULTIPLY',gmath(g,'SUBTRACT',e1,t),981.),k); z=N('ShaderNodeCombineXYZ'); L(fall,z.inputs[2]); p=gvec(g,'ADD',gvec(g,'ADD',named(g,'c0'),gvec(g,'SCALE',named(g,'v0'),e1)),z.outputs[0])
    r=gmath(g,'MULTIPLY',F('rad'),gmath(g,'MINIMUM',1.,gmath(g,'MULTIPLY',gmath(g,'SUBTRACT',1.,gmath(g,'DIVIDE',t,F('life'))),2.2))); x=N('ShaderNodeSeparateXYZ'); L(p,x.inputs[0]); ok=gmath(g,'MULTIPLY',on,gmath(g,'MULTIPLY',gmath(g,'GREATER_THAN',x.outputs[2],F('zf')),gmath(g,'MULTIPLY',lens(g,p,F('rad'),60.),gmath(g,'GREATER_THAN',r,vox*.75))))
    st=N('GeometryNodeStoreNamedAttribute'); st.data_type='FLOAT'; st.domain='POINT'; st.inputs['Name'].default_value='r'; L(i.outputs[0],st.inputs['Geometry']); L(r,next(s for s in st.inputs if s.name=='Value' and s.enabled)); d=N('GeometryNodeDeleteGeometry'); d.domain='POINT'; sp=N('GeometryNodeSetPosition'); L(st.outputs[0],d.inputs['Geometry']); L(gmath(g,'LESS_THAN',ok,.5),d.inputs['Selection']); L(d.outputs[0],sp.inputs['Geometry']); L(p,sp.inputs['Position'])
    mp=N('GeometryNodeMeshToPoints'); L(sp.outputs[0],mp.inputs['Mesh']); L(F('r'),mp.inputs['Radius']); s=N('GeometryNodePointsToSDFGrid'); L(mp.outputs[0],s.inputs['Points']); L(F('r'),s.inputs['Radius']); s.inputs['Voxel Size'].default_value=vox; q=s.outputs[0]
    def step(kind,**kw):
        nonlocal q
        m=N(kind); L(q,m.inputs['Grid']); [setattr(m.inputs[a.replace('_',' ')],'default_value',b) for a,b in kw.items()]; q=m.outputs[0]
    if close: step('GeometryNodeSDFGridOffset',Distance=close*vox); step('GeometryNodeSDFGridMean',Width=1,Iterations=mean); step('GeometryNodeSDFGridOffset',Distance=-close*vox*.92)
    else: step('GeometryNodeSDFGridMean',Width=1,Iterations=mean)
    m=N('GeometryNodeGridToMesh'); L(q,m.inputs['Grid']); m.inputs['Threshold'].default_value=0.; sm=N('GeometryNodeSetShadeSmooth'); L(m.outputs[0],sm.inputs[0]); mt=N('GeometryNodeSetMaterial'); L(sm.outputs[0],mt.inputs['Geometry']); mt.name='Mat'; L(mt.outputs[0],o.inputs[0]); return g
def liquid(name,f0,c0,v0,t0,rad,life,kd,mat,vox,where='Splashes',slow=1.,floor=0.,close=1.5,mean=2,secs=2.,shadow=False):
    n=len(c0); me=bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co',np.asarray(c0,np.float32).ravel()); B=lambda x:np.broadcast_to(np.asarray(x,np.float32),(n,)).copy()
    for k,x in dict(c0=np.asarray(c0),v0=np.asarray(v0),t0=B(f0+np.asarray(t0)*24*slow),fps=B(24.*slow),rad=B(rad),life=B(life),kd=B(kd),zf=B(floor)).items(): fattr(me,k,x)
    me.materials.append(mat); o=bpy.data.objects.new(name,me); coll(where).objects.link(o); g=_tree(vox,close,mean)
    if g.nodes['Mat'].inputs['Material'].default_value not in (None,mat): g=g.copy(); g.name=name+'_Tree'
    g.nodes['Mat'].inputs['Material'].default_value=mat; o.modifiers.new('Melt','NODES').node_group=g; o.visible_shadow=shadow
    for h,f in ((True,f0-1),(False,f0),(True,f0+round(secs*24*slow))): o.hide_render=h; o.keyframe_insert('hide_render',frame=int(f))
    return o
def crown(r,H,R,rad,d=(1,0),lean=0.,fingers=14,secs=.35,nth=380,ns=60,ragged=1.,pull=.34,front=0.):
    """a crown of water: start points, speeds, times. H,R = height and radius, fingers = how many points it pulls out into,
    front = how much lower it stays in the direction d (so a face behind it can be seen)"""
    up=math.sqrt(2*981*H)*1.10; th=(np.arange(nth)/nth*2*math.pi)[None]+r.uniform(-.4,.4,(ns,nth))*2*math.pi/nth; s=(np.arange(ns)/ns)[:,None]+r.uniform(-.4,.4,(ns,nth))/ns; s=np.clip(s,0,1); fc=np.sort((np.arange(fingers)+r.uniform(-.32,.32,fingers)*(1.9 if ragged>1.2 else 1.))/fingers*2*math.pi); fh=r.uniform(.45,1.,fingers) if ragged<1.2 else r.uniform(.05,1.,fingers)**1.3; D=(th[...,None]-fc+math.pi)%(2*math.pi)-math.pi; j=np.abs(D).argmin(-1); dn=np.take_along_axis(D,j[...,None],-1)[...,0]; w=2*math.pi/fingers; fg=np.exp(-(dn/(w*.26))**2)*fh[j]
    low=sum(np.sin(th*k+r.random()*6.28)/k**.6 for k in (1,2,3,5))*.10*min(ragged,1.25); sp=up*(1-.70*s**.85)*(.70+low+pull*fg*(1-s)); a=th-dn*min(.62,pull*1.5)*(1-s)**1.3; e=np.radians(60+16*s+5*np.sin(th*3+1)); side=1+.55*lean*np.cos(a-math.atan2(d[1],d[0])); sp=np.minimum(sp,up*(1-.70*s**.85)*1.10); sp=sp*(1-front*np.exp(-(((a-math.atan2(d[1],d[0])+math.pi)%(2*math.pi)-math.pi)/.62)**2)); sp=sp*side/np.sin(np.radians(66)); t0=s*secs*.62; rr=R*(.62+.30*s)
    V=np.stack([np.cos(a)*np.cos(e)*sp,np.sin(a)*np.cos(e)*sp,np.sin(e)*sp],-1); V[...,0]+=d[0]*lean*sp*.30; V[...,1]+=d[1]*lean*sp*.30; P=np.stack([rr*np.cos(a),rr*np.sin(a),0*a],-1)+r.normal(0,rad*.18,(ns,nth,3))
    no=sum(np.sin(th*k+s*q+r.random()*6.28) for k,q in ((7,9),(11,-14),(17,21),(4,17)))/4; life=secs*(1.45+1.25*no*ragged+.8*fg-.35*s); q=rad*(.80+.45*fg*(1-s)+.25*no); return P.reshape(-1,3),V.reshape(-1,3),t0.ravel(),np.maximum(q,rad*.5).ravel(),np.maximum(life,secs*.35).ravel()
