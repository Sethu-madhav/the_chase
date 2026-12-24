"""Hands her things over. Each call can be keyed: f = frame, blend = frames the hand-over takes.
spear('back'|'hand'|'free',f)    lily('pond'|'hand'|'hair'|'free'|'off',f)    lily_at(place,f) puts a growing flower on the water    blow(f0,wind) lets the lily fly off her headband"""
import bpy,math,numpy as np
from mathutils import Matrix,Vector,Euler
D=bpy.data.objects
def _key(o,path,v,f,blend=0,const=False):
    """v from frame f on; the change starts blend frames earlier"""
    own,p=(o.path_resolve(path.rsplit('.',1)[0]),path.rsplit('.',1)[1]) if '.' in path else (o,path)
    if f is None: setattr(own,p,v); return
    if blend: own.keyframe_insert(p,frame=f-blend)
    elif not isinstance(v,bool): own.keyframe_insert(p,frame=f-1)
    setattr(own,p,v); own.keyframe_insert(p,frame=f)
def _follow(o,who,f,blend):
    for c in o.constraints: _key(o,f'constraints["{c.name}"].influence',1. if c.name==who else 0.,f,blend)
def spear(state,f=None,blend=0):
    o=D['Girl_Spear']
    for q in (o,*o.children): q.hide_render=q.hide_viewport=False
    _follow(o,{'back':'OnBack','hand':'InHand'}.get(state),f,blend)
def take(f,settle=10):
    """her right hand closes on the spear at frame f, wherever it is, and slides to the normal grip while it swings round"""
    sc=bpy.context.scene; o=D['Girl_Spear']; e=D['Spear_Hand']; arm=e.parent; grip=e.get('grip') or [x for r_ in e.matrix_basis for x in r_]; e['grip']=grip; sc.frame_set(f); b=arm.pose.bones[e.parent_bone]; now=(arm.matrix_world@b.matrix@Matrix.Translation((0,b.length,0))).inverted()@o.matrix_world; e.rotation_mode='QUATERNION'
    for m,at in ((now,f),(Matrix([grip[i:i+4] for i in range(0,16,4)]),f+settle)): e.matrix_basis=m; [e.keyframe_insert(p,frame=at) for p in ('location','rotation_quaternion','scale')]
    _follow(o,'InHand',f,0)
def lily(state,f=None,blend=0):
    o=D['Girl_Lily']; off=state=='off'
    for p in ('hide_render','hide_viewport'): _key(o,p,off,f)
    if off: return o
    _follow(o,{'hair':'InHair','hand':'InHand'}.get(state),f,blend); K=o.data.shape_keys.key_blocks
    for n,v in (('InPond',float(state=='pond')),('Tucked',float(state=='hair'))): K[n].value=v if f is None else K[n].value; f is None or _key(K[n],'value',v,f,blend)
    return o
def lily_at(loc,f=None,scale=.75,tilt=(.10,-.06)):
    """growing in the pond at loc (scene units); same size as in her hair"""
    o=D['Girl_Lily']; lily('pond',f); M=Matrix.LocRotScale(Vector(loc),Euler((*tilt,0)),Vector((scale,)*3)); o.parent=None; o.matrix_basis=M
    if f is not None: [o.keyframe_insert(p,frame=f) for p in ('location','rotation_euler','scale')]
    return o
def blow(f0,wind=(-420,120,150),n=60,floor=None,fps=24.):
    """from frame f0 the lily leaves the headband, tumbles on the wind and sinks; returns where it ends"""
    sc=bpy.context.scene; o=D['Girl_Lily']; sc.frame_set(f0); M=D['Lily_Hair'].matrix_world.copy(); l,q,s=M.decompose(); o.parent=None; o.rotation_mode='QUATERNION'; p=np.array(l); w=np.array(wind,float); v=w*.35; ax=Vector((.35,-.8,.5)).normalized(); K=o.data.shape_keys.key_blocks; lily('hair',f0-1); lily('free',f0); an=0.
    for i in range(n+1):
        t=i/fps; o.location=p; o.rotation_quaternion=(Matrix.Rotation(an,3,ax).to_quaternion()@q); o.scale=s; [o.keyframe_insert(x,frame=f0+i) for x in ('location','rotation_quaternion','scale')]; K['Flutter'].value=.9*math.exp(-t*1.1)*math.sin(i*2.1); K['Flutter'].keyframe_insert('value',frame=f0+i)
        g=math.exp(-t/.55); v=v+((w*g-v)*2.6+np.array([0,0,-150.*(1-g*.7)])+np.array([26*math.sin(t*7),34*math.cos(t*5.3),0]))/fps; p=p+v/fps; an+=(9.*g+2.2)/fps
        if floor is not None and p[2]<floor: p[2]=floor; v=v*np.array([.8,.8,0]); an*=.9
    return p
