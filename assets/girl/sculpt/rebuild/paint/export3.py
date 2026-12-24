# SCULPT=<repo>/assets/girl/sculpt must be set
# blender -b -P export3.py -- full|light : puts the paint on the finished model. The mesh points are never touched.
import bpy,sys,os,numpy as np
sys.path.insert(0,'.'); ver=sys.argv[sys.argv.index('--')+1]; D=os.path.join(os.environ['SCULPT'],''); out=D+f'girl_painted_{ver}'; T=os.path.abspath(f'tx/{ver}')+'/'
bpy.ops.wm.open_mainfile(filepath=D+f'girl_parts_{ver}.blend'); BR=['Braid_L_Front','Braid_L_Side','Braid_R_Front','Braid_R_Side']
PART={'Skirt':'Skirt','Hair_Back':'Hair','Spear':'Spear','Eye_L':'Eyes','Eye_R':'Eyes',**{b:'Braids' for b in BR}}; lin=lambda c:tuple((v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4) for v in (x/255 for x in c))
def img(f,data=False): i=bpy.data.images.load(T+f); i.name=f.rsplit('.',1)[0]; i.colorspace_settings.name='Non-Color' if data else 'sRGB'; i.pack(); i.filepath='//'+f; return i
mats={}
for p in('Head','Body','Skirt','Hair','Braids','Eyes','Spear'):
    m=bpy.data.materials.new('Paint_'+p); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']; nd=lambda t,x,y,n: (lambda q:(setattr(q,'location',(x,y)),setattr(q,'label',n),setattr(q,'name',n),q)[-1])(nt.nodes.new(t)); c=nd('ShaderNodeTexImage',-900,320,'Colour'); c.image=img(p+'_color.jpg'); r=nd('ShaderNodeTexImage',-900,-320,'Roughness and metal'); r.image=img(p+'_rough.jpg',True); s=nd('ShaderNodeSeparateColor',-560,-320,'Split'); nt.links.new(r.outputs['Color'],s.inputs[0]); nt.links.new(s.outputs['Green'],b.inputs['Roughness']); nt.links.new(s.outputs['Blue'],b.inputs['Metallic'])
    if p in('Head','Body'):
        g=nd('ShaderNodeTexImage',-900,20,'Gold lines (white = gold)'); g.image=img(p+'_gold.png',True); a=nd('ShaderNodeAttribute',-900,-180,'Gold lines on/off'); a.attribute_type='OBJECT'; a.attribute_name='gold_lines'; k=nd('ShaderNodeMath',-560,0,'Gold amount'); k.operation='MULTIPLY'; nt.links.new(g.outputs['Color'],k.inputs[0]); nt.links.new(a.outputs['Fac'],k.inputs[1]); x=nd('ShaderNodeMix',-300,260,'Gold colour'); x.data_type='RGBA'; x.inputs[7].default_value=(*lin((236,182,100)),1); nt.links.new(k.outputs[0],x.inputs[0]); nt.links.new(c.outputs['Color'],x.inputs[6]); nt.links.new(x.outputs[2],b.inputs['Base Color'])
    else: nt.links.new(c.outputs['Color'],b.inputs['Base Color'])
    b.inputs['Specular IOR Level'].default_value=.5 if p=='Eyes' else .22
    b.location=(0,0); mats[p]=m
from eyeuv import uvof
for o in [o for o in bpy.data.objects if o.type=='MESH']:
    me=o.data; n=o.name; nl=len(me.loops); f=np.empty(nl,np.int32); me.loops.foreach_get('vertex_index',f)
    if n.startswith('Eye'): v=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)[:,[0,2,1]]*[1,1,-1]; uv=uvof(v-(v.max(0)+v.min(0))/2,1 if n=='Eye_L' else -1)[f]; head=None
    elif ver=='full': u=np.load(f'pt/uv_{n}.npz'); assert (u['F'].ravel()==f).all(); uv=u['uv'].reshape(-1,2).astype(np.float64); head=u['part']
    else:
        u=np.load(f'pt/luv0_{n}.npz'); assert (u['F'].ravel()==f).all(); head=u['part']; uv=u['uv'].astype(np.float64)
        if n=='Girl': uv[~head]=np.load('pt/luv_Body.npz')[n]; uv[head]=np.load('pt/luv_Head.npz')[n]
        else: uv=np.load(f'pt/luv_{PART[n]}.npz')[n].astype(np.float64)
        uv=uv.reshape(-1,2)
    if n in BR: q=BR.index(n); uv=uv*.5+[.5*(q%2),.5*(q//2)]
    l=me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',(np.round(uv*65536)/65536).astype(np.float32).ravel()); me.materials.clear()
    if n=='Girl': me.materials.append(mats['Head']); me.materials.append(mats['Body']); me.polygons.foreach_set('material_index',np.where(head,0,1).astype(np.int32)); o['gold_lines']=1.0; o.id_properties_ui('gold_lines').update(min=0.,max=1.,soft_min=0.,soft_max=1.,description='1 = gold face, neck and shoulder lines on, 0 = off')
    else: me.materials.append(mats[PART[n]])
    me.update()
if (m:=bpy.data.materials.get('Clay')) and not m.users: bpy.data.materials.remove(m)
sc=bpy.context.scene; sc.view_settings.view_transform='Standard'                              # shows the paint in its true colours
for s in bpy.data.screens:
    for a in s.areas:
        for q in a.spaces:
            if q.type=='VIEW_3D': q.shading.type='MATERIAL'
pf=bpy.context.preferences.filepaths; pf.use_file_compression=True; pf.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=out+'.blend',compress=True); print('SAVED',os.path.getsize(out+'.blend')//1024//1024,'MB')
for p,m in mats.items():                                                                       # the .glb gets one ready picture (gold lines included)
    nt=m.node_tree; c=nt.nodes['Colour']; c.image=img(p+'_glb.jpg'); nt.links.new(c.outputs['Color'],nt.nodes['Principled BSDF'].inputs['Base Color'])
bpy.ops.export_scene.gltf(filepath=out+'.glb',export_format='GLB',export_yup=True,export_image_format='AUTO'); print('SAVED glb',os.path.getsize(out+'.glb')//1024//1024,'MB')
