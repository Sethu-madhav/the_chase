"""blender -b pond.blend --python pond_2_stills.py -- <outdir> <samples> view..."""
import bpy,sys
from mathutils import Vector as V
a=sys.argv[sys.argv.index('--')+1:]; out,sp=a[0],int(a[1]); sc=bpy.context.scene; cam=bpy.data.objects['Cam']; H=V((70,-235,0))
sc.render.engine='BLENDER_EEVEE'; sc.eevee.taa_render_samples=sp; sc.view_settings.view_transform='Standard'; sc.render.resolution_x=1280; sc.render.resolution_y=720; sc.render.resolution_percentage=100; sc.eevee.use_raytracing=True; sc.eevee.shadow_pool_size='1024'; sc.eevee.ray_tracing_options.resolution_scale='1'
W=bpy.data.materials['Water2'].node_tree.nodes; P=V((-88,-385,0))
#        camera, aim, lens, f-stop (0 = all sharp)
VW={'hero':(H+V((-36,-84,62)),H+V((0,0,8)),54,.022),'small':(V((-236,-508,42)),V((-206,-394,6)),46,.03),'cattail':(V((-250,-330,74)),V((-350,-40,84)),36,0),'wide':(V((-190,-700,125)),V((0,-150,28)),30,0),
    'path':(V((-250,-545,88)),V((10,-300,0)),32,0),'hide':(V((130,-150,64)),V((318,118,98)),36,0),'eyes':(V((222,-19,92)),V((318,118,111)),58,0),'fern':(V((-560,-46,86)),V((-500,82,26)),44,0),'broad':(V((96,-92,70)),V((146,34,22)),46,0),'mud':(V((300,-86,112)),V((300,24,6)),34,0),'bank':(V((-120,-420,120)),V((330,90,70)),32,0),
    'vines':(V((-120,-330,112)),V((-268,70,186)),27,0),'vineclose':(V((-196,-96,196)),V((-262,44,214)),44,0),'moss':(V((-318,-22,318)),V((-348,86,268)),46,0),'beard':(V((-236,-70,236)),V((-292,62,238)),52,0),'roots':(V((-560,-6,72)),V((-450,118,46)),32,0),
    'forest':(V((-1010,-70,118)),V((-925,420,150)),22,0),'giant':(V((-930,118,64)),V((-815,330,74)),25,0),'bark':(V((-872,176,168)),V((-822,330,164)),46,.16),'stilt':(V((-1170,70,52)),V((-1148,310,84)),25,0),'fork':(V((-600,235,96)),V((-645,500,140)),25,0),'pale':(V((-975,372,92)),V((-985,560,122)),25,0),'run':(V((-1440,215,56)),V((-820,420,100)),22,0),
    'log':(V((-440,300,82)),V((-150,440,82)),23,0),'logunder':(V((-345,484,26)),V((-120,432,62)),22,0),'logend':(V((-330,120,112)),V((-190,235,98)),30,0),'logroots':(V((-330,610,112)),V((-100,650,92)),26,0),'smash':(V((-470,290,88)),V((-170,440,86)),23,0),'smashed':(V((-452,475,165)),V((-215,440,22)),20,0),'broken':(V((-268,392,92)),V((-165,320,66)),30,0),
    'swing':(V((-1480,30,104)),V((-1574,260,150)),20,0),'handle':(V((-1512,100,146)),V((-1580,242,152)),32,0),'claws':(V((-1905,265,135)),V((-1640,420,0)),25,0),'swingtop':(V((-1800,-40,70)),V((-1560,260,280)),20,0),
    'sink':(P+V((-20,-108,62)),P+V((0,2,-3)),42,0)}
def tiger():                                         # borrowed only to test the hiding spot
    if bpy.data.objects.get('Tiger_Rig'): return
    import os,math
    with bpy.data.libraries.load(os.path.abspath(os.path.join(os.path.dirname(__file__),'../assets/tiger/tiger.blend'))) as (f,t): t.objects=[o for o in f.objects if o.startswith('Tiger')]; t.actions=['Walk']
    for o in t.objects: sc.collection.objects.link(o)
    arm=bpy.data.objects['Tiger_Rig']; ac=t.actions[0]; arm.animation_data.action=ac; arm.animation_data.action_slot=ac.slots[0]; E=V(sc['eyes']); d=(H-E); h=math.atan2(-d.y,-d.x); arm.rotation_mode='XYZ'; arm.rotation_euler=(0,0,h); arm.location=(0,0,0); sc.frame_set(12); bpy.context.view_layer.update()
    b=bpy.data.objects['Tiger_Body']; e=b.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); u=b.data.uv_layers['UVMap'].data; idx={b.data.loops[l].vertex_index for p in b.data.polygons for l in p.loop_indices if .485<u[l].uv.x<.575 and u[l].uv.y<.085}
    c=sum((arm.matrix_world@e.vertices[i].co for i in idx),V())/len(idx); arm.location=E-c+V((-d.x,-d.y,0)).normalized()*16; print('tiger eyes at height',round(c.z),'feet offset',round((E-c).z))
for v in a[2:]:
    n,_,k=v.partition(':')
    if k=='tiger': tiger(); sc.frame_set(12)
    if n in ('smash','smashed','broken') and not sc.get('burst'):
        import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from log_burst import burst; burst(100); sc['burst']=1
    fr={'smash':107,'smashed':178,'broken':178}.get(n,12 if k=='tiger' else 1)
    for m,h in (('SkidMud_Clean',n=='claws'),('SkidMud_Clawed',n!='claws')):
        if m in bpy.data.objects: bpy.data.objects[m].hide_render=h
    c,t,l,f=VW[n]; cam.location=c; cam.rotation_euler=(t-c).to_track_quat('-Z','Y').to_euler(); cam.data.lens=l; cam.data.dof.use_dof=f>0; cam.data.dof.focus_distance=(t-c).length; cam.data.dof.aperture_fstop=f or 2.8
    s=float(k or 0) if k!='tiger' else 0.; o=bpy.data.objects['StepPad_2']; o['sink']=s; o.update_tag(); W['RingAmp0'].outputs[0].default_value=0
    if s>0: r=W['Ring0']; r.inputs[0].default_value,r.inputs[1].default_value,r.inputs[2].default_value=P.x,P.y,26+34*s; W['RingAmp0'].outputs[0].default_value=2.2*s
    sc.frame_set(fr); bpy.context.view_layer.update(); sc.render.filepath=f'{out}/{n}{k}.png'; bpy.ops.render.render(write_still=True)
