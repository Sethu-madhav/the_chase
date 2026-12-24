"""Shared by the portrait (herolight.py) and the film shots (heroshot.py): what her skin, eyes, hair, cloth and metal are made of, and how a picture leaves Cycles."""
import bpy,os,math,numpy as np; import angular as AN; import OpenImageIO as oiio
D=bpy.data
L=lambda *c:tuple((v/255)**2.2 for v in c); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
GC=dict(Face_Eye=4,Face_Brow=2,Face_Lash=3,Face=1,Scarf=6,Body=1,Brows=2,Lash=3,Eye=4,Hair=5,Top=15,Headband=7,Wrap=8,Skirt=9,Shorts=9,Lily=10,SpearTip=12,SpearLoops=13,Spear=11,Beads=14); gcls=lambda n:next((v for k,v in GC.items() if k in n),13)
def skin(R):
    """colour zones of a painted face: light forehead, red middle, cooler jaw and temples, plum lips and lids"""
    x,y,z=R.T; a=np.abs(x); f=ss(4,10,z)*ss(157,161,y); G=lambda cx,cy,rx,ry:np.exp(-((a-cx)/rx)**2-((y-cy)/ry)**2)*f; C=np.tile(np.array(L(188,130,106)),(len(R),1)); 
    def mix(m,c,k): C[:]=C*(1-(m*k)[:,None])+np.array(L(*c))*(m*k)[:,None]
    mix(ss(182,188,y)*f,(206,154,128),.5); mix(G(6.6,172.2,4.2,3.2),(192,96,80),.55); mix(G(0,173.2,2.6,2.6),(196,96,78),.5); mix(ss(166,160,y)*f,(168,108,98),.55); mix(ss(7.5,11,a)*f,(158,104,98),.50); mix(np.exp(-((a-12.5)/2.5)**2-((y-174)/5)**2)*ss(-6,0,z)*ss(9,4,z),(196,84,72),.7)
    mix(G(5.6,179.6,4.2,1.7),(116,50,60),.82); mix(G(5.8,175.1,3.4,1.1),(146,78,88),.62); mix(G(2.7,178.6,1.3,2.2),(120,50,54),.62); mix(np.exp(-((a-.2)/1.2)**2-((y-164.6)/.8)**2)*f,(150,84,78),.5)
    my=167.75-.10*np.cos(a*1.2)-.018*a*a; t=np.clip(1-(a/3.75)**2,0,1); up=1.10*t**.62*(1-.22*np.exp(-(a/.45)**2)); lo=1.38*t**.72; d=y-my; mix(ss(.16,-.10,d-up)*(d>-.05)*(t>0)*f,(126,48,66),.90); mix(ss(.16,-.10,-d-lo)*(d<=.05)*(t>0)*f,(168,74,86),.86)
    b=np.clip(((x+4.2)/.3).astype(int),0,27); k=(a<4.1)&(np.abs(d)<2.2)&(f>.2); zf=np.full(28,-99.); np.maximum.at(zf,b[k],z[k]); mix(((a<3.5)&(np.abs(y-my)<1.7)&(z>2)).astype(float)*ss(1.1,2.,zf[b]-z)*ss(3.5,3.1,a),(38,12,18),1.); return C
def eyemap(n):
    """the painted eye seen from the front, +-3.3 cm: cool white with blood-warm corners, amber iris with a dark ring and a light lower half"""
    y,x=np.mgrid[0:n,0:n]/(n-1)*6.6-3.3; r=np.hypot(x,y); an=np.arctan2(y,x); rng=np.random.default_rng(4); C=np.tile(np.array(L(226,220,222)),(n,n,1)); mx=lambda m,c:C.__setitem__(slice(None),C*(1-m[...,None])+np.array(L(*c))*m[...,None]); mx(ss(1.7,3.1,np.abs(x))*.6,(206,140,132)); mx(ss(.2,2.,y)*.55,(126,118,150)); RI=1.40; fib=sum(np.sin(an*k+rng.uniform(0,6.28)+r*w)*a for k,w,a in((23,2.,.35),(41,-3.,.3),(67,1.,.22),(11,1.5,.3)))
    mx(ss(RI+.07,RI-.07,r),(74,44,28)); mx(ss(RI,RI-.1,r)*np.clip(.5+.5*fib,0,1)*ss(.6,1.,r)*.7,(138,88,52)); mx(ss(RI,RI-.15,r)*ss(.5,-1.1,y)*ss(.62,.8,r)*.75,(206,146,86)); mx(np.exp(-((r-.82)/.16)**2)*.6,(120,66,36)); mx(np.exp(-((r-RI+.02)/.17)**2)*.9,(38,26,30)); mx(ss(.3,1.3,y)*ss(RI+.05,RI-.05,r)*.6,(40,26,34)); mx(ss(.74,.64,r),(12,8,12)); return np.dstack([C,np.ones((n,n))])
def strands(v,me):
    ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); gap=ed[:,1]-ed[:,0]; g=np.abs(gap); far=(g>=8)&(g!=9); ed,s=ed[far],np.sign(gap[far])[:,None]; d=(v[ed[:,1]]-v[ed[:,0]])*s; t=np.stack([np.bincount(ed.ravel(),np.repeat(d[:,j],2),minlength=len(v)) for j in range(3)],1); return (t/np.maximum(np.linalg.norm(t,axis=1),1e-6)[:,None]).astype(np.float32)
def fibres(v,R,me,rng,dens=1.):
    """real hairs inside every sculpted lock: paths (n,K,3), rest, thickness"""
    ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2); lab=np.arange(len(v))
    from collections import defaultdict
    st=np.zeros(len(v)+1,bool); lo,hi=ed.min(1),ed.max(1); cov=np.zeros(len(v)+1,int); np.add.at(cov,lo,1); np.add.at(cov,hi,-1); br=np.flatnonzero(np.cumsum(cov)[:len(v)]==0)+1; A0=np.r_[0,br[:-1]]; out=[]
    g=hi-lo; o_=np.argsort(lo); lo,g=lo[o_],g[o_]
    for a,b in zip(A0,br):
        i,j=np.searchsorted(lo,[a,b]); m=int(g[i:j].max()) if j>i else 0; n=b-a
        if m<5 or n%m or n//m<8: continue
        q=v[a:b].reshape(n//m,m,3); r_=R[a:b].reshape(n//m,m,3); c=q.mean(1,keepdims=True); K=30; k=n//m; wd=np.linalg.norm(q-c,axis=2).max(); num=max(4,int(np.clip(wd*wd*26+wd*44,5,170)*(3 if k>60 else 1)*dens))
        if k>60: K=min(k,90)
        t=np.linspace(0,k-1,K); i0=np.minimum(t.astype(int),k-2); f=(t-i0)[:,None]; an=rng.random(num)*m; j0=an.astype(int)%m; j1=(j0+1)%m; h=(an%1)[None,:,None]; rho=np.sqrt(rng.uniform(.25,1.12,num))[None,:,None]
        rim=q[:,j0]*(1-h)+q[:,j1]*h; p=c+(rim-c)*rho; p=p[i0]*(1-f[...,None])+p[i0+1]*f[...,None]; u=np.linspace(0,1,K)[:,None,None]; fly=(rng.random(num)<.07)[None,:,None]*rng.uniform(.6,2.,num)[None,:,None]; ph=rng.uniform(0,6.28,(1,num,3)); p=p+np.sin(u*rng.uniform(4,11,(1,num,1))+ph)*(.05+.10*u+.55*fly*u)*wd**.5*(.35 if k>60 else 1); L_=np.ones(num); rr=r_[i0].mean(1)[:,None]*np.array([0,1.,1.])+(an*.4)[None,:,None]*np.array([1.,0,0])+np.array([500. if k>60 else 0.,0,0])
        out.append((p.transpose(1,0,2).astype(np.float32),np.broadcast_to(rr,p.shape).transpose(1,0,2).astype(np.float32),rng.uniform(.55,1.15,num)))
    return out
def passes(vl):
    if 'Id' in vl.aovs: return
    for k in ('Rs','Tg','Co','Ao','Mk'): x=vl.aovs.add(); x.name=k; x.type='COLOR'
    x=vl.aovs.add(); x.name='Id'; x.type='VALUE'
def mat(name,c):
    m=D.materials.new('H_'+name); m.use_nodes=True; t=m.node_tree; n=lambda k,**p:(lambda x:([setattr(x,a,b) for a,b in p.items()],x)[1])(t.nodes.new(k)); K=t.links.new; b=t.nodes['Principled BSDF']; at=lambda k:n('ShaderNodeAttribute',attribute_name=k)
    def aov(k,s): y=n('ShaderNodeOutputAOV'); y.aov_name=k; K(s,y.inputs['Value' if k=='Id' else 'Color'])
    aov('Rs',at('rest').outputs['Vector']); aov('Tg',at('tan').outputs['Vector']); aov('Id',n('ShaderNodeObjectInfo').outputs['Object Index']); S=lambda k,v:setattr(b.inputs[k],'default_value',v)
    def mixc(f,a_,b_): q=n('ShaderNodeMix',data_type='RGBA'); [K(v,q.inputs[k]) if hasattr(v,'node') else setattr(q.inputs[k],'default_value',v) for k,v in(('Factor',f),('A',a_),('B',b_))]; return q.outputs['Result']
    def bump(scale,dist,det=4,stretch=None):
        no=n('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=scale; no.inputs['Detail'].default_value=det; q=n('ShaderNodeMapping'); K(at('rest').outputs['Vector'],q.inputs[0]); q.inputs['Scale'].default_value=stretch or (1,1,1); K(q.outputs[0],no.inputs['Vector']); bp=n('ShaderNodeBump'); bp.inputs['Distance'].default_value=dist; K(no.outputs[0],bp.inputs['Height']); K(bp.outputs[0],b.inputs['Normal']); return no.outputs[0]
    if c==1: K(at('paint').outputs['Color'],b.inputs['Base Color']); S('Subsurface Weight',.35); S('Subsurface Radius',(1.,.42,.28)); S('Subsurface Scale',.45); S('Roughness',.46); S('Specular IOR Level',.42); bump(1.1,.035,6)
    elif c in(2,3): S('Base Color',(*L(44,22,24),1)); S('Roughness',.55)
    elif c==4:
        im=D.images.new('eye',512,512,float_buffer=True); im.colorspace_settings.name='Non-Color'; im.pixels.foreach_set(eyemap(512).astype(np.float32).ravel()); im.pack(); tx=n('ShaderNodeTexImage',image=im,extension='EXTEND'); q=n('ShaderNodeMapping'); q.inputs['Scale'].default_value=(1/6.6,1/6.6,0); q.inputs['Location'].default_value=(.5,.5-177.54/6.6,0); ab=n('ShaderNodeVectorMath',operation='SUBTRACT'); sg=n('ShaderNodeVectorMath',operation='SIGN'); sx=n('ShaderNodeVectorMath',operation='MULTIPLY'); sx.inputs[1].default_value=(5.645,0,0); K(at('rest').outputs['Vector'],sg.inputs[0]); K(sg.outputs[0],sx.inputs[0]); K(at('rest').outputs['Vector'],ab.inputs[0]); K(sx.outputs[0],ab.inputs[1]); K(ab.outputs[0],q.inputs[0]); K(q.outputs[0],tx.inputs[0]); K(tx.outputs[0],b.inputs['Base Color']); K(tx.outputs[0],b.inputs['Emission Color']); S('Emission Strength',.16); S('Roughness',.12); S('Specular IOR Level',.5)
    elif c==5:
        S('Base Color',(*L(40,22,28),1)); S('Roughness',.7); S('Specular IOR Level',.2)
        if name=='hairs':
            h=n('ShaderNodeBsdfHairPrincipled'); h.model='CHIANG'; h.parametrization='COLOR'; ra=n('ShaderNodeHairInfo'); K(mixc(ra.outputs['Random'],(*L(62,34,40),1),(*L(118,70,64),1)),h.inputs['Color']); h.inputs['Roughness'].default_value=.38; h.inputs['Radial Roughness'].default_value=.55; h.inputs['Random Roughness'].default_value=.1; K(h.outputs[0],next(q for q in t.nodes if q.type=='OUTPUT_MATERIAL').inputs['Surface'])
    elif c==6:
        no=bump(.9,.10,5,(1.,1.,1.)); K(mixc(no,(*L(140,14,26),1),(*L(184,26,36),1)),b.inputs['Base Color']); S('Roughness',.82); S('Sheen Weight',.15); S('Sheen Tint',(*L(255,150,140),1))
    elif c==7:
        co=at('col').outputs['Color']; sp=n('ShaderNodeSeparateColor'); K(co,sp.inputs[0]); mr=n('ShaderNodeMapRange'); mr.inputs[1].default_value,mr.inputs[2].default_value=.16,.34; K(sp.outputs[1],mr.inputs[0]); K(mixc(mr.outputs[0],(*L(112,20,30),1),(*L(255,204,112),1)),b.inputs['Base Color']); K(mr.outputs[0],b.inputs['Metallic']); S('Roughness',.38); bump(2.2,.06,4)
    elif c==10:
        mixr=n('ShaderNodeVectorMath',operation='LENGTH'); mp=n('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(1,1,0); K(at('rest').outputs['Vector'],mp.inputs[0]); K(mp.outputs[0],mixr.inputs[0]); mr=n('ShaderNodeMapRange'); mr.inputs[1].default_value,mr.inputs[2].default_value=1.5,8.; K(mixr.outputs['Value'],mr.inputs[0]); c_=mixc(mr.outputs[0],(*L(250,226,206),1),(*L(226,70,132),1)); sz=n('ShaderNodeSeparateXYZ'); K(at('rest').outputs['Vector'],sz.inputs[0]); m2=n('ShaderNodeMapRange'); m2.inputs[1].default_value,m2.inputs[2].default_value=-1.4,-.5; K(sz.outputs[2],m2.inputs[0]); c_=mixc(m2.outputs[0],(*L(126,140,84),1),c_); K(c_,b.inputs['Base Color']); S('Subsurface Weight',.25); S('Subsurface Radius',(1.,.5,.6)); S('Subsurface Scale',.5); S('Roughness',.5); K(c_,b.inputs['Emission Color']); S('Emission Strength',.05)
    elif c==11: S('Base Color',(*L(126,84,66),1)); S('Roughness',.55); bump(1.6,.12,5,(3,.2,3))
    elif c==12: S('Base Color',(*L(150,152,168),1)); S('Roughness',.35); S('Metallic',.4); bump(.5,.5,3)
    elif c==14: S('Base Color',(*L(240,226,200),1)); S('Roughness',.28)
    elif c==8: K(mixc(bump(2.,.12,4),(*L(110,88,76),1),(*L(160,136,116),1)),b.inputs['Base Color']); S('Roughness',.85)
    elif c==9: K(mixc(bump(.35,.5,5,(1.,.45,1.)),(*L(140,114,88),1),(*L(196,170,136),1)),b.inputs['Base Color']); S('Roughness',.9)
    elif c==15: K(mixc(bump(.7,.22,5),(*L(124,44,42),1),(*L(172,78,66),1)),b.inputs['Base Color']); S('Roughness',.88)
    else: K(mixc(bump(1.2,.10,5),(*L(72,48,40),1),(*L(120,84,64),1)),b.inputs['Base Color']); S('Roughness',.45)
    if c==1:
        aov('Mk',at('mask').outputs['Color']); ao=n('ShaderNodeAmbientOcclusion'); ao.inputs['Distance'].default_value=5.; ao.samples=1; aov('Ao',ao.outputs['Color'])
        ge=n('ShaderNodeNewGeometry'); bk=n('ShaderNodeBsdfDiffuse'); bk.inputs[0].default_value=(*L(30,8,14),1); ms=n('ShaderNodeMixShader'); K(ge.outputs['Backfacing'],ms.inputs[0]); K(b.outputs[0],ms.inputs[1]); K(bk.outputs[0],ms.inputs[2]); K(ms.outputs[0],next(q for q in t.nodes if q.type=='OUTPUT_MATERIAL').inputs['Surface'])
    aov('Co',b.inputs['Base Color'].links[0].from_socket if b.inputs['Base Color'].is_linked else (lambda q:(setattr(q.outputs[0],'default_value',b.inputs['Base Color'].default_value),q.outputs[0])[1])(n('ShaderNodeRGB'))); return m
def wear(me,name,i,X,names,MT,dens=1.):
    """me = a finished mesh in world space; gives it class, material, direction of the hair and single hairs"""
    sc=bpy.context.scene; made=[]
    n=len(me.vertices); g=lambda q,k:(lambda v:(q.foreach_get(k,v),v.reshape(-1,3))[1])(np.empty(n*3,np.float32)); v=g(me.vertices,'co'); R=g(me.attributes['rest'].data,'vector') if 'rest' in me.attributes else v; c=gcls(name); ii=str(c+100*(i+1))
    if 'rest' not in me.attributes: q=me.attributes.new('rest','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',R.ravel())
    if c==5: t=strands(v,me); q=me.attributes.new('tan','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',t.ravel()); X['T'+ii]=strands(R,me)
    if c==1 and 'paint' not in me.attributes: q=me.attributes.new('paint','FLOAT_COLOR','POINT'); q.data.foreach_set('color',np.c_[skin(R.astype(float)),np.ones(n)].astype(np.float32).ravel())
    if c==5:
        FB=fibres(v,R,me,np.random.default_rng(i),dens); cn=v[:0]
        for K_ in sorted({p.shape[1] for p,_,_ in FB}):
            pp=np.concatenate([p for p,_,_ in FB if p.shape[1]==K_]); rr=np.concatenate([q for p,q,_ in FB if p.shape[1]==K_]); ww=np.concatenate([w for p,_,w in FB if p.shape[1]==K_]); hc=D.hair_curves.new('Hr'); hc.add_curves([K_]*len(pp)); hc.attributes['position'].data.foreach_set('vector',pp.ravel()); u=np.linspace(0,1,K_)[None]; q=hc.attributes.get('radius') or hc.attributes.new('radius','FLOAT','POINT'); q.data.foreach_set('value',(ww[:,None]*.030*dens**-.7*(1-.75*u**3)).astype(np.float32).ravel())
            q=hc.attributes.new('rest','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',rr.ravel()); tt=np.gradient(pp,axis=1); tt/=np.maximum(np.linalg.norm(tt,axis=2,keepdims=True),1e-6); q=hc.attributes.new('tan','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',tt.astype(np.float32).ravel()); hc.materials.append(MT.setdefault('hairs',None) or MT.__setitem__('hairs',mat('hairs',5)) or MT['hairs']); q=D.objects.new('P_hairs',hc); made.append(q); sc.collection.objects.link(q); q.pass_index=int(ii); print('HL hairs',len(pp),K_)
    X['V'+ii],X['F'+ii]=R.copy(),AN.tri(me); names.append(f'{ii}:{name}'); me.materials.clear(); me.materials.append(MT.setdefault(c,None) or MT.__setitem__(c,mat(str(c),c)) or MT[c]); me.polygons.foreach_set('material_index',np.zeros(len(me.polygons),np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool)); q=D.objects.new('P_'+name,me); made.append(q); sc.collection.objects.link(q); q.pass_index=int(ii)
    return made
def cycles(sc,SP):
    """soft, real light on her own graphics chip; everything the painter needs comes along as extra layers"""
    r=sc.render; vl=sc.view_layers[0]; r.engine='CYCLES'; p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='METAL'; p.get_devices(); [setattr(q,'use',True) for q in p.devices]; c=sc.cycles; c.device='GPU'; c.samples=SP; c.use_adaptive_sampling=True; c.adaptive_threshold=.02; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.max_bounces=5; c.sample_clamp_indirect=4; r.film_transparent=True; r.use_compositing=False; vl.use_pass_z=True; vl.use_pass_position=True; vl.use_pass_normal=True; r.resolution_x,r.resolution_y=1920,804; r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.color_depth='32'; r.image_settings.exr_codec='NONE'
def load(f):
    i=oiio.ImageInput.open(f); R={}; s=0
    while i.seek_subimage(s,0):
        sp=i.spec(); q=np.asarray(i.read_image(s,0,0,sp.nchannels,'float'),np.float32).reshape(sp.height,sp.width,-1)
        for j,ch in enumerate(sp.channelnames): k=ch.split('.'); R.setdefault(k[-2] if len(k)>1 else 'x',{})[k[-1]]=q[...,j]
        s+=1
    i.close(); os.remove(f); return R
