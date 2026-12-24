# the lily she picks: one flower for the pond, her fingers, her headband and the wind (run inside girl_b_build.py)
# flower axis = local z, its base at the origin. Shape keys: InPond (long stem), Tucked (stem gone behind the band), Cup (closing), Flutter (petals shaken)
LR=7.4; _LS=np.random.default_rng(31).integers(1<<30)
def petalmat():
    m=mat('Girl_LilyPetal',.50,.22,[((2.2,2.2,2.2),.03,2)],sub=.0); t=m.node_tree; N=t.nodes.new; L=t.links.new; b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'); c=b.inputs['Base Color'].links[0].from_socket; g=N('ShaderNodeAttribute'); g.attribute_name='glow'; k=N('ShaderNodeMath'); k.operation='MULTIPLY'; k.inputs[1].default_value=.42; L(g.outputs['Fac'],k.inputs[0]); L(c,b.inputs['Emission Color']); L(k.outputs[0],b.inputs['Emission Strength'])
    tr=N('ShaderNodeBsdfTranslucent'); L(c,tr.inputs['Color']); mx=N('ShaderNodeMixShader'); L(g.outputs['Alpha'],mx.inputs[0]) if 0 else setattr(mx.inputs[0],'default_value',.30); L(b.outputs[0],mx.inputs[1]); L(tr.outputs[0],mx.inputs[2]); L(mx.outputs[0],out.inputs['Surface']); return m
def lily_mesh(cup=0.,shake=0.,stem='cut'):
    r=np.random.default_rng(_LS); q=np.random.default_rng(77); V_,F_,C_,G_=[],[],[],[]; n0=0
    def add(v,f,c,g):
        nonlocal n0
        V_.append(v); F_.append(np.asarray(f)+n0); C_.append(np.broadcast_to(c,(len(v),3))); G_.append(np.broadcast_to(g,(len(v),))); n0+=len(v)
    nu,nv=30,15; u=np.linspace(0,1,nu)[:,None]; w1_=np.linspace(-1,1,nv)[None]
    def petal(az,Ln,Wd,a0,a1,cb,cm,ct,gk,pale):
        a0,a1=a0+r.normal(0,2.5),a1+r.normal(0,5); az+=r.normal(0,.05); Ln*=r.uniform(.94,1.06); ph=r.random()*6; rol=r.normal(0,.10); s_=q.normal(0,1,3)*shake; a0=a0+(74-a0)*cup+s_[0]*13; a1=a1+(97-a1)*cup+s_[1]*20; az+=s_[2]*.10; rol+=s_[1]*.22
        an=np.radians(a0+(a1-a0)*u[:,0]**1.15-15*ss(.72,1.,u[:,0])*(1-cup)); d=Ln/(nu-1); rr=LR*.055+np.r_[0,np.cumsum(np.cos(an[:-1])*d)]; z=np.r_[0,np.cumsum(np.sin(an[:-1])*d)]
        w=Wd*np.sin(np.pi*np.clip(u[:,0],0,1)**.74)**.78*(1-.12*u[:,0])+Wd*.17*(1-u[:,0]); w[-1]=0; h_=.44*w[:,None]*w1_**2+.022*Ln*np.sin(u*8+ph)*w1_*u-.05*w[:,None]*np.exp(-(w1_/.16)**2)+rol*w[:,None]*w1_*u; x=rr[:,None]-np.sin(an)[:,None]*h_; zz=z[:,None]+np.cos(an)[:,None]*h_; y=w[:,None]*w1_; ca,sa=math.cos(az),math.sin(az); v=np.stack([x*ca-y*sa,x*sa+y*ca,zz],-1).reshape(-1,3)
        vein=1-.045*(np.cos(w1_*19)>.5)*np.sin(np.pi*u)**.6-.05*np.exp(-(w1_/.07)**2); k1=ss(0,.40,u)*np.ones_like(w1_); k2=ss(.50+.18*pale,1.02,u+.12*np.abs(w1_)); C=((cb*(1-k1[...,None])+cm*k1[...,None])*(1-k2[...,None])+ct*k2[...,None])*vein[...,None]; add(v,grid(nu,nv),C.reshape(-1,3),(gk*(1-ss(0,.7,u))*np.ones_like(w1_)).ravel())
    for i in range(4): petal(i/4*6.283+.35,LR*1.0,LR*.25,3,20,rgb(150,168,92),rgb(126,146,82),rgb(150,98,88),0,0)
    for n,l,wd,a0,a1,ph,pale in ((8,1.,.235,13,33,0,0.),(8,.91,.215,32,53,.5,.35),(6,.76,.185,49,70,.2,.7),(5,.55,.145,64,85,.6,1.)):
        for i in range(n): petal((i+ph)/n*6.283,LR*l,LR*wd,a0,a1,rgb(255,226,158),rgb(255,232,230),rgb(236,120,160),1.,pale)
    for i in range(54):
        f=math.sqrt((i+.5)/54); az=i*2.39996; l=LR*(.21+.17*f)*r.uniform(.9,1.1); r0=LR*.10*f; lean=(.15+.80*f)*(1-.7*cup)+q.normal(0,.12)*shake; s=np.linspace(0,1,6); rr=r0+l*np.sin(lean*s**.8)*s; v,f_=tube(np.stack([rr*math.cos(az),rr*math.sin(az),LR*.03+l*np.cos(lean*.6)*s],1),LR*np.array([.011,.011,.012,.021,.019,.006]),6); add(v,f_,np.repeat(np.stack([rgb(232,158,34)]*3+[rgb(252,196,70)]*2+[rgb(255,224,120)]),6,0),1.2)
    v,f_=ball((0,0,LR*.05),(LR*.12,LR*.12,LR*.07),10,14); add(v,f_[:, ::-1] if 0 else f_,rgb(236,182,54),1.)
    s=np.linspace(0,1,34); L_=dict(cut=17.,pond=62.,tuck=3.2)[stem]; b_=dict(cut=2.4,pond=5.,tuck=0.)[stem]; P=np.stack([b_*np.sin(s*2.2)*s,.45*b_*np.sin(s*3.1)*s,LR*.03-L_*s],1); rs=LR*(.050+.016*np.exp(-(s/.05)**2))*np.ones(34)*(1 if stem!='tuck' else .8); rs[-1]*=.5; v,f_=tube(P,rs,10); add(v,f_,np.where(np.repeat(s,10)[:,None]>.97,rgb(196,206,150),mix(rgb(122,138,70),rgb(104,90,58),np.repeat(s,10)[:,None]**1.4))*(1+.10*noise3(np.c_[np.tile(np.arange(10),34)*.6,np.repeat(s,10)*9,np.zeros(340)],1.2,97))[:,None],0.)
    return np.concatenate(V_),np.concatenate(F_),np.concatenate(C_),np.concatenate(G_)
v,f,c,g_=lily_mesh(); lily=obj('Girl_Lily',v,f,c,None,petalmat(),attrs=dict(glow=g_))
for k_,a_ in (('InPond',dict(stem='pond')),('Tucked',dict(stem='tuck')),('Cup',dict(cup=.85)),('Flutter',dict(shake=1.))): keyed(lily,k_,lily_mesh(**a_)[0])
lily.data.shape_keys.key_blocks['InPond'].slider_min=0; lily.hide_render=lily.hide_viewport=True
