"""Puts the sculpted and painted face (headfit.py) on the posed girl, with eyeballs, teeth, brow hairs and lashes.  blender -b <hero2.blend> --python scripts/arc/herohead.py -- <hero_head.npz> <out.blend>"""
import bpy,sys,os,math,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import facerig as FR
D=bpy.data; sc=bpy.context.scene; f_,out=sys.argv[-2:]; Z=np.load(f_); dg=bpy.context.evaluated_depsgraph_get()
# how her head moved from the resting body to this pose
o=D.objects['Girl_HeadbandKnot']; g=lambda q:(lambda v:(q.foreach_get('co',v),v.reshape(-1,3).astype(float))[1])(np.empty(len(q)*3,np.float32)); a=g(o.data.vertices); e=o.evaluated_get(dg); m=np.array(e.matrix_world); b=g(e.to_mesh().vertices)@m[:3,:3].T+m[:3,3]; ca,cb=a.mean(0),b.mean(0); u,s,vt=np.linalg.svd((a-ca).T@(b-cb)); R=(vt.T@np.diag([1,1,np.sign(np.linalg.det(vt.T@u.T))])@u.T); k=s.sum()/((a-ca)**2).sum(); T0=lambda p:((p-ca)@R.T*k+cb).astype(np.float32); T=lambda p:T0(FR.lay(p)); print('HH fit error',np.abs(T0(a)-b).max().round(3),'scale',round(k,3))
inv=lambda w:((w-cb)@R)/k+ca
for ob in list(D.objects):                                     # hair, band, lily and beads were made for a larger head: refit them
    if ob.type=='MESH' and ob.name.startswith(('Girl_Hair','Girl_Headband','Girl_Lily','Girl_Beads')):
        e=ob.evaluated_get(dg); me=D.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg); me.transform(e.matrix_world); q=inv(g(me.vertices))
        if ob.name.startswith(('Girl_Lily','Girl_Beads')):
            lab=np.arange(len(q)) if 'Beads' in ob.name else np.zeros(len(q),int)
            if 'Beads' in ob.name:                             # every bead moves as one piece
                ed=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ed); ed=ed.reshape(-1,2)
                while True:
                    n_=lab.copy(); np.minimum.at(n_,ed[:,0],lab[ed[:,1]]); np.minimum.at(n_,ed[:,1],n_[ed[:,0]]); n_=n_[n_]
                    if (n_==lab).all(): break
                    lab=n_
            u_,j=np.unique(lab,return_inverse=True); c=np.stack([np.bincount(j,q[:,a_])/np.bincount(j) for a_ in range(3)],1); c2=FR.crown(c,True); q=c2[j]+(q-c[j])*(.88 if 'Lily' in ob.name else 1.)
        else: q=FR.crown(q,True)
        ob.modifiers.clear(); ob.parent=None; ob.matrix_world=__import__('mathutils').Matrix.Identity(4); me.vertices.foreach_set('co',T(q).ravel()); ob.data=me; me.update()
PARTS={}                                                       # the same pieces in resting space, for the film shots (heroshot.py)
def mesh(n,V,F,rest,**at):
    PARTS.update({f'{n}|V':np.asarray(V,np.float32),f'{n}|F':np.asarray(F,np.int32),f'{n}|rest':np.asarray(rest,np.float32),**{f'{n}|{q}':np.asarray(v,np.float32) for q,v in at.items()}})
    me=D.meshes.new(n); me.from_pydata(T(V).tolist(),[],F.tolist()); me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool)); q=me.attributes.new('rest','FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',rest.astype(np.float32).ravel())
    for k_,v in at.items(): q=me.attributes.new(k_,'FLOAT_COLOR','POINT'); q.data.foreach_set('color',np.c_[v,np.ones(len(v))].astype(np.float32).ravel())
    ob=D.objects.new(n,me); sc.collection.objects.link(ob); return ob
V=Z['V'].astype(float); F=Z['F']; ok=(V[:,1]>158.5)|(np.hypot(V[:,0],V[:,2]-2.)<7.6)|((V[:,1]>154.)&(np.hypot(V[:,0],V[:,2]-2.)<9.8)); F=F[ok[F].all(1)]; mesh('Girl_Face',V,F,V,paint=Z['C'],mask=Z['M'])
ex,ey,ez,r=Z['eye']; nu,nv=96,64; th,ph=np.meshgrid(np.linspace(0,math.pi,nv),np.linspace(0,2*math.pi,nu,endpoint=False),indexing='ij'); L=np.stack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)],-1).reshape(-1,3); L=L*(1+.045*np.clip((L[:,2:]-.90)/.10,0,1)); i=np.arange(nu*nv).reshape(nv,nu); j=np.roll(i,-1,1); F=np.stack([i[:-1],i[1:],j[1:],j[:-1]],-1).reshape(-1,4)
yaw,pit=math.radians(15),math.radians(-1.5); ry=np.array([[math.cos(yaw),0,math.sin(yaw)],[0,1,0],[-math.sin(yaw),0,math.cos(yaw)]]); rx=np.array([[1,0,0],[0,math.cos(pit),-math.sin(pit)],[0,math.sin(pit),math.cos(pit)]])
for n,sd in(('L',1),('R',-1)): mesh('Girl_Face_Eye_'+n,L@(ry@rx).T*r+[sd*ex,ey,ez],F,L*3.2+[sd*5.645,177.54,17.])
x=np.linspace(-2.3,2.3,125); y=np.linspace(0,1,14); X,Y=np.meshgrid(x,y,indexing='ij'); q=np.abs((X/.82+.5)%1-.5)*2; ht=1.35; P=np.stack([X,168.3-Y*ht-.12*q**6*Y,20.4-.16*X**2+.10*(1-q**4)-.10*Y],-1).reshape(-1,3); i=np.arange(125*14).reshape(125,14); F=np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4); c=np.array([.52,.44,.38])*(1-.45*(q.reshape(-1)**10))[:,None]; mesh('Girl_Face_Teeth',P,F,P,paint=c,mask=np.zeros_like(P))
def curves(name,H,w,rest):
    PARTS.update({f'{name}|H':np.asarray(H,np.float32),f'{name}|w':np.broadcast_to(w,H.shape[:2]).astype(np.float32),f'{name}|rest':np.asarray(rest,np.float32)})
    n,kn=H.shape[:2]; Q_=T(H.reshape(-1,3)).reshape(n,kn,3); hc=D.hair_curves.new(name); hc.add_curves([kn]*n); hc.attributes['position'].data.foreach_set('vector',Q_.ravel()); q=hc.attributes.get('radius') or hc.attributes.new('radius','FLOAT','POINT'); q.data.foreach_set('value',np.broadcast_to(w,(n,kn)).astype(np.float32).ravel()); t=np.gradient(Q_,axis=1); t/=np.maximum(np.linalg.norm(t,axis=2,keepdims=True),1e-6)
    for a_,v_ in(('rest',rest),('tan',t)): q=hc.attributes.new(a_,'FLOAT_VECTOR','POINT'); q.data.foreach_set('vector',np.ascontiguousarray(v_,np.float32).ravel())
    sc.collection.objects.link(D.objects.new(name,hc))
# loose wisps: fine hairs that slip out from under the headband and fall over forehead, temple and cheek
from mathutils.kdtree import KDTree; fr=np.flatnonzero((V[:,1]>164)&(V[:,1]<194)&(V[:,2]>-2)); kd=KDTree(len(fr)); [kd.insert((V[i,0],V[i,1]*.6,V[i,2]),int(i)) for i in fr]; kd.balance(); rng=np.random.default_rng(21); W_,wr,wd=[],[],[]; KN=26; tt=np.linspace(0,1,KN)
def wisp(p0,p1,n,sp,cur,lift,idn):
    """one lock of loose hairs: together at the band, together again at the tip, sharing one lazy bend"""
    ph,fq=rng.uniform(0,6.28),rng.uniform(4.5,6.5)
    for h in range(n):
        o1=rng.normal(0,sp,3); a_=np.array(p0)+o1; b_=np.array(p1)+rng.normal(0,sp*.7,3); e_=rng.uniform(.62,1.); t_=tt*e_; L=np.linalg.norm(b_-a_); q=a_+(b_-a_)*t_[:,None]; bend=np.sin(t_*np.pi)*cur+np.sin(t_*fq+ph)*.075*L*t_; q[:,0]+=bend*(1+rng.normal(0,.10)); q[:,2]+=.35*bend; o_=[]
        for i,r_ in enumerate(q): c_,ix,_=kd.find((r_[0],r_[1]*.6,r_[2])); sf=V[ix]; nn=np.array([sf[0],(sf[1]-180)*.3,sf[2]-3.]); nn/=np.linalg.norm(nn); o_.append(np.array([r_[0],r_[1],sf[2]+(r_[2]-sf[2])*.15])+nn*(.5+lift*np.sin(t_[i]*2.6)+.9*lift*t_[i]))
        q=np.array(o_)
        for _ in range(14): q[1:-1]=.5*q[1:-1]+.25*(q[2:]+q[:-2])
        W_.append(q); wr.append(np.stack([np.full(KN,h*.4),q[:,1],np.full(KN,(1400+idn)*3.7)],1)); wd.append(rng.uniform(.026,.052)*(1-.85*tt**2))
for idn,(a_,b_,n,sp,cur,lf) in enumerate((((6.2,187.5,17.5),(9.9,174.5,14.),16,.26,1.5,.7),((8.8,186.,13.8),(8.9,170.5,13.6),16,.22,1.5,.9),((-1.6,188.6,20.8),(-6.4,177.,19.),12,.20,-1.2,1.0),((2.6,188.6,20.5),(6.6,182.6,18.5),8,.16,.7,.6))): wisp(*FR.crown(np.array([a_,b_])),n,sp,cur,lf,idn)
curves('Girl_Face_Wisps',np.array(W_),np.array(wd),np.array(wr))
H=Z['H'].astype(float); kn=H.shape[1]; h_=len(H)//2; lash=np.r_[np.arange(560,h_),h_+np.arange(560,h_)]; brow=np.r_[np.arange(560),h_+np.arange(560)]
for nm,ix in(('Girl_Face_Brow',brow),('Girl_Face_Lash',lash)): curves(nm,H[ix],Z['Hr'][ix][:,None]*k*(1-.85*np.linspace(0,1,kn)[None]**2),H[ix])
for n in('Girl_Body','Girl_Brows','Girl_Lash_L','Girl_Lash_R','Girl_Eye_L','Girl_Eye_R','Girl_Lace','Girl_Top','Girl_Strap'): D.objects[n].hide_render=True
np.savez(os.path.join(os.path.dirname(out),'head_parts.npz'),**PARTS); bpy.ops.wm.save_as_mainfile(filepath=out,compress=True); print('HH saved')
