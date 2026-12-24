"""Re-sculpts the girl's head into clear planes (cheekbones, nose sides, eye sockets, jaw), as in Fortiche films. The change is a smooth push in space, so brows, lashes, headband and every expression follow it."""
import bpy,numpy as np
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def g(P,c,r):
    """soft bump at c (mirrored left and right), r = its size in x, y, z"""
    q=np.stack([np.abs(P[:,0])-c[0],P[:,1]-c[1],P[:,2]-c[2]],1)/np.asarray(r,float); return np.exp(-(q*q).sum(1))
def push(P,k=1.):
    P=np.asarray(P,float); x,y,z=P.T; s=np.sign(x); a=np.abs(x); D=np.zeros_like(P); fr=ss(4,11,z)*ss(155,160,y)*ss(197,190,y)      # only the face
    def add(c,r,d,w=1.): m=g(P,c,r)*w; D[:,0]+=s*d[0]*m; D[:,1]+=d[1]*m; D[:,2]+=d[2]*m
    # longer lower face, narrower towards the chin
    low=ss(176,160,y)*ss(150,158,y)*ss(-2,8,z); D[:,1]-=.60*low
    D[:,0]-=s*a*.085*np.exp(-((y-164.5)/4.2)**2)*ss(3,10,z)
    # cheekbones out and up, hollow cheek under them
    add((8.5,173.4,13.5),(2.9,2.2,5.),(.50,.10,.60)); add((7.6,169.0,14.5),(2.5,2.5,4.5),(-.35,0,-.45)); add((5.2,171.8,19.),(2.2,1.7,4.),(0,.15,.35))
    # jaw corner and chin
    add((8.6,166.,6.),(1.8,2.,4.),(.45,-.2,.1)); add((0,161.2,19.),(2.3,1.7,5.),(0,-.05,.40)); add((3.6,162.6,17.),(1.6,1.8,4.),(-.1,0,-.35)); add((0,164.1,20.5),(3.2,.8,3.),(0,0,-.45))
    # nose: a straight narrow bridge with flat sides, defined tip and wings
    add((0,176.6,20.),(1.0,3.6,4.),(0,0,.95)); add((0,180.6,20.),(1.6,1.0,4.),(0,0,-.35)); add((1.7,176.5,19.5),(.75,3.8,3.),(-.30,0,-.40)); add((0,173.3,23.),(1.5,1.5,3.),(0,-.75,.30)); add((1.1,172.4,23.),(.8,.9,2.5),(.22,-.10,.05)); add((1.9,171.9,21.5),(.7,.8,2.),(.12,.12,.12)); add((2.6,173.5,20.5),(.8,1.4,2.5),(0,0,-.35))
    # eye sockets: deep at the inner corner, firm brow ridge over them
    add((2.7,179.3,19.),(1.2,1.7,3.),(0,0,-.85)); add((5.9,180.2,18.),(3.2,.85,3.),(0,0,-.55)); add((4.6,182.9,18.5),(3.6,1.1,3.5),(0,-.25,.60)); add((8.9,179.6,14.),(1.3,2.0,3.),(-.15,0,-.35)); add((5.8,174.9,18.),(2.6,.7,3.),(0,0,-.30))
    # lips: fuller, with a firm edge
    add((1.2,168.35,21.5),(1.5,.55,2.),(0,.10,.35)); add((0,166.2,21.),(1.9,.65,2.),(0,-.10,.45)); add((0,169.9,21.5),(.6,.8,2.),(0,0,-.06)); add((3.7,167.4,19.),(.8,.7,2.),(0,0,-.35))
    # forehead: a front plane and two side planes
    add((7.6,187.,14.),(2.,4.,4.),(-.25,0,-.55)); add((3.6,187.,18.),(2.6,3.5,4.),(0,0,.30))
    m=ss(150,158,y)[:,None]; return P+D*m*k
def carry(P,k=1.,Z={}):
    """moves of the portrait face for points P on the resting head (see portrait_face.py)"""
    from mathutils.kdtree import KDTree; import os
    if not Z:
        q=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../assets/girl/portrait_face.npz')); m=np.linalg.norm(q['D'],axis=1)>1e-4; Z.update(P=q['P'],D=q['D'],e=q['eyes']); T=KDTree(len(q['P'])); [T.insert(p,i) for i,p in enumerate(q['P'].tolist())]; T.balance(); Z['T']=T
    O=np.zeros((len(P),3)); near=np.flatnonzero((P[:,1]>152)&(P[:,1]<194)&(P[:,2]>-3))
    for i in near: h=Z['T'].find_n(P[i],5); w=np.array([1/(d+.03)**2 for _,_,d in h]); O[i]=(Z['D'][[j for _,j,_ in h]]*w[:,None]).sum(0)/w.sum()
    return O*k
def apply(k=1.,portrait=0.):
    names=('Girl_Body','Girl_Brows','Girl_Lash_L','Girl_Lash_R','Girl_Headband_0'); k=k*(1-portrait)
    for n in names:
        o=bpy.data.objects[n]; me=o.data; L=[me.vertices]+([b.data for b in me.shape_keys.key_blocks] if me.shape_keys else []); N=len(me.vertices); v=np.empty(N*3,np.float32); L[0].foreach_get('co',v); D=carry(v.reshape(-1,3).astype(float),portrait) if portrait and n!='Girl_Headband_0' else 0.
        for q in L: q.foreach_get('co',v); p=v.reshape(-1,3).astype(float); q.foreach_set('co',(push(p,k)+D).astype(np.float32).ravel())
        for an in ('custom_normal','sharp_edge'):
            if an in me.attributes: me.attributes.remove(me.attributes[an])
        me.update()
    if portrait:
        carry(np.zeros((1,3))); 
        for n,s in(('Girl_Eye_R',-1),('Girl_Eye_L',1)):
            me=bpy.data.objects[n].data; N=len(me.vertices); v=np.empty(N*3,np.float32); me.vertices.foreach_get('co',v); p=v.reshape(-1,3).astype(float); print('eye',n,p.min(0).round(2),p.max(0).round(2))
def eyes(k=1.25,kz=1.08,only=None):
    """larger painted eyes: lids, lashes and eyeballs grow around the middle of each eye, brows and nose stay where they are"""
    for n in only or('Girl_Body','Girl_Brows','Girl_Lash_L','Girl_Lash_R','Girl_Eye_L','Girl_Eye_R'):
        me=bpy.data.objects[n].data; N=len(me.vertices); v=np.empty(N*3,np.float32)
        for q in [me.vertices]+([b.data for b in me.shape_keys.key_blocks] if me.shape_keys else []):
            q.foreach_get('co',v); p=v.reshape(-1,3).astype(float); c=np.stack([np.where(p[:,0]>=0,5.72,-5.72),0*p[:,0]+177.4,0*p[:,0]+16.7],1); d=p-c; w=(ss(5.4,2.9,np.hypot(d[:,0],d[:,1]*.92))*ss(3,9,p[:,2]))[:,None] if 'Eye_' not in n else 1.; q.foreach_set('co',(p+d*np.array([k-1,k-1,kz-1])*w).astype(np.float32).ravel())
        me.update()
