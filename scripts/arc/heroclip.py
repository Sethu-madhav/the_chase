"""Plays the portrait: gaze, blinks, brows, smile, a turn of the head with hair that follows late. Called by herolight.py once the light is set up:
blender -b <hero3.blend> --python scripts/arc/herolight.py -- <folder> <width> <samples> clip <hero_head.npz> <poses, e.g. 0:48 or 5,20>
Twelve poses a second (the paint is held for two film frames); heroclip.py <folder> <plate> <out.mp4> then puts camera drift, pollen and grain on every film frame."""
import sys,os,math,time,numpy as np
FPS=12; N=50; CROP=(780,1760)                                 # part of the 1920 wide picture she ever touches
def key(t,*k):
    """smooth curve through (time, value) pairs, flat at every key"""
    a=np.array(k,float); i=np.clip(np.searchsorted(a[:,0],t,'right')-1,0,len(a)-2); u=np.clip((t-a[i,0])/(a[i+1,0]-a[i,0]),0,1); return a[i,1]+(a[i+1,1]-a[i,1])*u*u*(3-2*u)
def act(t):
    """the scene: she gazes over the water, blinks, something catches her eye, she turns, wonders, smiles"""
    br=math.sin(t*2*math.pi/3.1); s={}
    s['yaw']=key(t,(1.02,0),(1.18,-2.),(1.85,28.5),(2.25,26.5),(4.2,27.5)); s['pit']=.35*br+key(t,(1.1,0),(1.5,5.),(1.95,2.6),(2.7,1.2),(3.3,2.4)); s['rol']=key(t,(1.2,0),(1.9,-1.5),(2.6,-2.),(3.3,-6.5),(4.2,-6.))
    gaze=key(t,(.98,15.),(1.08,42.),(4.2,42.)); s['ey']=min(gaze-s['yaw'],33.); s['ep']=key(t,(.98,1.),(1.10,-7.),(2.0,-3.),(4.2,-3.))+s['pit']*.6
    k=(0.,.55,1.,.75,.3,0.); b=0.
    for t0 in(.42,1.25,3.34): b=max(b,np.interp((t-t0)*FPS,np.arange(6),k))
    s['blink']=b; s['wide']=key(t,(1.0,0),(1.1,.35),(1.85,.3),(2.1,1.),(2.6,.7),(3.0,.1)); s['brow']=key(t,(1.0,0),(1.12,.25),(1.8,.25),(2.1,1.),(2.6,.8),(3.1,.42),(4.2,.38)); s['open']=key(t,(1.8,0),(2.12,.75),(2.45,.6),(2.85,0)); s['smile']=key(t,(2.45,0),(2.8,.55),(3.2,1.22),(4.2,1.15)); return s
def play(E,OUT,args):
    """E = everything herolight.py set up"""
    bpy,D,sc,cam=E['bpy'],E['D'],E['sc'],E['cam']; here=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,here); import facerig as FR
    Z=dict(np.load(args[0])); face=FR.Face(Z); os.makedirs(OUT,exist_ok=True); a=args[1]; poses=list(range(*map(int,a.split(':')))) if ':' in a else list(map(int,a.split(',')))
    # where the resting head sits in the picture
    V=Z['V'].astype(float); o=D.objects['P_Girl_Face']; g=lambda q,k='co':(lambda v:(q.foreach_get(k,v),v.reshape(-1,3).astype(float))[1])(np.empty(len(q)*3,np.float32)); W=g(o.data.vertices); q=V[:,1]>167; ca,cb=V[q].mean(0),W[q].mean(0); u,s,vt=np.linalg.svd((V[q]-ca).T@(W[q]-cb)); R=vt.T@np.diag([1,1,np.sign(np.linalg.det(vt.T@u.T))])@u.T; k=s.sum()/((V[q]-ca)**2).sum(); T=lambda p:(p-ca)@R.T*k+cb; bent=W-T(V); print('CLIP fit',np.abs(bent[q]).max().round(3),flush=True)      # bent = the lean of the neck
    P0=T(np.array([0,165.5,-1.])); ax=R.T                                                                                # her own right-left, up, front
    def head(p,t,w,lag,sway=0.):
        """turns points with her head: w = how much they belong to it, lag = how many seconds they come late"""
        tt=np.linspace(t-.5,t,26); om=np.array([(lambda s:(-s['pit']*0+s['pit'],s['yaw'],s['rol']))(act(max(q,0.))) for q in tt])*math.pi/180; q=np.clip((t-np.asarray(lag)-tt[0])/(tt[-1]-tt[0])*25,0,25); i=np.minimum(q.astype(int),24); f=(q-i)[...,None]; o_=(om[i]*(1-f)+om[i+1]*f)*np.asarray(w)[...,None]; r=o_@ax; th=np.linalg.norm(r,axis=-1,keepdims=True); n=r/np.maximum(th,1e-9); d=p-P0; c,s_=np.cos(th),np.sin(th); return P0+d*c+np.cross(n,d)*s_+n*(n*d).sum(-1,keepdims=True)*(1-c)+sway
    S=lambda p:(p-P0)@ax[1]; ss=FR.ss; J=[]
    for ob in list(D.objects):
        n=ob.name
        if n=='P_Girl_Face': J.append(('face',ob,None,ss(150,159.5,V[:,1])))
        elif n.startswith('P_Girl_Face_Eye'): r0=g(ob.data.attributes['rest'].data,'vector'); sd=np.sign(r0[:,0].mean()); J.append(('eye',ob,((r0-[sd*5.645,177.54,17.])/3.2,sd),None))
        elif n=='P_Girl_Face_Teeth': J.append(('solid',ob,g(ob.data.vertices),None))
        elif n in('Girl_Face_Brow','Girl_Face_Lash'): J.append(('brow',ob,face.brow if 'Brow' in n else face.lash,None))
        elif n.startswith(('P_Girl_Hair','P_Girl_Headband','P_Girl_Lily','P_Girl_Beads')): J.append(('hang',ob,g(ob.data.vertices),None))
        elif n.startswith(('P_hairs','Girl_Face_Wisps')): J.append(('wisp' if 'Wisp' in n else 'hang',ob,g(ob.data.attributes['position'].data,'vector'),None))
    scr=np.array(cam.matrix_world)[:3,0]; put=lambda ob,p:((ob.data.attributes['position'].data.foreach_set('vector',p.astype(np.float32).ravel()),ob.data.update_tag()) if ob.type=='CURVES' else (ob.data.vertices.foreach_set('co',p.astype(np.float32).ravel()),ob.data.update()))
    r=sc.render; r.use_border=r.use_crop_to_border=True; r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=CROP[0]/1920,CROP[1]/1920,0.,1.; r.use_persistent_data=True; sc.cycles.denoising_use_gpu=True; from mathutils import Vector; rt,up,d=E['rt'],E['up'],E['d']; lamp=[o for o in D.objects if o.type=='LIGHT' and o.data in E['KEY']][0]
    X=E['X']; np.savez(OUT+'/static.tmp.npz',**X); os.replace(OUT+'/static.tmp.npz',OUT+'/static.npz')
    for i in poses:
        t=i/FPS; t0=time.time(); a=act(t); P,H=face.pose(a['blink'],a['wide'],a['smile'],a['brow'],a['open'],math.radians(a['ep']))
        y_,p_=math.radians(a['ey']),math.radians(a['ep']); M=np.array([[math.cos(y_),0,math.sin(y_)],[0,1,0],[-math.sin(y_),0,math.cos(y_)]])@np.array([[1,0,0],[0,math.cos(p_),math.sin(p_)],[0,-math.sin(p_),math.cos(p_)]])
        for kind,ob,q,w in J:
            if kind=='face': p=head(T(P)+bent,t,w,0.)
            elif kind=='eye': p=head(T(q[0]@M.T*Z['eye'][3]+[q[1]*Z['eye'][0],Z['eye'][1],Z['eye'][2]]),t,np.ones(len(q[0])),0.)
            elif kind=='brow': p=T(H[q].reshape(-1,3)); p=head(p,t,np.ones(len(p)),0.)
            elif kind=='solid': p=head(q,t,np.ones(len(q)),0.)
            else:
                h=S(q); low=ss(-2.,-13.,h); p=head(q,t,ss(-17.,-4.,h),.22*low); 
                if kind=='wisp': n_=len(q)//26; v=np.tile(np.linspace(0,1,26),n_)**2; id_=np.round(g(ob.data.attributes['rest'].data,'vector')[:,2]/3.7); turn=(act(t)['yaw']-act(max(t-.17,0))['yaw'])/57.3; p=p+((.42*np.sin(t*5.2+id_*2.1)+.22*np.sin(t*8.3+id_*4.))*v-turn*3.2*v)[:,None]*scr
                else: p=p+(.16*low*ss(-17.,-10.,h)*np.sin(t*3.1+q[:,0]*.35))[:,None]*scr
            put(ob,p)
        q=min(max(a['yaw']/27.,0),1.); lamp.rotation_euler=(-rt*(.80+.14*q)-d*(.52-.50*q)+up*(.60-.02*q)).normalized().to_track_quat('Z','Y').to_euler(); print('  set',round(time.time()-t0,1))       # the sun is cheated round with her face
        E['shoot'](f'{OUT}/p{i:03d}.npz',False); os.rename(f'{OUT}/p{i:03d}.npz',f'{OUT}/r{i:03d}.npz'); print('CLIP pose',i,round(time.time()-t0,1),flush=True)
def film(folder,out,n0=0,n1=N):
    """film frames at 24 a second: held paintings, slow push of the camera, drifting pollen, living grain"""
    import cv2,subprocess; rng=np.random.default_rng(7); W,H=1920,804; K=46; px,py=rng.uniform(0,W,K),rng.uniform(0,H,K); vx,vy=rng.uniform(4,20,K),rng.uniform(-9,3,K); rad=rng.choice([1.2,1.7,2.4,4.6,8.],K,p=[.35,.3,.2,.1,.05]); op=rng.uniform(.25,.7,K)*np.minimum(1,2.4/rad); ph=rng.uniform(0,6.28,K); y,x=np.mgrid[:H,:W].astype(np.float32)
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE); T_=(n1-n0)*2
    for f in range(T_):
        i=n0+f//2; q=np.load(f'{folder}/c{i:03d}.npy').astype(np.float32); C,her=q[...,:3],q[...,3]; z=1.004+.040*(f/T_)**1.; A=np.float32([[z,0,(1-z)*1180],[0,z,(1-z)*330]]); C=cv2.warpAffine(C,A,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT); her=cv2.warpAffine(her,A,(W,H)); t=f/24
        for k in range(K):
            a,b=(px[k]+vx[k]*t+6*math.sin(t*.9+ph[k]))%W,(py[k]+vy[k]*t+4*math.sin(t*1.3+ph[k]*2))%H; r_=rad[k]; u0,u1,v0,v1=[int(max(0,s)) for s in(a-3*r_-2,a+3*r_+2,b-3*r_-2,b+3*r_+2)]; m=np.clip((1.25-np.hypot(x[v0:v1,u0:u1]-a,y[v0:v1,u0:u1]-b)/r_)/.55,0,1); m=m*m*(3-2*m)*op[k]*(1-her[v0:v1,u0:u1]*(.0 if k%6==0 else 1.)); C[v0:v1,u0:u1]=1-(1-C[v0:v1,u0:u1])*(1-m[...,None]*np.float32([205,240,255])/255)
        gr=cv2.GaussianBlur(np.random.default_rng(f).normal(0,1,(H,W)).astype(np.float32),(0,0),.7)[...,None]; p.stdin.write((np.clip(C+gr*.011,0,1)*255+.5).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait(); print('FILM',out,T_/24,'s')
if __name__=='__main__': film(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:5]))
