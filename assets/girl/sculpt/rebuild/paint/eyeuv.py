"""eyeball painting: uv map (iris in the middle of the picture) and the picture itself -> pt/tx_Eyes.npz"""
import numpy as np
try: import cv2
except ImportError: pass            # Blender only needs the positions
PX={'L':[(270,322),(300,290),(330,262),(370,232),(400,217),(440,206),(500,200),(560,200),(610,206),(650,218),(690,236),(722,262),(750,281),(770,302),(740,325),(700,341),(672,352),(640,364),(600,371),(540,374),(480,368),(430,357),(380,344),(330,334),(295,330)],
    'R':[(264,318),(290,290),(330,258),(370,228),(410,214),(450,207),(520,205),(580,207),(630,216),(680,234),(720,260),(750,283),(766,298),(750,311),(720,325),(680,345),(640,360),(600,369),(540,371),(480,369),(420,357),(360,340),(305,328)]}
R=.015; POW=.7; LIM=np.pi
def frame(s):                            # looking direction of one eye (x her left, y up, z front)
    g=np.array([.0018*s,.0008,R]); g/=np.linalg.norm(g); r=np.cross([0,1,0],g); r/=np.linalg.norm(r); return g,r,np.cross(g,r)
def uvof(p,s):
    g,r,u=frame(s); p=p/np.linalg.norm(p,axis=1,keepdims=True); th=np.arccos(np.clip(p@g,-1,1)); ph=np.arctan2(p@u,p@r); q=.495*(th/LIM)**POW; return np.c_[.5+q*np.cos(ph),.5+q*np.sin(ph)]
def eye(s):                              # viewer mesh, glTF axes
    n='Eye_L' if s>0 else 'Eye_R'; v=np.load(f'pt/bv_{n}.npy')[:,[0,2,1]]*[1,1,-1]; F=np.load(f'pt/bf_{n}.npy'); c=(v.max(0)+v.min(0))/2; return v,uvof(v-c,s),F
def paint(S):
    y,x=np.mgrid[0:S,0:S]; x=(x+.5)/S-.5; y=.5-(y+.5)/S; q=np.hypot(x,y)/.495; th=LIM*np.clip(q,0,1)**(1/POW); a=np.arctan2(y,x); d=R*th*1000; X,Y=d*np.cos(a),d*np.sin(a)      # mm on the ball
    ss=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1)); mix=lambda A,B,k:A*(1-k[...,None])+B*k[...,None]; C=lambda *c:np.float32(c)*np.ones(x.shape+(3,),np.float32)
    c=C(222,206,193); c=mix(c,C(178,138,122),ss(6,13,np.abs(X))*.8); c=mix(c,C(120,84,76),ss(-.4,3.8,Y)*.85); c=mix(c,C(196,150,134),ss(-2.5,-5,Y)*.6)
    r=6.0; e=d/r; rng=np.random.default_rng(3); st=np.interp(a,np.linspace(-np.pi,np.pi,181),np.r_[(w:=rng.random(180)),w[0]]); st2=np.interp(a,np.linspace(-np.pi,np.pi,61),np.r_[(w:=rng.random(60)),w[0]])
    ir=mix(C(150,70,18),C(236,150,36),ss(.95,.45,e)); ir=mix(ir,C(255,204,84),ss(1.0,-.6,(Y+2.4)**2/4+(X/3.6)**2)*ss(.35,.5,e)*.95); ir*=(1+.20*(st-.5)*ss(.3,.6,e)+.12*(st2-.5))[...,None]; ir=mix(ir,C(92,38,12),ss(-.4,3.2,Y)*.72); ir=mix(ir,C(58,26,12),ss(.80,.97,e)); ir=mix(ir,C(24,11,9),ss(.40,.34,e)); c=mix(c,ir,ss(1.03,.97,e)); c=mix(c,C(150,108,92),(ss(1.35,1.0,e)-ss(1.03,.97,e)).clip(0,1)*.45)
    hl=ss(1.02,.80,np.hypot((X+1.35)/1.0,(Y-1.55)/.85)); c=mix(c,C(255,250,238),hl); h2=ss(1.05,.6,np.hypot((X-1.7)/.6,(Y+1.7)/.45)); c=mix(c,C(255,232,170),h2*.6)
    return c.clip(0,255).round().astype('u1')
if __name__=='__main__':
    import sys; S=int(sys.argv[1]); c=paint(S*2); c=cv2.resize(c,(S,S),interpolation=cv2.INTER_AREA); rm=np.zeros((S,S,2),'u1'); rm[...,0]=40; np.savez('pt/tx_Eyes.npz',base=c,full=c,gold=np.zeros((S,S),'u1'),rm=rm); cv2.imwrite('pt/eye.png',c[...,::-1])
