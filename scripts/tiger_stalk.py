"""The stalking crouch from the painting, as a function of time. pose(rig,t,P): t in seconds, P = the numbers that shape the pose.
Story: weight on its right leg, the left paw comes up and hangs there (the painting, t = HERO), then it slides forward and takes the weight, eyes on the girl all the time."""
import numpy as np
from tiger_pose import *
LENGTH=119                                     # last frame of the action (24 fps)
P0=dict(drop=-51.02,back=11.86,mid=4.,chest=-4.,by1=4.00,by2=-20.00,npitch=-27.24,nyaw=-20.00,hpitch=8.36,hyaw=-10.06,hroll=3.08,sl=16.00,sr=14.76,pLx=-87.43,pLy=9.81,pLz=19.50,mt=(-.76,-.45,-.47),toe=(-.60,-.70,-.40),mn=(.62,-.45,.65),pole=(-.3,-1.,-.8),slx=-4.,sly=0.,slz=-11.,pRx=-37.31,pRy=36.00,pRz=17.,jaw=-15.,rumpyaw=0.,elb=.35,ears=-20.)
TAIL=((-2,-19),(37,-23),(-13,33),(-104,9))          # where each tail bone points: heading (0 = straight back, 90 = to its right) and climb, degrees
HERO=55/24.                                   # the moment of the painting
def S(a,b,t): t=np.clip((t-a)/(b-a),0,1); return t*t*t*(t*(6*t-15)+10)      # smooth start and stop
def bump(t,c,w): return np.exp(-((t-c)/w)**2)
def mix(A,B,t):
    """turns from A to B, t = 0..1"""
    D=A.T@B; a=np.arccos(np.clip((np.trace(D)-1)/2,-1,1))
    if a<1e-5: return A
    return A@rot((D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]),np.degrees(a)*t)
def world(v):
    """a direction in the picture's space (x = screen right, y = away from us, z = up) as the tiger feels it"""
    import shot_cam; M=shot_cam.tiger_matrix()[:3,:3]/shot_cam.TIGER_S; return M.T@nrm(np.asarray(v,float))
def pose(r,t=HERO,P=None):
    P={**P0,**(P or {})}; g=lambda k:P[k]; r.reset(); H=r.H; h=HERO
    lift=S(.35,1.0,t); swing=S(.55,1.95,t); reach=S(2.6,4.05,t); load=S(3.6,4.7,t); before=1-S(.25,1.5,t)
    br=np.sin(2*np.pi*(t-h)/1.75); wob=np.sin(2*np.pi*(t-h)/3.1); fwd=7.*(1-S(.3,2.15,t))-8.*S(2.6,4.6,t)-.5*S(4.0,5.,t); low=-1.6*bump(t,3.8,.6)-.9*bump(t,1.0,.45)+.35*br
    r.move('Root',np.array([fwd,1.4*(load-.6*before),g('drop')+low])); r.turn('Root',yaw(g('rumpyaw')))
    r.turn('Spine',pitch(g('back')+.35*br)); r.turn('Spine1',yaw(g('by1'))@pitch(g('mid')-.3*br)); r.turn('Spine2',yaw(g('by2'))@pitch(g('chest'))); r.turn('Neck',yaw(g('nyaw'))@pitch(g('npitch'))); r.turn('Head',yaw(g('hyaw'))@pitch(g('hpitch'))@roll(g('hroll'))); r.solve()
    gaze=r.Q[r.i['Head']].copy(); neck=r.Q[r.i['Spine2']].copy(); r.S[r.i['Spine1']]=1+.013*br; r.S[r.i['Spine']]=1+.010*np.sin(2*np.pi*(t-h)/1.75-.7)
    r.turn('Spine2',yaw(g('by2'))@pitch(g('chest'))@roll(-2.2*load+1.2*before)); r.turn('Neck',yaw(g('nyaw')-1.2*reach)@pitch(g('npitch')-2.6*reach+1.0*before+.5*wob)); r.solve(); neck=.5*neck+.5*r.Q[r.i['Spine2']]; neck=np.linalg.svd(neck); neck=neck[0]@neck[2]
    r.hold('Head',gaze@yaw(.7*np.sin(2*np.pi*(t-h)/4.3))@pitch(.8*wob-1.2*reach+.8*load))
    dl,dr=4.2*before+3.0*load-1.2*bump(t,3.2,.6),-2.6*before-3.4*load
    for s,sg in (('L',-1),('R',1)):
        q=neck@rot((0,1,0),(-14-5*reach+9*load+5*before if s=='L' else 10-5*load)); p=r.P('Neck')+neck@(H('Scap'+s)-H('Neck'))+np.array([3 if s=='L' else 5,sg*(6 if s=='L' else 3),g('sl')+dl if s=='L' else g('sr')+dr]); p=p+np.array([g('slx'),g('sly'),g('slz')])*S(1.,2.,t)*(1-S(2.65,4.1,t))*(s=='L'); r.hold('Scap'+s,q,p)
    r.solve()
    # the left paw: planted behind, lifted, held out, planted in front
    A,B,C=np.array([-47.,5.,16.2]),np.array([g('pLx'),g('pLy'),g('pLz')]),np.array([-79.,12.5,14.]); pw=A*(1-swing)+B*swing; pw=pw*(1-reach)+C*reach; pw=pw+np.array([0,0,10.5*S(.3,.85,t)*(1-S(.95,2.1,t))+2.2*np.sin(np.pi*np.clip((t-2.6)/1.45,0,1))**2+.35*np.sin(2*np.pi*(t-h)/1.1)*S(1.7,2.1,t)*(1-reach)])
    out=S(.8,2.1,t)*(1-S(2.65,4.0,t))
    r.miss=[r.limb2('UArmL','FArmL','HandL',pw,np.array([.35,-1.,.1])*(1-out)+np.array(g('pole'))*out), r.limb2('UArmR','FArmR','HandR',(g('pRx'),g('pRy'),g('pRz')),(1.,g('elb'),.0))]
    fold=lift*(1-S(.95,1.95,t)); I3=np.eye(3); n_=world(g('mn')); d1,d2=world(g('mt')),world(g('toe')); d0=H('FingL')-H('HandL'); e0=np.array([-1.,0,0])
    Hh=frame(d1,n_)@frame(d0,(-1.,0,0)).T; Fh=frame(d2,n_)@frame(e0,(0,0,1.)).T                       # held out: the back of the paw to us, toes hanging
    r.hold('HandL',mix(I3,Hh,out)@rot((0,1,0),-34*fold)); r.hold('FingL',mix(I3,Fh,out)@rot((0,1,0),-40*fold)); r.hold('HandR',np.eye(3)); r.hold('FingR',np.eye(3))
    for s,sg,x in (('L',-1,40),('R',1,62)):
        hk=np.array([x+22.,MID+sg*24,17.5]); r.miss.append(r.limb2('Thigh'+s,'Calf'+s,'Hock'+s,hk,(-1,sg*.7,.25))); ft=np.array([x+0.,MID+sg*25,7.5])
        r.hold('Hock'+s,frame(ft-r.P('Hock'+s),(0,sg,0))@frame(H('Foot'+s)-H('Hock'+s),(0,sg,0)).T); r.hold('Foot'+s,np.eye(3)); r.hold('Toe'+s,np.eye(3))
    eL,eR=16*bump(t,1.32,.07)-9*bump(t,1.52,.09)+3*reach,18*bump(t,3.92,.07)-8*bump(t,4.12,.09)+2*reach
    r.turn('EarL',rot((0,0,1),g('ears')+eL)@rot((1,0,0),6+.4*eL)); r.turn('EarR',rot((0,0,1),-g('ears')-eR)@rot((1,0,0),-6-.4*eR))
    jaw=g('jaw')*(.55+.45*S(.7,2.0,t)-.22*S(2.9,3.8,t))+.7*np.sin(2*np.pi*(t-h)/.23)*S(1.6,2.1,t)*(1-S(2.7,3.3,t))*.5; r.turn('Jaw',pitch(jaw)); r.turn('Tong',pitch(jaw*.80)); r.turn('Tong1',pitch(4.)); r.turn('Tong2',pitch(7.))
    w=2*np.pi/2.7
    for k,(a,b),(am,ph) in zip(('Tail','Tail1','Tail2','Tail3'),TAIL,((2.,0),(5.,.7),(11.,1.5),(20.,2.4))): r.aim(k,a+am*(np.sin(w*(t-h)-ph)+np.sin(ph)),b+.35*am*(np.sin(w*(t-h)-ph-1.)+np.sin(ph+1.)))
    r.solve()
    return r
