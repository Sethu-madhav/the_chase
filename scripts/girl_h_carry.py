# how she carries things: loops for the spear on strap and belt, and the places a spear or lily can sit (run inside girl_b_build.py)
import girl_pose as GP
from mathutils import Matrix; MX=GP.P
def place(name,M,bone):
    """an empty that rides on a bone; M = its place in the rest pose"""
    e=bpy.data.objects.new(name,None); e.empty_display_size=4; bpy.context.scene.collection.objects.link(e); e.parent=arm; e.parent_type='BONE'; e.parent_bone=MX+bone; b=arm.data.bones[MX+bone]; e.matrix_parent_inverse=Matrix.Identity(4); e.matrix_basis=(b.matrix_local@Matrix.Translation((0,b.length,0))).inverted()@Matrix(np.asarray(M).tolist()); e.hide_render=True; return e
def mtx(R,t): M=np.eye(4); M[:3,:3]=R; M[:3,3]=t; return M
# ---- the shaft rests on her belt at the left hip and on the strap behind her right shoulder
back=STRAP[:,2]<0; j=np.where(back)[0][np.abs(STRAP[back][:,1]-144.).argmin()]; hi=STRAP[j]+np.array([0,.0,-1.])*(1.0+1.55); a_=R(180-35); lo=waist(np.array([a_]),np.array([105.4]),2.5+.75+1.75)[0]; d=nrm(hi-lo); e1=nrm(np.array([0,0,-1.])-d*(-d[2])); e2=np.cross(e1,d); LOW=66.; print('spear on her back: belt',lo.round(1),'strap',hi.round(1),'butt',(lo-d*LOW).round(1),'point',(lo+d*(SL-LOW)).round(1),'lean',round(math.degrees(math.acos(d[1]))))
RB=np.stack([np.cross(d,e1),d,e1],1); place('Spear_BackLow',mtx(RB,lo),'Hips'); place('Spear_BackHigh',mtx(RB,hi),'Spine2'); bk_=bpy.data.objects['Spear_BackLow']; c=bk_.constraints.new('DAMPED_TRACK'); c.target=bpy.data.objects['Spear_BackHigh']; c.track_axis='TRACK_Y'
butt=bpy.data.objects.new('Spear_Back',None); butt.empty_display_size=4; bpy.context.scene.collection.objects.link(butt); butt.parent=bk_; butt.location=(0,-LOW,0); butt.hide_render=True
bag=Bag(); sq_=lambda q,p=.7:np.sign(q)*np.abs(q)**p; t=np.linspace(0,2*math.pi,56,endpoint=False)
def loop(c,dep,wid,w,shift,wf,col,seed): p=c-e1*(dep-1.75)+e1*(dep*sq_(np.cos(t)))[:,None]+e2*(wid*sq_(np.sin(t)))[:,None]+d*(shift+.35*np.sin(t))[:,None]; o_=nrm(p-(c-e1*(dep-1.75))); v,f=ribbon(p,o_,w,.42,True); bag.add(v,f,LE(v,col,seed),wf(v))
LC=rgb(120,74,46)
for sh in (-1.7,1.5): loop(hi+d*sh,2.9,2.05,1.9,0,tW,LC*(1+.12*sh/1.7),66)
hipw=lambda v:one(len(v),'Hips')
for sh in (-2.6,2.4): loop(lo+d*sh,3.6,2.15,2.2,0,hipw,LC*(1-.08*sh/2.4),67)
for c,wf in ((hi,tW),(lo,hipw)):                                   # a cord knot on each
    for sg in (1,-1): s=np.linspace(0,1,16); v,f=tube(c+e1*2.0+e2*(sg*(.3+1.7*s))[:,None]-np.array([0,1,0])*(4.6*s**1.3)[:,None]+e1*(.5*np.sin(s*3))[:,None],.22*(1-.3*s),7); bag.add(v,f,rgb(160,124,84),wf(v))
    v,f=ball(c+e1*2.1,(.8,.8,.7),12,18,.8); bag.add(v,f,rgb(150,112,74),wf(v))
bag.make('Girl_SpearLoops',leather)
# ---- in her hands: read off the standing pose (spear) and the picking pose (lily)
def hold(name,pose,M_of): b=GP.Body(arm); b.R,b.off,b.fix={},{},{}; q=pose(b); b.solve(); M=M_of(b,q); k=MX+'RightHand'; A=mtx(b.Q[k],b.p[k]-b.Q[k]@b.h[k]); return place(name,np.linalg.inv(A)@M,'RightHand')
hold('Spear_Hand',lambda b:GP.stand(b),lambda b,q:GP.spear_matrix(b,q[0],q[1],True)); hold('Lily_Hand',GP.pick,lambda b,q:GP.lily_matrix(b))
ls=np.array(bpy.context.scene['lily_slot']); ld=nrm(np.array(bpy.context.scene['lily_dir'])*[1,0,1]+[0,.34,0]); xx=nrm(np.cross([0,1,0],ld)); place('Lily_Hair',mtx(np.stack([xx,np.cross(ld,xx),ld],1),ls-ld*.5),'Head')
def follow(o,**k):
    for n,tg in k.items(): c=o.constraints.new('COPY_TRANSFORMS'); c.name=n; c.target=bpy.data.objects[tg]; c.influence=0
o=bpy.data.objects['Girl_Spear']; follow(o,OnBack='Spear_Back',InHand='Spear_Hand'); o.constraints['OnBack'].influence=1; follow(lily,InHair='Lily_Hair',InHand='Lily_Hand')
