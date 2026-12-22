"""blender -b environment.blend --python fixes_1_build.py -- <out.blend> : first bank: softer water edge, new grass, real mud, bark on the distant trees. Run after log_1_build.py; safe to re-run."""
import bpy,sys,os,math,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from env_lib import *; from tree_lib import *; from env_fix import *
OUT=sys.argv[-1]; rng=np.random.default_rng(88); D=bpy.data; veg=D.materials['Foliage']
c=D.collections.get('ShoreFix')
if c:
    for o in list(c.objects): D.objects.remove(o,do_unlink=True)
mud_material(); print('distant trunks with bark:',bark_far())
# ---------- grass: same places as before, better blades ----------
def renew(name,h,w,lean,c0,c1,rows,seed,cap=200.):
    o=D.objects[name]; me=o.data
    if 'new' in me: return
    n=len(me.vertices); v=np.empty(n*3,np.float32); me.vertices.foreach_get('co',v); v=v.reshape(-1,5,3); r=v[:,:2].mean(1); H=(v[:,4,2]-r[:,2])*h; k=(r[:,2]>-60)&(H>2); r,H=r[k].astype(float),np.minimum(H[k],cap); H=H*(1+.22*noise3(r*[1,1,0],.022,seed)); q=blades(name+'_new',r,H,w,lean,c0,c1,rows=rows,seed=seed); q['new']=1; o.data=q; print(name,'blades',len(r))
renew('Grass_Shore',1.18,2.0,.62,MD,LT,5,1); renew('Grass_Bank',1.10,2.2,.55,MD,LT,4,2); renew('Grass_Far',1.0,5.2,.45,rgb(74,102,46),rgb(134,154,74),4,3)
# ---------- mud bank: slopes into the water instead of ending in a step ----------
me=D.objects['MudBank'].data; prof=lambda e:np.interp(e,[-150,-105,-70,-42,-18,4,30,70,110],[-44,-32,-21,-12,-4.5,1.2,6.,10.,13.])
pf=lambda x,y:np.maximum(prof(y-shore(x)),height(x,y)+2.2)
if 'new' not in me:
    gm=D.objects['Ground'].data; v=np.empty(len(gm.vertices)*3,np.float32); gm.vertices.foreach_get('co',v); v=v.reshape(-1,3); e=v[:,1]-shore(v[:,0]); v[:,2]-=11*ss(110,150,v[:,0])*ss(545,505,v[:,0])*ss(-140,-90,e)*ss(74,50,e); gm.vertices.foreach_set('co',v.ravel()); gm.update()   # room for the paw prints
    v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); g=np.empty(len(me.vertices),np.float32); me.attributes['glow'].data.foreach_get('value',g); V=v.reshape(330,150,3).astype(float); g=g.reshape(330,150); X,Y,Z=V[...,0],V[...,1],V[...,2]; MX0,MX1=96,560; ex=np.minimum(ss(MX0,MX0+55,X),1-ss(MX1-70,MX1,X)); e=Y-shore(X); top=58+16*np.sin(X/31); em=ex*ss(-60,-42,e)*(1-ss(top,top+34,e)); det=np.where(em>.35,(Z-(height(X,Y)-3.5*(1-em)))/np.maximum(em,.35)-8.,0.)*ss(.35,.8,em)
    dy=Y[0,1]-Y[0,0]; ex_y=np.arange(Y[0,0]-dy*32,Y[0,0]-dy*.5,dy); k=len(ex_y); X2=np.concatenate([np.repeat(X[:,:1],k,1),X],1); Y2=np.concatenate([np.repeat(ex_y[None],330,0),Y],1); det=np.concatenate([np.zeros((330,k)),det],1); g=np.concatenate([np.zeros((330,k)),g],1); e=Y2-shore(X2); wob=9*np.sin(X2/37.)+6*np.sin(X2/17.+2); m=np.minimum(ss(MX0,MX0+70,X2+wob),1-ss(MX1-80,MX1,X2+wob))*ss(-122,-95,e)*(1-ss(62,96,e+wob)); P=np.stack([X2,Y2,0*X2],-1).reshape(-1,3); n1,n2=noise3(P,.045,3).reshape(X2.shape),noise3(P,.21,4).reshape(X2.shape); Z2=(height(X2,Y2)-3.5)*(1-m)+m*(pf(X2,Y2)+det+1.6*n1+.5*n2)
    q=mesh('MudBank_new',np.stack([X2,Y2,Z2],-1).reshape(-1,3),grid(*X2.shape),rgb(112,82,58),D.materials['Mud'],glow=np.maximum(g,ss(.55,.95,-n1)*.8*(m>.5)).ravel()); q['new']=1; D.objects['MudBank'].data=q
def bed(x,y):
    e=y-shore(x); wob=9*np.sin(x/37.)+6*np.sin(x/17.+2); m=np.minimum(ss(96,166,x+wob),1-ss(480,560,x+wob))*ss(-122,-95,e)*(1-ss(62,96,e+wob)); return height(x,y)*(1-m)+m*pf(x,y)
water_sheet(bed,[(-170,60)])
fl=D.objects.get('FallenLeaves')                                   # leaves lie on the new surface
if fl and 'new' not in fl.data:
    n=len(fl.data.vertices); v=np.empty(n*3,np.float32); fl.data.vertices.foreach_get('co',v); v=v.reshape(-1,11,3); c_=v.mean(1); z=np.maximum(bed(c_[:,0],c_[:,1]),0)+1.6; v[...,2]+=(z-v[...,2].min(1))[:,None]; fl.data.vertices.foreach_set('co',v.ravel()); fl.data['new']=1
# ---------- tufts, pebbles and a grassy fringe break up the straight edge ----------
TU=[tussock('Tuft_A',380,12,58,1,MD,LT),tussock('Tuft_B',260,9,44,2,MD,rgb(140,160,72)),tussock('Tuft_C',480,16,72,3,rgb(66,96,42),rgb(132,150,64))]; n=0
for x in np.arange(-2300,2300,34.):
    x=x+rng.normal(0,14); inmud=120<x<540
    if rng.random()<(.86 if inmud else .42): continue
    e=rng.uniform(-40,6) if not inmud else rng.uniform(62,84); y=e+float(shore(x)); put(TU[rng.integers(3)],'ShoreFix',(x,y,max(float(bed(x,y)),-4)),rng.random()*6.28,rng.uniform(.55,1.05),name='ShoreTuft'); n+=1
for x,e,s in ((112,-8,.9),(134,30,.7),(560,-14,1.),(536,24,.8),(150,64,.7),(505,66,.8)): put(TU[int(x)%3],'ShoreFix',(x,e+float(shore(x)),float(bed(x,e+shore(x)))),x,s,name='ShoreTuft')
k=420; x=np.r_[rng.uniform(-1700,1500,k),rng.uniform(120,540,210)]; e=np.r_[rng.normal(-22,16,k),rng.normal(-16,26,210)]; y=e+shore(x); z=bed(x,y); q=(z<14); put(pebbles('Pebbles',np.stack([x,y,z],1)[q],(.9+2.6*rng.random(len(x))**3)[q],5),'ShoreFix',name='Pebbles')
D.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=OUT,compress=True); print('saved fixes: tufts',n)
