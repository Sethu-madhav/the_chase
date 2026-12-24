"""do the layers of her skirt keep their order? blender -b girl_rig_light.blend -P rig/sheets.py -- every [Name ...]   share of cloth points that slipped through the layer below them"""
import bpy,sys,numpy as np
a=sys.argv[sys.argv.index('--')+1:]; ev=int(a[0]); A=bpy.data.objects['GirlRig']; S=bpy.data.objects['Skirt']; sc=bpy.context.scene; at=S.data.attributes
def rd(o,k,n=1,ty=float): q=np.zeros(len(o)*n,ty); o.foreach_get(k,q); return q.reshape(-1,n) if n>1 else q
s=rd(S.data.vertices,'co',3); J=rd(at['fit_under'].data,'value',1,np.int32); sd=rd(at['fit_side'].data,'value'); gp=rd(at['fit_gap'].data,'value'); I=np.flatnonzero((np.abs(sd)>.5)&(J>=0)); J=J[I]; sd=sd[I,None]; print('ROW layered points',len(I),'of',len(s))
for n in a[1:] or [x.name for x in bpy.data.actions]:
    act=bpy.data.actions[n]; A.animation_data.action=act; A.animation_data.action_slot=act.slots[0]; R=[]; W=np.zeros(len(I))
    for f in range(1,int(act.frame_end)+1,ev):
        sc.frame_set(f); m=S.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; q=rd(m.vertices,'co',3); nr=rd(m.vertices,'normal',3); g=((q[I]-q[J])*nr[I]*sd).sum(1); W+=g<-.0003; R.append(((g<-.0003).mean()*100,-np.percentile(g,.5)*1000))
    R=np.array(R); k=W>.3*len(R); print('ROW %-16s slipped through: mean %.2f%% worst %.2f%% (picture %d), %.1f mm | often at rest place'%(n,R[:,0].mean(),R[:,0].max(),1+ev*R[:,0].argmax(),R[:,1].max()),np.round(np.median(s[I][k],0),2) if k.any() else '-',k.sum(),'gap',np.round(np.median(gp[I][k])*1000,1) if k.any() else '',flush=True)
