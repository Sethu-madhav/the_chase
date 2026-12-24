"""Paints the empty swamp of a film shot (made by shot.py ... plate).  python plate.py <folder> <frame names of one shot> [plant=name,name]   -> NAME_b.npz: rgb (linear light, sharp), d (distance), c (what is what)"""
import sys,os,time,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from swamp import Swamp; from looks import LOOK
if __name__=='__main__':
    v=sys.argv; fo=v[1]; N=[a for a in v[2:] if '=' not in a]; pl=next((a[6:].split(',') for a in v[2:] if a.startswith('plant=')),[N[0]]); s=Swamp(LOOK[N[0][:3]]); s.plant([dict(np.load(f'{fo}/{n}.npz')) for n in pl])
    for n in N: t=time.time(); Z=dict(np.load(f'{fo}/{n}.npz')); B,i=s.paint(Z); c=np.where(Z['I']>100,0,Z['I']); np.savez(f'{fo}/{n}_b.npz',rgb=B.astype(np.float16),d=i['d'].astype(np.float32),c=c.astype(np.int16)); print('plate',n,B.shape,round(time.time()-t,1),flush=True)
