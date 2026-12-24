import re
s=open('geo.py').read(); s=s.replace("g=trimesh.load('out/v2.glb',process=False).geometry","g={'Spear':trimesh.Trimesh(np.load('pt/bv_Spear.npy')[:,[0,2,1]]*[1,1,-1]+[.95,0,0],np.load('pt/bf_Spear.npy'),process=False)}")
exec(s); from fields import run; run('Spear',25)
