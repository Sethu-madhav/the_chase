"""load body/head into T-pose picture pixels: x, Y=-row, z front"""
import json,numpy as np,trimesh
def man(p):
    m=trimesh.load(p,force='mesh',process=False); m=trimesh.Trimesh(np.asarray(m.vertices),np.asarray(m.faces),process=False); m.merge_vertices(merge_tex=True,merge_norm=True); return m
def body(p):
    b=man(p); v=b.vertices; pb=np.ptp(v[:,0])/1416.; b.vertices=np.c_[750+(v[:,0]-(v[:,0].max()+v[:,0].min())/2)/pb,-1837+(v[:,1]-v[:,1].min())/pb,v[:,2]/pb]; return b
def head(p,fj):
    h=man(p); f=json.load(open(fj)); hv=h.vertices*f['s']+f['d']; h.vertices=np.c_[750+(hv[:,0]-f['cx'])/f['px'],-287+(hv[:,1]-f['top'])/f['px'],hv[:,2]/f['px']]; return h
