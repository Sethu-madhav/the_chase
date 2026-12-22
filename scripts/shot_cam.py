"""The painting's camera and where things stand in it (cm). Painting pixels are 858 x 1184; the horizon is at row 383."""
import numpy as np,math
W,H=858,1184; LENS=40.; F=LENS/36*H; HORIZON=383.; CAM=np.array([0.,-1300.,220.]); TILT=math.atan((H/2-HORIZON)/F)   # camera looks down by TILT
def project(P):
    q=np.atleast_2d(P)-CAM; c,s=math.cos(TILT),math.sin(TILT); d=q[:,1]*c-q[:,2]*s; u=q[:,1]*s+q[:,2]*c; return np.stack([W/2+F*q[:,0]/d,H/2-F*u/d,d],1)
def ray(px,py):
    """world direction through a painting pixel"""
    x,u=(px-W/2)/F,(H/2-py)/F; c,s=math.cos(TILT),math.sin(TILT); return np.array([x,c+u*s,-s+u*c])
def on_plane(px,py,z=0.): d=ray(px,py); return CAM+d*(z-CAM[2])/d[2]
TIGER_S=3.05; TIGER_YAW=32.40; TIGER_AT=(115.0,161.2,28.0)      # where the point under its chest stands
def tiger_matrix(at=TIGER_AT,yaw=TIGER_YAW,s=TIGER_S,pivot=(-40.,6.1,0.)):
    a=math.radians(90+yaw); R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])*s; M=np.eye(4); M[:3,:3]=R; M[:3,3]=np.array(at)-R@np.array(pivot); return M
