"""writes the pictures that go into the Blender and glb files : tx/<full|light>/..."""
import sys,os,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
ver=sys.argv[1]; src='pt/tx_%s.npz' if ver=='full' else 'pt/lx_%s.npz'; o=f'tx/{ver}'; os.makedirs(o,exist_ok=True); J=[]
for p in ('Head','Body','Skirt','Hair','Braids','Eyes','Spear'):
    d=np.load(src%p); S=d['base'].shape[0]; half=lambda I,m:I if I.shape[0]<=m else cv2.resize(I,(m,m),interpolation=cv2.INTER_AREA)
    J.append((f'{o}/{p}_color.jpg',d['base'][...,::-1],95)); J.append((f'{o}/{p}_glb.jpg',half(d['full'],4096)[...,::-1],93)); r=half(d['rm'],min(4096,max(1024,S//2))); J.append((f'{o}/{p}_rough.jpg',np.dstack([r[...,1],r[...,0],np.full(r.shape[:2],255,'u1')]),90))
    if p in('Head','Body'): J.append((f'{o}/{p}_gold.png',d['gold'],9))
def w(j): cv2.imwrite(j[0],j[1],[cv2.IMWRITE_JPEG_QUALITY,j[2],cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444] if j[0].endswith('jpg') else [cv2.IMWRITE_PNG_COMPRESSION,6]); return j[0],os.path.getsize(j[0])//1024
print(*ThreadPoolExecutor(5).map(w,J),sep='\n')
