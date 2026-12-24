import sys,cv2,glob,numpy as np
o,cols,sc=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); I=[cv2.resize(cv2.imread(f),None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA) for f in sys.argv[4:]]; I+=[I[0]*0]*(-len(I)%cols); cv2.imwrite(o,np.vstack([np.hstack(I[i:i+cols]) for i in range(0,len(I),cols)]))
