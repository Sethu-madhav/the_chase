bash py.sh skirt.py out/nohair2.npz > skirt.log 2>&1; tail -1 skirt.log; bash py.sh eyes.py
bash py.sh scene.py out/v2.glb Girl=out/pc_Girl.npz Skirt=out/pc_Skirt.npz Hair_Back=out/pc_Hair_Back.npz Braid_L_Front=out/pc_Braid_L_Front.npz Braid_L_Side=out/pc_Braid_L_Side.npz Braid_R_Front=out/pc_Braid_R_Front.npz Braid_R_Side=out/pc_Braid_R_Side.npz Eye_L=out/pc_Eye_L.npz Eye_R=out/pc_Eye_R.npz
