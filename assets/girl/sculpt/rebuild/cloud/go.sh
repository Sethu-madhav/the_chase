. ~/env.sh; export DEV=$1 NPIC=$2 SAMP=$3; ~/blender/blender -b girl_rig_light.blend -P video_c.py -- ~/out_$1_$3 Run 2>&1 | grep -E 'ROW|DONE|Error|rror:' 
