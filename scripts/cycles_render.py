"""Render any of our show scripts with Cycles instead of EEVEE (on this Mac or on a rented NVIDIA card).
blender -b scene.blend --python cycles_render.py -- <show script> <its own arguments...>      CYCLES_SAMPLES=64 by default"""
import bpy,sys,os,time
i=sys.argv.index('--'); show=os.path.abspath(sys.argv[i+1]); sys.argv=sys.argv[:i+1]+sys.argv[i+2:]
def gpu():
    p=bpy.context.preferences.addons['cycles'].preferences
    for k in ('OPTIX','CUDA','METAL'):
        try: p.compute_device_type=k
        except TypeError: continue
        p.get_devices(); d=[x for x in p.devices if x.type==k]
        if d:
            for x in p.devices: x.use=x.type==k
            print('CYCLES device',k,[x.name for x in d],flush=True); return k
    print('CYCLES device: none, using the processor',flush=True)
K=gpu(); NEED=os.environ.get('CYCLES_NEED_GPU'); 
if NEED and K not in ('OPTIX','CUDA'): sys.exit('no NVIDIA card found')
def cyc():
    sc=bpy.context.scene; c=sc.cycles; sc.render.engine='CYCLES'; c.device='GPU' if K else 'CPU'; c.samples=int(os.environ.get('CYCLES_SAMPLES',64)); c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.use_denoising=True; c.denoiser='OPTIX' if K=='OPTIX' else 'OPENIMAGEDENOISE'; c.max_bounces=8; c.diffuse_bounces=2; c.glossy_bounces=3; c.transmission_bounces=4; c.transparent_max_bounces=24; c.sample_clamp_indirect=4.; c.caustics_reflective=c.caustics_refractive=False; sc.render.use_persistent_data=True
T=[time.time()]
def tick(f): print(f'FRAME {f} {time.time()-T[0]:.1f}s',flush=True); T[0]=time.time()
s=open(show).read(); a='bpy.ops.render.render(write_still=True)'; assert a in s; s=s.replace(a,'_cyc(); '+a+'; _tick(bpy.context.scene.frame_current)'); g={'__name__':'__main__','__file__':show,'_cyc':cyc,'_tick':tick}; exec(compile(s,show,'exec'),g)
