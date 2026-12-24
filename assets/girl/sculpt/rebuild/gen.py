"""Queue 3D jobs on a running ComfyUI. Mirrors Comfy-Org's official TRELLIS.2 / Pixal3D template.
usage: gen.py <name> <trellis|mv> <image> <seed> [res=1536] [faces=700000] [light=80000] [tex=4096] [remesh=1024]"""
import json, sys, time, urllib.request

name, kind, image, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
o = dict(res=1536, faces=700000, light=80000, tex=4096, remesh=1024, color=1, steps=12, smooth=2)
o.update({k: int(v) for k, v in (a.split('=') for a in sys.argv[5:])})
G = {}

def n(id, cls, **kw):
    G[id] = {'class_type': cls, 'inputs': kw}
    return lambda i=0: [id, i]

def load(id, img):
    # LoadImage's mask is 1 where transparent
    im = n(id, 'LoadImage', image=img); inv = n(id + 'i', 'InvertMask', mask=im(1))
    return im, inv

def sampler(id, model, c, latent, steps, cfg, sched, s):
    return n(id, 'KSampler', model=model(), positive=c(0), negative=c(1), latent_image=latent, seed=s, steps=steps,
             cfg=cfg, sampler_name='euler', scheduler=sched, denoise=1.0)

clip = n('clip', 'CLIPVisionLoader', clip_name='dino_v3_L_naf_fp32.safetensors')
svae = n('svae', 'VAELoader', vae_name='trellis_2_shape_vae_bf16.safetensors')
tvae = n('tvae', 'VAELoader', vae_name='trellis_2_texture_vae_bf16.safetensors')
if kind == 'trellis':
    unet = n('unet', 'UNETLoader', unet_name='trellis_2_bf16.safetensors', weight_dtype='default')
    im, m = load('img', image)
    crop = n('crop', 'ImageCropToMask', images=im(0), masks=m(), width=1024, height=1024, pad_factor=1.0, grow_mask=0, background='#000000')
    cond = n('cond', 'Trellis2Conditioning', clip_vision_model=clip(), image=crop())
else:
    unet = n('unet', 'UNETLoader', unet_name='pixal3d_multiview_bf16.safetensors', weight_dtype='default')
    f, b = image.split(',')
    views = {}
    for k, p in (('front', f), ('back', b)):
        im, m = load(k, p)
        views[k] = n(k + 'c', 'ImageCropToMask', images=im(0), masks=m(), width=1024, height=1024, pad_factor=1.1, grow_mask=0, background='#000000')()
    cond = n('cond', 'Pixal3DMultiViewConditioning', clip_vision_model=clip(), fov=20.0, **views)

g1 = n('g1', 'CFGOverride', model=unet(), cfg=1.0, start_percent=0.667, end_percent=1.0)
g1 = n('g1r', 'RescaleCFG', model=g1(), multiplier=0.7)
g1 = n('g1s', 'ModelSamplingSD3', model=g1(), shift=5.0)
g2 = n('g2', 'CFGOverride', model=unet(), cfg=1.0, start_percent=0.769, end_percent=1.0)
g2 = n('g2r', 'RescaleCFG', model=g2(), multiplier=0.5)

s0 = sampler('s0', g1, cond, n('empty', 'EmptyTrellis2LatentStructure', batch_size=1)(), 12, 7.5, 'normal', seed)
vox = n('vox', 'VaeDecodeStructureTrellis2', samples=s0(), vae=svae(), resolution='32')
sh = n('sh', 'Trellis2ShapeStage', positive=cond(0), negative=cond(1), voxel=vox())
s1 = sampler('s1', g2, sh, sh(2), 20, 7.5, 'normal', seed + 1)
up = n('up', 'Trellis2UpsampleStage', positive=sh(0), negative=sh(1), shape_latent=s1(), vae=svae(), target_resolution=o['res'])
s2 = sampler('s2', g2, up, up(2), o['steps'], 7.5, 'simple', seed + 2)
mesh = n('mesh', 'VaeDecodeShapeTrellis', samples=s2(), vae=svae())
tx = n('tx', 'Trellis2TextureStage', positive=up(0), negative=up(1), shape_latent=s2())
s3 = sampler('s3', unet, tx, tx(2), 12, 1.0, 'normal', seed + 3)
col = n('col', 'VaeDecodeTextureTrellis', samples=s3(), vae=tvae(), shape_subdivides=mesh(1))
high = n('high', 'RemeshMesh', **{'mesh': mesh(), 'resolution': o['remesh'], 'sign_mode': 'solid', 'sign_mode.fill': 20.0, 'sign_mode.qef': False,
         'band': 1.0, 'project_back': 0.0, 'fix_poles': False, 'smooth_iters': o['smooth'], 'drop_small_components': 0.001, 'precluster_max_verts': 20000000})
if not o['color']:
    for k in ('tx', 's3', 'col', 'tvae'): G.pop(k)
    d = n('d', 'DecimateMesh', mesh=high(), target_face_count=o['faces'], placement_mode='midpoint')
    d = n('dn', 'MeshSmoothNormals', mesh=d(), crease_angle=180.0)
    n('save', 'SaveGLB', mesh=n('g', 'MeshToFile3D', mesh=d())(), filename_prefix=f'{name}_full')
else:
    for tag, faces in (('full', o['faces']), ('light', o['light'])):
        if not faces: continue
        t = tag
        d = n(t + 'd', 'DecimateMesh', mesh=high(), target_face_count=faces, placement_mode='midpoint')
        d = n(t + 'n', 'MeshSmoothNormals', mesh=d(), crease_angle=180.0)
        u = n(t + 'u', 'UnwrapMesh', mesh=d(), segmenter='pec', resolution=o['tex'], padding=4, weld_distance=0.0002)
        bk = n(t + 'b', 'BakeTextureFromVoxel', mesh=u(), voxel_colors=col(), texture_size=o['tex'], reference_mesh=mesh())
        nm = n(t + 'nm', 'BakeNormalMapFromMesh', low_poly=u(), high_poly=high(), resolution=o['tex'], cage_distance=0.02, ignore_backfaces=True)
        a = n(t + 'a', 'ApplyTextureToMesh', mesh=u(), base_color=bk(0), metallic=bk(1), roughness=bk(2), normal_map=nm())
        a = n(t + 'as', 'MeshSmoothNormals', mesh=a(), crease_angle=180.0)
        n(t + 'save', 'SaveGLB', mesh=n(t + 'g', 'MeshToFile3D', mesh=a())(), filename_prefix=f'{name}_{tag}')

def api(p, d=None):
    r = urllib.request.Request('http://127.0.0.1:8188/api/' + p, json.dumps(d).encode() if d else None, {'Content-Type': 'application/json'})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: sys.exit(e.read().decode()[:3000])

t0 = time.time(); pid = api('prompt', {'prompt': G})['prompt_id']
print(name, 'queued', pid, flush=True)
while True:
    h = api('history/' + pid)
    if pid in h: break
    time.sleep(2)
st = h[pid]['status']
print(name, st['status_str'], round(time.time() - t0), 's')
for k, m in st['messages']:
    if k == 'execution_error': print(m['node_id'], m['node_type'], m['exception_message'][:1500])
json.dump(G, open(f'/home/dev/{name}_workflow_api.json', 'w'), indent=1)
