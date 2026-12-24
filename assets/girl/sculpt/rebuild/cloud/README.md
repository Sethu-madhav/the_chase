# Rendering on a Modal L4 (tested 2026-12-23)

Box without admin rights: unpack Blender 5.3.1 into `~/blender`, then `bash setup.sh` (libraries), `bash nv.sh` (graphics half of the NVIDIA driver, needed for OptiX), then `bash go.sh OPTIX 32 64` (device, pictures, samples) with `girl_rig_light.blend` and `video_c.py` in the home folder.

- EEVEE does not work there: the sandbox gives no drawing access to the card (EGL_BAD_ACCESS, no Vulkan). Cycles works with OptiX and CUDA.
- 1280x720, 64 samples, denoised: 0.78 s a picture, 0.62 s with four renders at once on one card. Mac mini M4: Cycles about 3 s, EEVEE 0.4 s.
