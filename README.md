# ComfyUI sd_forge_multidiffusion Port

This custom node ports the `sd_forge_multidiffusion` model wrapper into ComfyUI.

Made primarily because the Anima model doesn't work with upscaling above 1536x1536. Recommended settings: Mixture of Diffusers, tile width/height = base image width/height, tile overlap = 128, tile batch size = 4.
