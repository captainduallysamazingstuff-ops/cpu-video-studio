"""Low-memory photo -> video engine. Peak RAM ~3 GB (models are loaded in two stages)."""
import gc, os, sys
import numpy as np, torch

BASE_ID = "emilianJR/epiCRealism"
_PATTERNS = ["model_index.json", "scheduler/*", "unet/config.json", "vae/*.json", "vae/diffusion_pytorch_model.safetensors",
             "tokenizer/*", "text_encoder/config.json", "text_encoder/model.safetensors"]
def base_dir(need_unet=False):
    from huggingface_hub import snapshot_download
    pats = list(_PATTERNS) + (["unet/diffusion_pytorch_model.safetensors"] if need_unet else [])
    return snapshot_download(BASE_ID, allow_patterns=pats)

DT = torch.bfloat16

def _free():
    gc.collect()
    if os.environ.get('DBG'):
        import psutil; print('RSS MB', psutil.Process().memory_info().rss>>20, flush=True)


CACHE = os.path.join(os.path.expanduser("~"), ".cache", "cpu-video-studio")

def _merge_unet(path):
    """Lean merge: streams tensors straight into a bf16 model. Peak RAM ~2.7 GB (was ~6 GB)."""
    import json
    from accelerate import init_empty_weights
    from diffusers import UNetMotionModel
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    here = os.path.dirname(os.path.abspath(__file__))
    cfg_file = next(p for p in (os.path.join(here, "unet_motion_config.json"),
                                os.path.join(getattr(sys, "_MEIPASS", here), "unet_motion_config.json")) if os.path.exists(p))
    cfg = json.load(open(cfg_file))
    unet_file = os.path.join(base_dir(True), "unet", "diffusion_pytorch_model.safetensors")
    ad_file = hf_hub_download("ByteDance/AnimateDiff-Lightning", "animatediff_lightning_4step_diffusers.safetensors")
    sd = {}
    for f in (unet_file, ad_file):
        with safe_open(f, "pt", device="cpu") as fh:
            for k in fh.keys():
                sd[k] = fh.get_tensor(k).to(DT)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with init_empty_weights():
        m = UNetMotionModel.from_config(cfg)
    m.load_state_dict(sd, strict=True, assign=True)
    del sd; _free()
    left = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.device.type == "meta"]
    if left: raise RuntimeError("merge incomplete: " + ", ".join(left[:5]))
    m = m.to(DT)
    os.makedirs(path + ".tmp", exist_ok=True)
    m.save_pretrained(path + ".tmp")
    if os.path.exists(path): import shutil; shutil.rmtree(path)
    os.replace(path + ".tmp", path)

def _get_unet(progress):
    """Merged video UNet, built once (needs ~5-6 GB incl. swap), then loaded lean (~2.6 GB) forever after."""
    from diffusers import UNetMotionModel
    path = os.path.join(CACHE, "unet_epic_4step")
    if not os.path.exists(os.path.join(path, "config.json")):
        progress("One-time setup: preparing video model (a few minutes, only the first time)...", 12)
        _merge_unet(path)
    progress("Loading video model...", 20)
    return UNetMotionModel.from_pretrained(path, torch_dtype=DT, low_cpu_mem_usage=True)

def generate(photo, motion, out_path, size=384, frames=8, steps=4, seed=0, progress=lambda msg, pct: None):
    from PIL import Image
    from transformers import CLIPTokenizer, CLIPTextModel, CLIPVisionModelWithProjection, CLIPImageProcessor
    from diffusers import AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import imageio
    torch.set_num_threads(os.cpu_count() or 2)

    # ---- Stage 1: read photo + text with small encoders, keep only the tiny results ----
    progress("Reading your photo and description...", 5)
    img = Image.open(photo).convert("RGB")
    w, h = img.size; s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))
    BASE = base_dir()
    with torch.inference_mode():
        tok = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=DT, low_cpu_mem_usage=True)
        def enc(t):
            ids = tok(t, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
            return te(ids)[0]
        prompt_embeds = enc(motion).clone()
        neg_embeds = enc("bad quality, blurry, distorted").clone()
        del te, tok; _free()
        ie = CLIPVisionModelWithProjection.from_pretrained("h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=DT, low_cpu_mem_usage=True)
        proc = CLIPImageProcessor()
        px = proc(img, return_tensors="pt").pixel_values.to(DT)
        ip_embeds = ie(px).image_embeds[None, :].clone()   # [1,1,1024]
        del ie, proc; _free()

    # ---- Stage 2: video model (text/image encoders are no longer in memory) ----
    progress("Loading video model (first run downloads ~3 GB)...", 15)
    unet = _get_unet(progress)
    pipe = AnimateDiffPipeline.from_pretrained(BASE, unet=unet, text_encoder=None, tokenizer=None, motion_adapter=None,
                                               safety_checker=None, feature_extractor=None, torch_dtype=DT, low_cpu_mem_usage=True)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin", image_encoder_folder=None)
    _free(); print('ip loaded', flush=True)
    pipe.set_ip_adapter_scale(0.8)
    pipe.enable_attention_slicing(); pipe.vae.enable_slicing(); _free()

    def cb(p, i, t, d):
        progress(f"Making your video... {i+1}/{steps}", 25 + 65 * (i + 1) / steps); return d
    progress("Making your video...", 25)
    with torch.inference_mode():
        res = pipe(prompt_embeds=prompt_embeds, negative_prompt_embeds=neg_embeds, ip_adapter_image_embeds=[ip_embeds],
                   num_frames=frames, height=size, width=size, guidance_scale=1.0, num_inference_steps=steps,
                   callback_on_step_end=cb, generator=torch.Generator("cpu").manual_seed(seed))
    fr = res.frames[0]
    progress("Saving...", 95)
    imageio.mimsave(out_path, [np.array(f) for f in fr], fps=8, macro_block_size=1)
    del pipe, unet; _free()
    return fr

if __name__ == "__main__":
    import sys, time, resource
    t = time.time()
    generate(sys.argv[1], sys.argv[2], "test.mp4", progress=lambda m, p: print(f"{p:.0f}% {m}", flush=True))
    print("secs", time.time() - t, "peak MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
