import json, os, torch

FLUX2 = "black-forest-labs/FLUX.2-klein-base-4B"
FLUX3 = "black-forest-labs/flux-3-image-klein-base"

# A full scene caption, so E0 needs no prompt upsampler.
E0_CAPTION = ("A wide-angle wildlife photograph of a red fox standing alert in a snow-covered forest clearing "
              "at golden hour. The fox is centered in the frame, its thick orange winter coat contrasting with "
              "fresh white snow. Snow-laden pine trees fill the softly blurred background, and low warm sunlight "
              "rakes across the scene from the left.")

def force_native_attention(tf):
    try: tf.set_attention_backend("native"); print("attention backend: native")
    except Exception as e: print("could not set attention backend (fine if already SDPA):", e)

def load(model, dtype=torch.bfloat16):
    if model == "flux2":
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(FLUX2, torch_dtype=dtype).to("cuda")
        def run(prompt, h, w, steps, seed):
            return pipe(prompt=prompt, height=h, width=w, guidance_scale=4.0, num_inference_steps=steps,
                        generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        return pipe, pipe.transformer, run
    if model == "flux3":
        from diffusers import ModularPipeline
        blocks = ModularPipeline.from_pretrained(FLUX3).blocks
        if "prompt_upsampler" in blocks.sub_blocks:
            blocks.sub_blocks.pop("prompt_upsampler")          # we pass cached full captions instead
        pipe = blocks.init_pipeline(FLUX3)
        pipe.load_components(dtype={"vae": torch.float32, "default": dtype})
        pipe.to("cuda")
        tf = pipe.transformer if hasattr(pipe, "transformer") else pipe.components["transformer"]
        def run(prompt, h, w, steps, seed):
            return pipe(prompt=prompt, height=h, width=w, num_inference_steps=steps,
                        generator=torch.Generator().manual_seed(seed), output="images")[0]
        return pipe, tf, run
    raise ValueError(model)

def make_captions(prompts, path):
    """FLUX.3 expects full scene captions: run the upsampler once per prompt and cache the result."""
    caps = json.load(open(path)) if os.path.exists(path) else {}
    todo = [p for p in prompts if p not in caps]
    if not todo: return caps
    from diffusers import ModularPipeline
    try:
        blocks = ModularPipeline.from_pretrained(FLUX3).blocks
        up = blocks.sub_blocks.pop("prompt_upsampler").init_pipeline(FLUX3)
        up.load_components(dtype=torch.bfloat16); up.to("cuda")
        for p in todo: caps[p] = up(prompt=p).get("prompt")
    except Exception as e:
        print("upsampler-only pipeline failed:", e, "-> using the full pipeline once per prompt")
        full = ModularPipeline.from_pretrained(FLUX3)
        full.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16}); full.to("cuda")
        for p in todo:
            caps[p] = full(prompt=p, height=256, width=256, num_inference_steps=1, output=["prompt"])["prompt"]
        up = full
    json.dump(caps, open(path, "w"), indent=1)
    del up; torch.cuda.empty_cache()
    return caps