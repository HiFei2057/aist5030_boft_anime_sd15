import os
import torch
from diffusers import StableDiffusionPipeline

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = os.path.join(SCRIPT_DIR, "model")  # or "runwayml/stable-diffusion-v1-5"
device = "cuda"
dtype = torch.float16

pipe = StableDiffusionPipeline.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype,
    safety_checker=None,
).to(device)

prompt = "1girl, solo, gothic lolita, elegant black dress, parasol, cemetery background, full moon, pale skin, red eyes, detailed lace, masterpiece, best quality"
image = pipe(prompt, num_inference_steps=30, guidance_scale=7.0).images[0]
os.makedirs("./inference_output_new", exist_ok=True)
image.save("./inference_output_new/base_out_gothiclolita_1.png")
print("saved inference_output_new/base_out_gothiclolita_1.png")