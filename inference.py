import os
import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = os.path.join(SCRIPT_DIR, "model")
CKPT_DIR = os.path.join(SCRIPT_DIR, "output", "boft_lr1e-5_steps8000_nbf2")
##autodl-tmp/peft/examples/boft_dreambooth/output/boft_lr1e-5_steps8000_nbf1/unet/8000
#autodl-tmp/peft/examples/boft_dreambooth/output/boft_lr1e-5_steps8000_nbf2/unet/8000
#autodl-tmp/peft/examples/boft_dreambooth/output/boft_lr1e-4_steps15000_nbf2/unet/8000
STEP = 8000  # pick a step that exists under CKPT_DIR/unet/
ADAPTER_NAME = "small_style_boft_lr1e-5_steps8000_nbf2"  # must match your wandb_run_name (RUN_NAME in train_my.sh)

device = "cuda"
dtype = torch.float16

pipe = StableDiffusionPipeline.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype,
    safety_checker=None,
).to(device)

unet_adapter_dir = os.path.join(CKPT_DIR, f"unet/{STEP}", ADAPTER_NAME)
pipe.unet = PeftModel.from_pretrained(pipe.unet, unet_adapter_dir, adapter_name=ADAPTER_NAME)
pipe.unet.set_adapter(ADAPTER_NAME)

text_adapter_dir = os.path.join(CKPT_DIR, f"text_encoder/{STEP}", ADAPTER_NAME)
if os.path.exists(text_adapter_dir):
    pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, text_adapter_dir, adapter_name=ADAPTER_NAME)
    pipe.text_encoder.set_adapter(ADAPTER_NAME)

# prompt = "1girl, solo, cyberpunk hacker, short pink hair, neon visor, sitting in a dark room, multiple monitors, wires, intricate jacket, masterpiece, best quality"
prompt = "1boy, solo, modern sorcerer, black hoodie, glowing arcane symbols floating around hands, city street at night, rain, neon lights, masterpiece, best quality"
# prompt = "1girl, solo, gothic lolita, elegant black dress, parasol, cemetery background, full moon, pale skin, red eyes, detailed lace, masterpiece, best quality"
# prompt = "1girl, 1boy, gender_neutral, soft_features, platinum_hair, closed_eyes, peaceful, ethereal_glow, clean_lines, masterpiece"
image = pipe(prompt, num_inference_steps=30, guidance_scale=7.0).images[0]
os.makedirs("./inference_output_new", exist_ok=True)
image.save("./inference_output_new/out_step8000_nbf2_sorcerer_1.png")
print("saved inference_output_new/out_step8000_nbf2_sorcerer_1.png")


image = pipe(prompt, num_inference_steps=30, guidance_scale=7.0).images[0]
os.makedirs("./inference_output_new", exist_ok=True)
image.save("./inference_output_new/out_step8000_nbf2_sorcerer.png")
print("saved inference_output_new/out_step8000_nbf2_sorcerer.png")