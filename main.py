from diffusers import StableDiffusionXLPipeline
import torch

print("Loading model... please wait")

model_id = "stabilityai/stable-diffusion-xl-base-1.0"

pipe = StableDiffusionXLPipeline.from_pretrained(
    model_id,
    use_safetensors=True
)

pipe = pipe.to("cpu")

print("Model loaded. Generating image...")

prompt = "cinematic poster, ultra realistic portrait, dramatic lighting, 4k"

image = pipe(prompt).images[0]
image.save("output.png")

print("DONE! Image saved as output.png")
