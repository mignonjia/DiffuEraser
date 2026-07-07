import torch
import os 
import time
import argparse
from PIL import Image
from diffueraser.speedups import (
    apply_dispatch_attention_processors,
    apply_torch_compile,
    install_diffusers_attention_backend,
    install_dispatch_attention_processors,
    install_lora_adapter_compat_patch,
)
from propainter.inference import Propainter, get_device


class MemoryVideoWriter:
    def __init__(self, cv2_module, frames):
        self.cv2 = cv2_module
        self.frames = frames
        self.opened = True

    def isOpened(self):
        return self.opened

    def write(self, frame):
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        self.frames.append(Image.fromarray(rgb.astype("uint8")))

    def release(self):
        self.opened = False

def main():

    ## input params
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_video', type=str, default="examples/example3/video.mp4", help='Path to the input video')
    parser.add_argument('--input_mask', type=str, default="examples/example3/mask.mp4" , help='Path to the input mask')
    parser.add_argument('--video_length', type=int, default=10, help='The maximum length of output video')
    parser.add_argument('--mask_dilation_iter', type=int, default=8, help='Adjust it to change the degree of mask expansion')
    parser.add_argument('--max_img_size', type=int, default=960, help='The maximum length of output width and height')
    parser.add_argument('--save_path', type=str, default="results" , help='Path to the output')
    parser.add_argument('--ref_stride', type=int, default=10, help='Propainter params')
    parser.add_argument('--neighbor_length', type=int, default=10, help='Propainter params')
    parser.add_argument('--subvideo_length', type=int, default=50, help='Propainter params')
    parser.add_argument('--base_model_path', type=str, default="weights/stable-diffusion-v1-5" , help='Path to sd1.5 base model')
    parser.add_argument('--vae_path', type=str, default="weights/sd-vae-ft-mse" , help='Path to vae')
    parser.add_argument('--diffueraser_path', type=str, default="weights/diffuEraser" , help='Path to DiffuEraser')
    parser.add_argument('--propainter_model_dir', type=str, default="weights/propainter" , help='Path to priori model')
    parser.add_argument('--in_memory_priori', action='store_true', help='Keep ProPainter priori frames in memory instead of writing/reading priori.mp4')
    parser.add_argument('--tensorized_inputs', action='store_true', help='Use batched tensor preparation for DiffuEraser inputs')
    parser.add_argument('--attention_backend', type=str, default='', help='Optional diffusers attention backend, e.g. _flash_3, flash, _native_flash, native')
    parser.add_argument('--force_fa3_available', action='store_true', help='Treat FlashAttention-3 as available when flash_attn_interface is installed')
    parser.add_argument('--coerce_attn_bias_mask_to_bool', action='store_true', help='Coerce floating attention bias masks to bool for flash backends')
    parser.add_argument('--patch_attn_processors_to_dispatch', action='store_true', help='Replace diffusers AttnProcessor2_0 processors with attention_dispatch-backed processors')
    parser.add_argument('--torch_compile', type=str, default='', help='Comma-separated DiffuEraser pipeline components to torch.compile, e.g. unet,brushnet')
    parser.add_argument('--torch_compile_kwargs', type=str, default='', help='JSON kwargs for torch.compile. Empty uses reduce-overhead defaults')
    args = parser.parse_args()

    if args.attention_backend:
        install_diffusers_attention_backend(
            args.attention_backend,
            force_fa3_available=args.force_fa3_available,
            coerce_attn_bias_mask_to_bool=args.coerce_attn_bias_mask_to_bool,
        )
        if args.patch_attn_processors_to_dispatch:
            install_dispatch_attention_processors(args.attention_backend)

    from diffueraser.diffueraser import DiffuEraser

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    priori_path = os.path.join(args.save_path, "priori.mp4")                        
    output_path = os.path.join(args.save_path, "diffueraser_result.mp4") 
    
    ## model initialization
    device = get_device()
    # PCM params
    ckpt = "2-Step"
    lora_patch_stats = install_lora_adapter_compat_patch()
    if lora_patch_stats:
        print(f"DiffuEraser LoRA compat patch: {lora_patch_stats}", flush=True)
    video_inpainting_sd = DiffuEraser(device, args.base_model_path, args.vae_path, args.diffueraser_path, ckpt=ckpt)
    if args.attention_backend and args.patch_attn_processors_to_dispatch:
        dispatch_stats = apply_dispatch_attention_processors(video_inpainting_sd.pipeline)
        print(f"DiffuEraser attention dispatch processors: {dispatch_stats}", flush=True)
    if args.torch_compile:
        compile_stats = apply_torch_compile(
            video_inpainting_sd.pipeline,
            modules=args.torch_compile,
            kwargs_json=args.torch_compile_kwargs,
        )
        print(f"DiffuEraser torch.compile: {compile_stats}", flush=True)
    propainter = Propainter(args.propainter_model_dir, device=device)
    
    start_time = time.time()

    ## priori
    priori_frames = None
    if args.in_memory_priori:
        import propainter.inference as propainter_inference

        priori_frames = []
        real_video_writer = propainter_inference.cv2.VideoWriter

        def video_writer_factory(*_args, **_kwargs):
            return MemoryVideoWriter(propainter_inference.cv2, priori_frames)

        propainter_inference.cv2.VideoWriter = video_writer_factory
        try:
            propainter.forward(args.input_video, args.input_mask, priori_path, video_length=args.video_length,
                                ref_stride=args.ref_stride, neighbor_length=args.neighbor_length, subvideo_length = args.subvideo_length,
                                mask_dilation = args.mask_dilation_iter)
        finally:
            propainter_inference.cv2.VideoWriter = real_video_writer
    else:
        propainter.forward(args.input_video, args.input_mask, priori_path, video_length=args.video_length, 
                            ref_stride=args.ref_stride, neighbor_length=args.neighbor_length, subvideo_length = args.subvideo_length,
                            mask_dilation = args.mask_dilation_iter) 

    ## diffueraser
    guidance_scale = None    # The default value is 0.  
    video_inpainting_sd.forward(args.input_video, args.input_mask, priori_path, output_path,
                                max_img_size = args.max_img_size, video_length=args.video_length, mask_dilation_iter=args.mask_dilation_iter,
                                guidance_scale=guidance_scale, priori_frames=priori_frames,
                                tensorized_inputs=args.tensorized_inputs)
    
    end_time = time.time()  
    inference_time = end_time - start_time  
    print(f"DiffuEraser inference time: {inference_time:.4f} s")

    torch.cuda.empty_cache()

if __name__ == '__main__':
    main()


   
