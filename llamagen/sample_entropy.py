import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)
from torchvision.utils import save_image

import os
import time
import argparse
import math
import random
import numpy as np

from llamagen.tokenizer.vq_model import VQ_models
from llamagen.tokenizer.t5 import T5Embedder
from llamagen.models.gpt import GPT_models

from llamagen.models.generate import generate_for_single_prompt

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main(args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    vq_model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim)
    vq_model.to(device)
    vq_model.eval()
    checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
    vq_model.load_state_dict(checkpoint["model"])
    del checkpoint
    print(f"image tokenizer load complete")

    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    latent_size = args.image_size // args.downsample_size
    
    # multi model
    gpt_models = []
    for i in range(args.num_samples):
        # TODO: set random seed
        torch.manual_seed(args.seed + i)

        model = GPT_models[args.gpt_model](
            block_size=latent_size **2,
            cls_token_num=args.cls_token_num,
            model_type=args.gpt_type,
        ).to(device=device, dtype=precision)

        checkpoint = torch.load(args.gpt_ckpt, map_location="cpu")
        if "model" in checkpoint:
            model_weight = checkpoint["model"]
        elif "module" in checkpoint:
            model_weight = checkpoint["module"]
        elif "state_dict" in checkpoint:
            model_weight = checkpoint["state_dict"]
        else:
            raise Exception("pls check ckpts type")
        model.load_state_dict(model_weight, strict=False)
        model.eval()
        
        if args.compile:
            if i == 0:
                print(f"compile models...")
            model = torch.compile(
                model,
                mode="reduce-overhead",
                fullgraph=True
            )
            
        gpt_models.append(model)
    
    print(f"Loaded {len(gpt_models)} GPT model instances for parallel generation")

    assert os.path.exists(args.t5_path)
    t5_model = T5Embedder(
        device=device, 
        local_cache=True, 
        cache_dir=args.t5_path, 
        dir_or_name=args.t5_model_type,
        torch_dtype=precision,
        model_max_length=args.t5_feature_max_len,
    )
    
    prompts = [
        "A portrait photo of a kangaroo wearing an orange hoodie and blue sunglasses standing on the grassin front of the Sydney Opera House holding a sign on the chest that says Welcome Friends!",
        "A blue Porsche 356 parked in front of a yellow brick wall.",
        "A photo of an astronaut riding a horse in the forest. There is a river in front of them with water lilies.",
        "A map of the United States made out of sushi. It is on a table next to a glass of red wine."
    ]
    num_prompts = len(prompts)
    print(f"process {num_prompts} prompts, each prompt generate {args.num_samples} trajectories, return best trajectory")

    caption_embs, emb_masks = t5_model.get_text_embeddings(prompts)

    if not args.no_left_padding:
        print(f"process left padding...")    
        new_emb_masks = torch.flip(emb_masks, dims=[-1])
        new_caption_embs = []
        for idx, (caption_emb, emb_mask) in enumerate(zip(caption_embs, emb_masks)):
            valid_num = int(emb_mask.sum().item())
            print(f'prompt {idx} length: {valid_num}')
            new_caption_emb = torch.cat([caption_emb[valid_num:], caption_emb[:valid_num]])
            new_caption_embs.append(new_caption_emb)
        new_caption_embs = torch.stack(new_caption_embs)
    else:
        new_caption_embs, new_emb_masks = caption_embs, emb_masks
    c_indices = new_caption_embs * new_emb_masks[:,:, None]
    c_emb_masks = new_emb_masks

    qzshape = [num_prompts, args.codebook_embed_dim, latent_size, latent_size]
    all_samples = []
    all_confidences = []

    for prompt_idx in range(num_prompts):
        print(f"\nprocess prompt {prompt_idx + 1}/{num_prompts}")
        t1 = time.time()

        best_sample, best_conf = generate_for_single_prompt(
            gpt_models, c_indices[prompt_idx:prompt_idx+1], latent_size** 2, 
            emb_mask=c_emb_masks[prompt_idx:prompt_idx+1],
            temperature=args.temperature, top_k=args.top_k,
            top_p=args.top_p, sample_logits=True,
            device=device, precision=precision,
            n_init=args.num_samples,  
            # confidence score
            w_s=args.w_s, w_b=args.w_b, w_d=args.w_d,
            alpha_H=args.alpha_H, alpha_M=args.alpha_M, 
            lambda_s=args.lambda_s, lambda_d=args.lambda_d,
            gamma_sigmoid=args.gamma_sigmoid,
            # spatial block
            block_size=args.block_size, q_pct=args.q_pct, 
            rho_min=args.rho_min, block_every=args.block_every,
            # early stop
            W0=args.W0, p_percentile=args.p_percentile, 
            lambda_theta=args.lambda_theta,
            Delta_rec=args.Delta_rec, delta_rec=args.delta_rec,
            L_min_ratio=args.L_min_ratio,
            enable_aet=not args.disable_aet,
            # dynamic CFG
            s_base=args.s_base, s_min=args.s_min, s_max=args.s_max,
            alpha_cgcs=args.alpha_cgcs, beta_cgcs=args.beta_cgcs,
            gamma_cgcs=args.gamma_cgcs, lambda_scfg=args.lambda_scfg,
            W_v=args.W_v
        )
        
        sampling_time = time.time() - t1
        print(f"prompt {prompt_idx + 1} generate complete, cost {sampling_time:.2f} s, best confidence: {best_conf:.3f}")
        
        all_samples.append(best_sample)
        all_confidences.append(best_conf)

    index_sample = torch.from_numpy(np.stack(all_samples))

    t2 = time.time()
    samples = vq_model.decode_code(index_sample, qzshape)
    decoder_time = time.time() - t2
    print(f"\n all images decode complete, cost {decoder_time:.2f} s.")

    save_path = f"sample_{args.gpt_type}_per_prompt_top1.png"
    save_image(samples, save_path, nrow=min(num_prompts,4), normalize=True, value_range=(-1, 1))
    print(f"image save to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # T5
    parser.add_argument("--t5-path", type=str, default='pretrained_models/t5-ckpt', 
                        help="Path to the T5 model checkpoint directory")
    parser.add_argument("--t5-model-type", type=str, default='flan-t5-xl',
                        help="Specific T5 model variant to use")
    parser.add_argument("--t5-feature-max-len", type=int, default=120,
                        help="Maximum length for T5 model features")
    parser.add_argument("--t5-feature-dim", type=int, default=2048,
                        help="Dimension size of T5 model features")
    parser.add_argument("--no-left-padding", action='store_true', default=False,
                        help="Disable left padding for T5 model inputs")

    # GPT
    parser.add_argument("--gpt-model", type=str, choices=list(GPT_models.keys()), default="GPT-XL",
                        help="Specific GPT model variant to use")
    parser.add_argument("--gpt-ckpt", type=str, default=None,
                        help="Path to the GPT model checkpoint (optional)")
    parser.add_argument("--gpt-type", type=str, choices=['c2i', 't2i'], default="t2i",
                        help="Type of GPT model (c2i: code-to-image, t2i: text-to-image)")
    parser.add_argument("--cls-token-num", type=int, default=120,
                        help="Number of classification tokens for GPT")
    parser.add_argument("--precision", type=str, default='bf16', choices=["none", "fp16", "bf16"],
                        help="Floating point precision for GPT computations")
    parser.add_argument("--compile", action='store_true', default=False,
                        help="Enable model compilation for potentially faster execution")

    # VQ
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="VQ-16",
                        help="Specific VQ model variant to use")
    parser.add_argument("--vq-ckpt", type=str, default=None,
                        help="Path to the VQ model checkpoint (optional)")
    parser.add_argument("--codebook-size", type=int, default=16384,
                        help="Number of entries in the VQ codebook")
    parser.add_argument("--codebook-embed-dim", type=int, default=8,
                        help="Dimension size of codebook embeddings")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256,
                        help="Output image resolution in pixels")
    parser.add_argument("--downsample-size", type=int, choices=[8, 16], default=16,
                        help="Downsampling factor for the image")
    parser.add_argument("--num-classes", type=int, default=1000,
                        help="Number of classes for classification tasks")

    # basic sampling args
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for reproducibility")
    parser.add_argument("--top-k", type=int, default=1000,
                        help="Top-k value for sampling")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Temperature parameter for sampling (higher = more random)")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="Top-p (nucleus) sampling parameter")

    # trajectory args
    parser.add_argument("--num-samples", type=int, default=6, 
                        help="Number of trajectories per prompt (N_init)")
    parser.add_argument("--w_s", type=float, default=0.4, 
                        help="Weight for S_t (stability) metric")
    parser.add_argument("--w_b", type=float, default=0.35, 
                        help="Weight for B_t (balance) metric")
    parser.add_argument("--w_d", type=float, default=0.25, 
                        help="Weight for D_t (diversity) metric")
    parser.add_argument("--alpha_H", type=float, default=0.5, 
                        help="Weight for entropy component")
    parser.add_argument("--alpha_M", type=float, default=0.5, 
                        help="Weight for top-2 difference component")
    parser.add_argument("--lambda_s", type=float, default=0.2, 
                        help="Exponential moving average coefficient for S_t")
    parser.add_argument("--lambda_d", type=float, default=0.2, 
                        help="Exponential moving average coefficient for D_t")
    parser.add_argument("--gamma_sigmoid", type=float, default=1.0, 
                        help="Sigmoid scaling factor for C_t")

    # spatial block args
    parser.add_argument("--block-size", type=int, default=4, 
                        help="Size of spatial blocks")
    parser.add_argument("--q-pct", type=float, default=0.10, 
                        help="Percentage of bottom blocks to consider")
    parser.add_argument("--rho-min", type=float, default=0.7, 
                        help="Minimum fill rate threshold")
    parser.add_argument("--block-every", type=int, default=8, 
                        help="Interval for calculating block stability")

    # early stop args
    parser.add_argument("--W0", type=int, default=128, 
                        help="Initial window size for early stopping")
    parser.add_argument("--p-percentile", type=float, default=20.0, 
                        help="Percentile for theta_down calculation")
    parser.add_argument("--lambda_theta", type=float, default=0.2, 
                        help="Update coefficient for theta_down")
    parser.add_argument("--Delta-rec", type=int, default=32, 
                        help="Recovery window size")
    parser.add_argument("--delta-rec", type=float, default=0.05, 
                        help="Recovery threshold")
    parser.add_argument("--L-min-ratio", type=float, default=0.05, 
                        help="Minimum generation ratio threshold")
    parser.add_argument("--disable-aet", action='store_true', default=False, 
                        help="Disable adaptive early termination")

    # dynamic CFG
    parser.add_argument("--s-base", type=float, default=1.8, 
                        help="Base CFG (Classifier-Free Guidance) strength")
    parser.add_argument("--s-min", type=float, default=1.2, 
                        help="Minimum CFG strength")
    parser.add_argument("--s-max", type=float, default=2.4, 
                        help="Maximum CFG strength")
    parser.add_argument("--alpha-cgcs", type=float, default=0.6, 
                        help="Condition utilization coefficient")
    parser.add_argument("--beta-cgcs", type=float, default=0.4, 
                        help="Uncertainty variance coefficient")
    parser.add_argument("--gamma-cgcs", type=float, default=0.5, 
                        help="Recovery degree coefficient")
    parser.add_argument("--lambda-scfg", type=float, default=0.3, 
                        help="CFG smoothing coefficient")
    parser.add_argument("--W-v", type=int, default=32, 
                        help="Window size for variance calculation")
    
    args = parser.parse_args()
    main(args)
