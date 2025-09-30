# Modified from:
#   gpt-fast: https://github.com/pytorch-labs/gpt-fast/blob/main/generate.py
#   DiT:      https://github.com/facebookresearch/DiT/blob/main/models.py
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch._dynamo.config
import torch._inductor.config
import copy
# torch._inductor.config.coordinate_descent_tuning = True
# torch._inductor.config.triton.unique_kernel_names = True
# torch._inductor.config.fx_graph_cache = True # Experimental feature to reduce compilation times, will be on by default in future
import math
import numpy as np
from llamagen.utils import (
    entropy_from_logits, top2_margin, kl_between_logits, 
    compute_block_stability, TrajectoryState, compute_dynamic_cfg
)

### from https://huggingface.co/transformers/v3.2.0/_modules/transformers/generation_utils.html
def top_k_top_p_filtering(
    logits,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("Inf"),
    min_tokens_to_keep: int = 1,
):
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    Args:
        logits: logits distribution shape (batch size, vocabulary size)
        if top_k > 0: keep only top k tokens with highest probability (top-k filtering).
        if top_p < 1.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
            Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
        Make sure we keep at least min_tokens_to_keep per batch example in the output
    From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
    """
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))  # Safety check
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            # Keep at least min_tokens_to_keep (set to min_tokens_to_keep-1 because we add the first one below)
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value
    return logits


def sample(logits, temperature: float=1.0, top_k: int=0, top_p: float=1.0, sample_logits=True):        
    logits = logits[:, -1, :] / max(temperature, 1e-5)
    if top_k > 0 or top_p < 1.0:
        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    probs = torch.nn.functional.softmax(logits, dim=-1)
    if sample_logits:
        idx = torch.multinomial(probs, num_samples=1)
    else:
        _, idx = torch.topk(probs, k=1, dim=-1)
    return idx, probs, logits  


def logits_to_probs(logits, temperature: float = 1.0, top_p: float=1.0, top_k: int = None, **kwargs):
    logits = logits / max(temperature, 1e-5)
    if top_k > 0 or top_p < 1.0:
        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    probs = torch.nn.functional.softmax(logits, dim=-1)
    return probs


def prefill(model, cond_idx: torch.Tensor, input_pos: torch.Tensor, cfg_scale: float,** sampling_kwargs):
    if cfg_scale > 1.0:
        logits, _ = model(None, cond_idx, input_pos)
        cond_logits, uncond_logits = torch.split(logits, len(logits) // 2, dim=0)
        # logits = uncond + (cond - uncond) * scale
        logits = uncond_logits + (cond_logits - uncond_logits) * cfg_scale
    else:
        logits, _ = model(None, cond_idx, input_pos)
        cond_logits, uncond_logits = None, None

    next_token, next_prob, filtered_logits = sample(logits, **sampling_kwargs)
    return next_token, next_prob, filtered_logits, cond_logits, uncond_logits


def decode_one_token(model, x: torch.Tensor, input_pos: torch.Tensor, cond_idx=None, 
                    cfg_scale=1.0, cfg_flag=True,** sampling_kwargs):
    assert input_pos.shape[-1] == 1, "input_pos must be a single position"
    
    if cfg_scale > 1.0 and cfg_flag:
        x_combined = torch.cat([x, x])
        logits, _ = model(x_combined, cond_idx, input_pos)

        cond_logits, uncond_logits = torch.split(logits, len(logits) // 2, dim=0)
        logits = uncond_logits + (cond_logits - uncond_logits) * cfg_scale
        next_token, next_prob, filtered_logits = sample(logits, **sampling_kwargs)
        return next_token, next_prob, filtered_logits, cond_logits, uncond_logits
    else:
        logits, _ = model(x, cond_idx, input_pos)
        next_token, next_prob, filtered_logits = sample(logits,** sampling_kwargs)
        return next_token, next_prob, filtered_logits, logits, None


def decode_n_tokens(model, cur_token: torch.Tensor, input_pos: torch.Tensor, num_new_tokens: int, 
                        cfg_scale: float, cfg_interval: int, **sampling_kwargs):
    new_tokens, new_probs, all_logits = [], [], []
    cfg_flag = True

    for i in range(num_new_tokens):
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            if cfg_interval > -1 and i > cfg_interval:
                cfg_flag = False
            
            next_token, next_prob, filtered_logits, cond_logits, uncond_logits = decode_one_token(
                model, cur_token, input_pos, cfg_scale=cfg_scale, cfg_flag=cfg_flag,** sampling_kwargs
            )
            
            new_tokens.append(next_token.clone())
            new_probs.append(next_prob.clone())
            all_logits.append({
                'filtered_logits': filtered_logits.clone(),
                'cond_logits': cond_logits.clone() if cond_logits is not None else None,
                'uncond_logits': uncond_logits.clone() if uncond_logits is not None else None
            })

            input_pos += 1
            cur_token = next_token.view(-1, 1)

    return new_tokens, new_probs, all_logits


@torch.no_grad()
def generate_for_single_prompt(gpt_models, cond, seq_len, emb_mask=None, 
                              # basic sampling args
                              temperature=1.0, top_k=1000, top_p=1.0, sample_logits=True, 
                              device='cuda', precision=torch.float32, n_init=6,
                              # confidence 
                              w_s=0.4, w_b=0.35, w_d=0.25, alpha_H=0.5, alpha_M=0.5, 
                              H_max=None, lambda_s=0.2, lambda_d=0.2, gamma_sigmoid=1.0,
                              # spatial block
                              block_size=4, q_pct=0.1, rho_min=0.7, block_every=8,
                              # early stop
                              W0=128, p_percentile=20, lambda_theta=0.2, 
                              Delta_rec=32, delta_rec=0.05, L_min_ratio=0.05, enable_aet=True,
                              # dynamic CFG
                              s_base=1.8, s_min=1.2, s_max=2.4, alpha_cgcs=0.6, 
                              beta_cgcs=0.4, gamma_cgcs=0.5, lambda_scfg=0.3, W_v=32):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    trajectories = [TrajectoryState(max_len=seq_len) for _ in range(n_init)]
    for traj in trajectories:
        traj.generated_mask = [0] * seq_len
        traj.s_t = s_base  # init CFG
    
    active_idxs = list(range(n_init))
    completed_idxs = set()
    running_B_min = float('inf')
    running_B_max = float('-inf')
    running_K_min = float('inf')
    running_K_max = float('-inf')

    # init H_max
    if H_max is None:
        try:
            vocab_size = gpt_models[0].config.vocab_size
            H_max = math.log(max(2, vocab_size))
        except Exception:
            H_max = 10.0

    theta_down = None
    L_min = int(max(1, math.ceil(L_min_ratio * seq_len)))
    grid_h = int(math.sqrt(seq_len))
    grid_w = int(math.sqrt(seq_len))

    model_type = gpt_models[0].model_type
    if model_type == 'c2i':
        # cond_null = torch.ones_like(cond) * gpt_models[0].num_classes
        # cond_combined = torch.cat([cond.repeat(n_init, 1), cond_null.repeat(n_init, 1)])
        T = 1
    elif model_type == 't2i':
        # cond_null = torch.zeros_like(cond) + gpt_models[0].cls_embedding.uncond_embedding
        # cond_combined = torch.cat([cond.repeat(n_init, 1, 1), cond_null.repeat(n_init, 1, 1)])
        T = cond.shape[1]
    else:
        raise Exception("pls check model type")

    with torch.device(device):
        max_batch_size_cfg = 2 if s_base > 1.0 else 1  
        for model in gpt_models:
            model.setup_caches(
                max_batch_size=max_batch_size_cfg, 
                max_seq_length=seq_len+T, 
                dtype=precision
            )

    if emb_mask is not None:
        for model in gpt_models:
            emb_mask_rep = emb_mask.repeat(1, 1)
            model_mask = torch.cat([emb_mask_rep, emb_mask_rep]).unsqueeze(1) if s_base > 1.0 else emb_mask_rep.unsqueeze(1)
            model.causal_mask[:, :, :T] = model.causal_mask[:, :, :T] * model_mask
            eye_matrix = torch.eye(model.causal_mask.size(1), model.causal_mask.size(2), device=device)
            model.causal_mask[:] = model.causal_mask * (1 - eye_matrix) + eye_matrix

    # init token
    input_pos_prefill = torch.arange(0, T, device=device)
    current_tokens = [torch.empty((1, 0), dtype=torch.long, device=device) for _ in range(n_init)]

    sampling_kwargs = {
        'temperature': temperature,
        'top_k': top_k,
        'top_p': top_p,
        'sample_logits': sample_logits
    }

    first_tokens = []
    first_logits = []
    cond_logits_prefill = []
    uncond_logits_prefill = []
    
    for traj_idx in range(n_init):
        model = gpt_models[traj_idx]

        cond_null = torch.zeros_like(cond) + model.cls_embedding.uncond_embedding
        cond_combined = torch.cat([cond.repeat(1, 1, 1), cond_null.repeat(1, 1, 1)])
        
        token, _, logits, c_logits, u_logits = prefill(
            model, cond_combined, input_pos_prefill, s_base, **sampling_kwargs
        )
        first_tokens.append(token[0])
        first_logits.append(logits[0:1])
        cond_logits_prefill.append(c_logits[0:1] if c_logits is not None else None)
        uncond_logits_prefill.append(u_logits[0:1] if u_logits is not None else None)

    for traj_idx in range(n_init):
        traj = trajectories[traj_idx]
        token = first_tokens[traj_idx].item()
        traj.tokens.append(token)
        current_tokens[traj_idx] = torch.tensor([[token]], device=device)

        logits = first_logits[traj_idx]
        H_t = float(entropy_from_logits(logits).detach().cpu().item())
        m_t = float(top2_margin(logits).detach().cpu().item())
        S_t_raw = alpha_H * (H_t / (H_max + 1e-12)) + alpha_M * (1.0 - m_t)
        S_t = max(0.0, min(1.0, 1.0 - S_t_raw))
        traj.S_history.append(S_t)
        traj.S_bar = S_t

        traj.B_history.append(1.0)

        D_t = 0.0
        if uncond_logits_prefill[traj_idx] is not None:
            cond_logit = cond_logits_prefill[traj_idx]
            uncond_logit = uncond_logits_prefill[traj_idx]
            K_t = float(kl_between_logits(cond_logit, uncond_logit).detach().cpu().item())
            running_K_min = min(running_K_min, K_t)
            running_K_max = max(running_K_max, K_t)
            D_t = (K_t - running_K_min) / (running_K_max - running_K_min + 1e-12) if running_K_max > running_K_min else 0.0
            traj.D_bar = D_t
            traj.D_history.append(D_t)
        else:
            traj.D_history.append(0.0)
            traj.D_bar = 0.0

        C_t_raw = w_s * traj.S_bar + w_b * 1.0 + w_d * traj.D_bar
        C_t = torch.sigmoid(torch.tensor(gamma_sigmoid * (C_t_raw - traj.mu_c))).item()
        traj.C_history.append(C_t)
        traj.C_min = C_t
        traj.low_point_t = 0
        traj.last_low_point_C = C_t
        traj.mu_c = 0.9 * traj.mu_c + 0.1 * C_t  

        traj.token_entropies.append(H_t)
        traj.generated_mask[0] = 1

    input_pos = torch.tensor([T], device=device, dtype=torch.int)
    for t in range(1, seq_len):
        if len(active_idxs) == 0:
            break

        if len(active_idxs) == 1:
            traj_idx = active_idxs[0]
            traj = trajectories[traj_idx]
            model = gpt_models[traj_idx]  
            window = min(10, len(traj.C_history))
            final_conf = np.mean(traj.C_history[-window:]) if window > 0 else 0.0

            remaining_tokens = seq_len - len(traj.tokens)
            if remaining_tokens <= 0:
                break
                
            print(f"single trajectory need inference, remain {remaining_tokens} tokens need sample")
            
            current_cfg_scale = traj.s_t
            # cur_token = current_tokens[traj_idx]
            cur_token = torch.tensor([[traj.tokens[-1]]], device=device, dtype=torch.int)

            new_tokens, new_probs, _ = decode_n_tokens(
                model,  
                cur_token=cur_token,
                input_pos=input_pos,
                num_new_tokens=remaining_tokens,
                cfg_scale=current_cfg_scale,
                cfg_interval=-1,** sampling_kwargs
            )

            for i, token in enumerate(new_tokens):
                traj.tokens.append(token[0].item())  
                traj.completion_ratio = len(traj.tokens) / seq_len

                if len(traj.tokens) >= seq_len:
                    traj.active = False
                    completed_idxs.add(traj_idx)
                    return traj.tokens, final_conf


        # import pdb
        # pdb.set_trace()
        # batch_tokens = [current_tokens[i] for i in active_idxs]
        
        next_tokens = []
        filtered_logits_list = []
        cond_logits_list = []
        uncond_logits_list = []
        
        for bi, traj_idx in enumerate(active_idxs):
            model = gpt_models[traj_idx]  
            # x = batch_tokens[bi]
            x = torch.tensor([[trajectories[traj_idx].tokens[-1]]], device=device, dtype=torch.int)
            current_cfg_scale = trajectories[traj_idx].s_t
            
            try:
                next_token, _, filtered_logits, cond_logits, uncond_logits = decode_one_token(
                    model, x, input_pos,
                    cfg_scale=current_cfg_scale,
                    cfg_flag=True,
                    **sampling_kwargs
                )
                next_tokens.append(next_token)
                filtered_logits_list.append(filtered_logits)
                cond_logits_list.append(cond_logits)
                uncond_logits_list.append(uncond_logits)
            except Exception as e:
                print(f"generate loop failure for trajectory {traj_idx}: {e}")
                return None, 0.0

        for bi, traj_idx in enumerate(active_idxs):
            traj = trajectories[traj_idx]
            next_token = next_tokens[bi]
            logits = filtered_logits_list[bi]
            cond_logit = cond_logits_list[bi] if cond_logits_list[bi] is not None else logits
            uncond_logit = uncond_logits_list[bi]

            # 1. cal S_t
            H_t = float(entropy_from_logits(logits).detach().cpu().item())
            m_t = float(top2_margin(logits).detach().cpu().item())
            S_t_raw = alpha_H * (H_t / (H_max + 1e-12)) + alpha_M * (1.0 - m_t)
            S_t = max(0.0, min(1.0, 1.0 - S_t_raw))
            traj.S_history.append(S_t)
            traj.S_bar = (1 - lambda_s) * traj.S_bar + lambda_s * S_t

            # 2. cal B_t
            B_t = traj.B_history[-1] if traj.B_history else 1.0
            if (t % block_every == 0) or (t == seq_len - 1):
                pos = len(traj.tokens)
                if pos < seq_len:
                    if len(traj.token_entropies) <= pos:
                        traj.token_entropies.extend([np.nan] * (pos + 1 - len(traj.token_entropies)))
                    traj.token_entropies[pos] = H_t
                    traj.generated_mask[pos] = 1

                _, raw_worst_mean = compute_block_stability(
                    traj.token_entropies, traj.generated_mask,
                    grid_h=grid_h, grid_w=grid_w,
                    block_size=block_size, q_pct=q_pct, rho_min=rho_min
                )
                
                if raw_worst_mean is not None:
                    running_B_min = min(running_B_min, raw_worst_mean)
                    running_B_max = max(running_B_max, raw_worst_mean)
                    if running_B_max > running_B_min:
                        norm = (raw_worst_mean - running_B_min) / (running_B_max - running_B_min + 1e-12)
                    else:
                        norm = 0.0
                    B_t = max(0.0, min(1.0, 1.0 - norm))
                    traj.B_history.append(B_t)
            else:
                if traj.B_history:
                    traj.B_history.append(B_t)
                else:
                    traj.B_history.append(1.0)

            # 3. cal D_t
            D_t = 0.0
            if uncond_logit is not None:
                K_t = float(kl_between_logits(cond_logit, uncond_logit).detach().cpu().item())
                running_K_min = min(running_K_min, K_t)
                running_K_max = max(running_K_max, K_t)

                if running_K_max > running_K_min:
                    D_t = max(0.0, min(1.0, (K_t - running_K_min) / (running_K_max - running_K_min + 1e-12)))
                else:
                    D_t = 0.0

                traj.D_bar = (1 - lambda_d) * traj.D_bar + lambda_d * D_t
                traj.D_history.append(D_t)
            else:
                traj.D_history.append(0.0)

            # 4. cal C_t
            D_bar_val = traj.D_bar if traj.D_bar is not None else 0.0
            C_t_raw = w_s * traj.S_bar + w_b * B_t + w_d * D_bar_val
            C_t = torch.sigmoid(torch.tensor(gamma_sigmoid * (C_t_raw - traj.mu_c))).item()
            traj.C_history.append(C_t)
            traj.mu_c = 0.9 * traj.mu_c + 0.1 * C_t  

            # update low confidence score
            if C_t < traj.C_min:
                traj.C_min = C_t
                traj.last_low_point_C = C_t
                traj.low_point_t = t

            # 5. check recovery state
            recovered = False
            if len(traj.C_history) >= Delta_rec:
                C_min_t = traj.C_min
                C_current = traj.C_history[-1]
                slope = (C_current - traj.C_history[-Delta_rec]) / Delta_rec
                if (C_current - C_min_t) >= delta_rec and slope > 0:
                    recovered = True
            traj.recovered = recovered

            # 6. dynamic CFG
            traj.s_t = compute_dynamic_cfg(
                traj, s_base, s_min, s_max,
                alpha_cgcs, beta_cgcs, gamma_cgcs,
                lambda_scfg, W_v
            )

            token = next_token[0].item()
            if len(traj.tokens) < seq_len:
                traj.tokens.append(token)
                current_tokens[traj_idx] = torch.cat([current_tokens[traj_idx], 
                                                     torch.tensor([[token]], device=device)], dim=1)
                traj.completion_ratio = len(traj.tokens) / seq_len
            else:
                traj.active = False

            if len(traj.tokens) >= seq_len:
                traj.active = False
                completed_idxs.add(traj_idx)

        input_pos += 1

        # 7. ealy stop
        if enable_aet:
            all_active_C = [trajectories[i].C_history[-1] for i in active_idxs if len(trajectories[i].C_history) > 0]

            if t == W0 and len(all_active_C) > 0:
                theta_down = float(np.percentile(all_active_C, p_percentile))
                print(f"[AET] init theta_down = {theta_down:.4f}")
            elif t > W0 and theta_down is not None and (t % W0 == 0) and len(all_active_C) > 0:
                current_perc = float(np.percentile(all_active_C, p_percentile))
                theta_down = (1 - lambda_theta) * theta_down + lambda_theta * current_perc
                print(f"[AET] update theta_down = {theta_down:.4f}")

        if enable_aet and theta_down is not None and t >= W0:
            to_stop = []
            for idx in active_idxs:
                traj = trajectories[idx]
                if not traj.active:
                    continue
                
                if (len(traj.tokens) >= L_min and 
                    traj.C_min < theta_down and 
                    not traj.recovered):
                    to_stop.append(idx)

            if len(to_stop) == len(active_idxs) and len(active_idxs) > 0:
                confidences = []
                for idx in to_stop:
                    traj = trajectories[idx]
                    conf = traj.C_history[-1] if traj.C_history else 0.0
                    confidences.append((idx, conf))

                confidences.sort(key=lambda x: x[1], reverse=True)
                to_stop = [idx for idx, _ in confidences[1:]]  
                print(f"[AET] avoid stop all trajectory, save the best trajectory {confidences[0][0]} (confidence score: {confidences[0][1]:.4f})")
            
            if to_stop:
                for idx in to_stop:
                    trajectories[idx].active = False
                    completed_idxs.add(idx)
                print(f"[AET] early stop trajectory: {to_stop}")

        active_idxs = [i for i in active_idxs if trajectories[i].active]

    valid_trajectories = []
    for i, traj in enumerate(trajectories):
        if (len(traj.tokens) >= seq_len * 0.9 or 
            (traj.C_history and traj.C_history[-1] > (theta_down * 0.8 if theta_down else 0.3))):
            window = min(10, len(traj.C_history))
            final_conf = np.mean(traj.C_history[-window:]) if window > 0 else 0.0
            valid_trajectories.append((i, final_conf, traj))

    if len(valid_trajectories) == 0:
        for i, traj in enumerate(trajectories):
            window = min(10, len(traj.C_history))
            final_conf = np.mean(traj.C_history[-window:]) if window > 0 else 0.0
            valid_trajectories.append((i, final_conf, traj))

    valid_trajectories.sort(key=lambda x: x[1], reverse=True)
    best_traj = valid_trajectories[0][2]
    best_conf = valid_trajectories[0][1]

    out = torch.full((seq_len,), fill_value=-1, dtype=torch.long)
    ln = len(best_traj.tokens)
    if ln > 0:
        out[:ln] = torch.tensor(best_traj.tokens[:seq_len], dtype=torch.long)
    
    return out, best_conf