import numpy as np
import torch


def entropy_from_logits(logits):
    p = torch.softmax(logits, dim=-1)
    ent = -(p * (p + 1e-12).log()).sum(dim=-1)
    return ent


def top2_margin(logits):
    p = torch.softmax(logits, dim=-1)
    topk = torch.topk(p, k=2, dim=-1)[0]
    if topk.shape[-1] < 2:
        return torch.tensor(1.0, device=logits.device)
    return (topk[..., 0] - topk[..., 1])


def kl_between_logits(logits_p, logits_q):
    p = torch.softmax(logits_p, dim=-1)
    q = torch.softmax(logits_q, dim=-1)

    kl_per_position = (p * ((p + 1e-12).log() - (q + 1e-12).log())).sum(dim=-1)
    
    if kl_per_position.dim() > 1:
        return kl_per_position[:, -1] 
    return kl_per_position


def compute_block_stability(token_entropies, generated_mask, grid_h, grid_w, block_size=4, q_pct=0.1, rho_min=0.7):
    H2 = np.full((grid_h, grid_w), np.nan, dtype=float)
    total_positions = grid_h * grid_w
    n_vals = len(token_entropies)
    
    for pos in range(min(n_vals, total_positions)):
        if generated_mask[pos] == 1:  
            r = pos // grid_w
            c = pos % grid_w
            H2[r, c] = float(token_entropies[pos])

    block_entropies = []
    for br in range(0, grid_h, block_size):
        for bc in range(0, grid_w, block_size):
            sub = H2[br:br+block_size, bc:bc+block_size]
            valid = ~np.isnan(sub)
            valid_count = valid.sum()
            total_block = sub.size
            fill_rate = valid_count / total_block

            if fill_rate < rho_min:
                continue
            
            if valid_count > 0:
                mean_ent = np.nanmean(sub)
                block_entropies.append(mean_ent)

    if len(block_entropies) == 0:
        return 1.0, None  

    k = max(1, int(len(block_entropies) * q_pct))
    sorted_ent = sorted(block_entropies, reverse=True)
    worst_mean = np.mean(sorted_ent[:k])
    
    return None, worst_mean


def compute_var_recent(values, window_size=32):
    if len(values) < window_size:
        window_size = len(values)
    if window_size < 2:
        return 0.0
    return np.var(values[-window_size:])


def compute_dynamic_cfg(traj, s_base, s_min, s_max, alpha, beta, gamma, lambda_scfg, W_v=32):
    D_bar = traj.D_bar if traj.D_bar is not None else 0.0
    cond_term = alpha * (1 - D_bar)

    var_recent_S = compute_var_recent(traj.S_history, window_size=W_v)
    var_term = beta * var_recent_S

    if traj.C_min == 0:
        recovery_term = 0.0
    else:
        R_t = (traj.C_history[-1] - traj.C_min) / max(1e-8, traj.C_min)
        recovery_term = gamma * R_t

    s_t_raw = s_base + cond_term + var_term - recovery_term

    s_t_clamped = np.clip(s_t_raw, s_min, s_max)

    if hasattr(traj, 's_t') and traj.s_t is not None:
        s_t_smoothed = (1 - lambda_scfg) * traj.s_t + lambda_scfg * s_t_clamped
    else:
        s_t_smoothed = s_t_clamped  # 初始值
    
    return s_t_smoothed


class TrajectoryState:
    def __init__(self, max_len):
        self.tokens = []             
        self.active = True           
        self.C_history = []          
        self.S_history = []          
        self.B_history = []          
        self.D_history = []          
        self.S_bar = None            
        self.D_bar = None            
        self.C_min = float("inf")    
        self.low_point_t = None     
        self.last_low_point_C = None 
        self.generated_mask = []    
        self.token_entropies = []   
        self.max_len = max_len      
        self.completion_ratio = 0.0  
        self.recovered = False      
        self.s_t = None            
        self.mu_c = 0.5            
