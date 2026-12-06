import os
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO_ID = "Amazon-FMR/Ergo"
CACHE_DIR = "./shards_cache"
OUT_DIR = "./ergo_distilled_layers"
DEVICE = "cuda:0"
DTYPE = torch.bfloat16

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

FP4_E2M1_LUT = torch.tensor([
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=DTYPE, device=DEVICE)

@torch.no_grad()
def dequantize_mxfp4_to_fp8(packed_u8: torch.Tensor, scale_u8: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
    E, Out, HalfIn = packed_u8.shape
    In = HalfIn * 2
    out_tensor = torch.empty((E, Out, In), dtype=torch.float8_e4m3fn, device=DEVICE)

    for start in range(0, E, chunk_size):
        end = min(start + chunk_size, E)
        p_chunk = packed_u8[start:end].to(DEVICE)
        s_chunk = scale_u8[start:end].to(DEVICE)

        low = (p_chunk & 0x0F).to(torch.int32)
        high = ((p_chunk >> 4) & 0x0F).to(torch.int32)

        exp_scales = torch.ldexp(
            torch.ones_like(s_chunk, dtype=DTYPE),
            s_chunk.to(torch.int32) - 127
        ).repeat_interleave(32, dim=-1)

        out_tensor[start:end, :, 0::2] = (FP4_E2M1_LUT[low] * exp_scales[:, :, 0::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_tensor[start:end, :, 1::2] = (FP4_E2M1_LUT[high] * exp_scales[:, :, 1::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        del p_chunk, s_chunk, low, high, exp_scales

    torch.cuda.empty_cache()
    return out_tensor

class DenseExpertConsensusStudent(nn.Module):
    def __init__(self, hidden_dim: int = 8192, inter_dim: int = 24576):
        super().__init__()
        self.up_proj = nn.Linear(hidden_dim, inter_dim, bias=False, dtype=DTYPE)
        self.down_proj = nn.Linear(inter_dim, hidden_dim, bias=False, dtype=DTYPE)
        self.out_norm = nn.Parameter(torch.ones(hidden_dim, dtype=DTYPE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x))) * self.out_norm

@torch.no_grad()
def generate_teacher_pool(W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias, pool_size=8192, tau=0.5):
    x_pool = torch.randn(pool_size, 8192, device=DEVICE, dtype=DTYPE)
    y_pool = torch.zeros((pool_size, 8192), device=DEVICE, dtype=DTYPE)

    for b_start in range(0, pool_size, 1024):
        b_end = min(b_start + 1024, pool_size)
        x_chunk = x_pool[b_start:b_end]
        B = x_chunk.shape[0]

        router_logits = (x_chunk @ gate_kernel + router_bias).T.unsqueeze(-1).float()  # [256, B, 1]
        router_z = (router_logits - router_logits.mean(dim=0, keepdim=True)) / (router_logits.std(dim=0, keepdim=True) + 1e-6)

        all_norms = torch.empty((256, B, 1), device=DEVICE, dtype=torch.float32)
        for e_start in range(0, 256, 32):
            e_end = e_start + 32
            w_u = W_up_fp8[e_start:e_end].to(DTYPE)
            w_d = W_down_fp8[e_start:e_end].to(DTYPE)

            x_exp = x_chunk.unsqueeze(0).expand(32, B, 8192)
            hidden = F.silu(torch.bmm(x_exp, w_u.transpose(1, 2)))
            outs = torch.bmm(hidden, w_d.transpose(1, 2)) * exp_norm[e_start:e_end].unsqueeze(1)

            all_norms[e_start:e_end] = torch.norm(outs.float(), p=2, dim=-1, keepdim=True)
            del w_u, w_d, x_exp, hidden, outs

        norm_z = (all_norms - all_norms.mean(dim=0, keepdim=True)) / (all_norms.std(dim=0, keepdim=True) + 1e-6)
        
        combined_score = (0.5 * norm_z + 0.5 * router_z) / tau
        weights = torch.softmax(combined_score, dim=0).to(DTYPE)
        del all_norms, router_logits, router_z, norm_z, combined_score

        acc = torch.zeros((B, 8192), device=DEVICE, dtype=torch.float32)
        for e_start in range(0, 256, 32):
            e_end = e_start + 32
            w_u = W_up_fp8[e_start:e_end].to(DTYPE)
            w_d = W_down_fp8[e_start:e_end].to(DTYPE)

            x_exp = x_chunk.unsqueeze(0).expand(32, B, 8192)
            hidden = F.silu(torch.bmm(x_exp, w_u.transpose(1, 2)))
            outs = torch.bmm(hidden, w_d.transpose(1, 2)) * exp_norm[e_start:e_end].unsqueeze(1)

            acc += (outs * weights[e_start:e_end]).sum(dim=0).float()
            del w_u, w_d, x_exp, hidden, outs

        y_pool[b_start:b_end] = acc.to(DTYPE)
        del acc, weights

    torch.cuda.empty_cache()
    return x_pool, y_pool

def distill_single_layer(shard_path: str, layer_idx: int, steps: int = 1100, student_inter_dim: int = 24576):
    out_file = os.path.join(OUT_DIR, f"ergo_layer_{layer_idx:02d}_dense.pt")
    if os.path.exists(out_file):
        print(f"Layer {layer_idx} exists {out_file}.")
        return

    t0 = time.time()
    prefix = f"layers.{layer_idx}.feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(prefix + "up_proj")
        up_s = f.get_tensor(prefix + "up_proj_scale")
        down_p = f.get_tensor(prefix + "down_proj")
        down_s = f.get_tensor(prefix + "down_proj_scale")
        exp_norm = f.get_tensor(prefix + "expert_output_norm.scale").to(DEVICE, dtype=DTYPE)
        gate_kernel = f.get_tensor(prefix + "gate_kernel").to(DEVICE, dtype=DTYPE)
        router_bias = f.get_tensor(prefix + "router_bias").to(DEVICE, dtype=DTYPE)

    W_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s)
    W_down_fp8 = dequantize_mxfp4_to_fp8(down_p, down_s)
    del up_p, up_s, down_p, down_s

    student = DenseExpertConsensusStudent(8192, student_inter_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(student.parameters(), lr=4e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    best_cos = 0
    best_step = 0 
    pool_size, batch_size, refresh_every = 8192, 256, 64
    for step in range(1, steps + 1):
        if (step - 1) % refresh_every == 0:
            x_pool, y_pool = generate_teacher_pool(W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias, pool_size)
            perm = torch.randperm(pool_size, device=DEVICE)

        idx = ((step - 1) % (pool_size // batch_size)) * batch_size
        b_idx = perm[idx : idx + batch_size]
        x, target = x_pool[b_idx], y_pool[b_idx]

        pred = student(x)
        norm_mse = F.mse_loss(pred, target) / (target.float().pow(2).mean().to(DTYPE) + 1e-6)
        cos_sim = F.cosine_similarity(pred.float(), target.float(), dim=-1).mean()
        loss = norm_mse + (1.0 - cos_sim)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        print(f"[Layer {layer_idx:02d} | {time.time()-t0:5.1f}s] Step {step}/{steps} | Loss: {loss.item():.4f} | CosSim: {cos_sim.item():.4f}")

        if cos_sim.item() > best_cos:
            best_cos = cos_sim.item()
            best_step = step
            best_state_dict = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    
    torch.save(best_state_dict, out_file)

    print(f"Best cos: {best_cos} step: {best_step}")

    del W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias, student, optimizer, x_pool, y_pool
    torch.cuda.empty_cache()

def run_full_pipeline(start_layer: int = 1, end_layer: int = 63):
    index_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json", local_dir=CACHE_DIR)
    with open(index_path, "r") as f:
        weight_map = json.load(f)["weight_map"]

    layer_to_shard = {l: weight_map[f"layers.{l}.feed_forward.up_proj"] for l in range(start_layer, end_layer + 1)}

    for layer_idx in range(start_layer, end_layer + 1):
        shard_name = layer_to_shard[layer_idx]
        print(f"\n=== Processing layer {layer_idx}/{end_layer} ({shard_name}) ===")
        shard_path = hf_hub_download(repo_id=REPO_ID, filename=shard_name, local_dir=CACHE_DIR)
        
        distill_single_layer(shard_path, layer_idx)

        future_shards = {layer_to_shard[l] for l in range(layer_idx + 1, end_layer + 1)}
        if shard_name not in future_shards and os.path.exists(shard_path):
            os.remove(shard_path)
            print(f"Shard {shard_name} erase cache.")

if __name__ == "__main__":
    run_full_pipeline(start_layer=36, end_layer=63)
