import os
import json
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ID = "Amazon-FMR/Ergo"
CACHE_DIR = "./shards_cache"
DISTILLED_DIR = "./ergo_distilled_layers"
ASSEMBLED_DIR = "./ergo_dense_47B_assembled"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(ASSEMBLED_DIR, exist_ok=True)

def assemble_full_dense_model(num_layers: int = 64, student_inter_dim: int = 32768):
    index_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json", local_dir=CACHE_DIR)
    with open(index_path, "r") as f:
        weight_map = json.load(f)["weight_map"]

    layer0_ffn = [k for k in weight_map if k.startswith("layers.0.feed_forward.")]
    print("Key layers.0.feed_forward:", layer0_ffn)

    routed_suffixes = (
        "feed_forward.up_proj", "feed_forward.up_proj_scale",
        "feed_forward.down_proj", "feed_forward.down_proj_scale",
        "feed_forward.expert_output_norm.scale",
        "feed_forward.gate_kernel", "feed_forward.router_bias"
    )

    shared_tensors_by_shard = {}
    for tensor_name, shard_name in weight_map.items():
        is_routed_moe = (not tensor_name.startswith("layers.0.")) and tensor_name.endswith(routed_suffixes)
        if not is_routed_moe:
            shared_tensors_by_shard.setdefault(shard_name, []).append(tensor_name)

    current_shard_dict = {}
    current_bytes = 0
    shard_counter = 1
    new_weight_map = {}
    MAX_SHARD_BYTES = 4_800_000_000

    def flush_shard():
        nonlocal current_shard_dict, current_bytes, shard_counter
        if not current_shard_dict:
            return
        out_name = f"model-{shard_counter:05d}.safetensors"
        out_path = os.path.join(ASSEMBLED_DIR, out_name)
        print(f"Save {out_name} ({current_bytes / 1e9:.2f} GB)...")
        save_file(current_shard_dict, out_path)
        for k in current_shard_dict:
            new_weight_map[k] = out_name
        current_shard_dict = {}
        current_bytes = 0
        shard_counter += 1

    for shard_name, keys in sorted(shared_tensors_by_shard.items()):
        print(f"{len(keys)} tensors {shard_name}...")
        shard_path = hf_hub_download(repo_id=REPO_ID, filename=shard_name, local_dir=CACHE_DIR)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                current_shard_dict[k] = t
                current_bytes += t.numel() * t.element_size()
                if current_bytes >= MAX_SHARD_BYTES:
                    flush_shard()
        if os.path.exists(shard_path):
            os.remove(shard_path)

    for layer_idx in range(1, num_layers):
        distilled_path = os.path.join(DISTILLED_DIR, f"ergo_layer_{layer_idx:02d}_dense.pt")
        state_dict = torch.load(distilled_path, map_location="cpu", weights_only=True)

        prefix = f"layers.{layer_idx}.feed_forward.routed_dense."
        mapping = {
            prefix + "up_proj.weight": state_dict["up_proj.weight"],
            prefix + "down_proj.weight": state_dict["down_proj.weight"],
            prefix + "out_norm.scale": state_dict["out_norm"],
        }
        for k, t in mapping.items():
            current_shard_dict[k] = t
            current_bytes += t.numel() * t.element_size()
            if current_bytes >= MAX_SHARD_BYTES:
                flush_shard()

    flush_shard()

    with open(os.path.join(ASSEMBLED_DIR, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"format": "pt"}, "weight_map": new_weight_map}, f, indent=2)

    for fname in list_repo_files(REPO_ID):
        if fname.endswith((".json", ".model", ".tiktoken")) and "safetensors" not in fname:
            hf_hub_download(repo_id=REPO_ID, filename=fname, local_dir=ASSEMBLED_DIR)

    cfg_path = os.path.join(ASSEMBLED_DIR, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        cfg["model_type"] = "ergo_dense"
        cfg["student_inter_dim"] = student_inter_dim
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

    print(f"\n{ASSEMBLED_DIR} ({shard_counter - 1} shards).")

if __name__ == "__main__":
    assemble_full_dense_model()
