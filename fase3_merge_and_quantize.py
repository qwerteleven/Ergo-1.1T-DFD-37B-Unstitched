import os
import json
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from modeling_ergo_dense import ErgoDenseForCausalLM

BASE_MODEL_DIR = "./ergo_dense_47B_assembled"
LORA_ADAPTER_DIR = "./ergo_dense_47B_stitched_5090"
MERGED_BF16_DIR = "./ergo_dense_47B_merged_bf16"
FINAL_4BIT_DIR = "./Ergo-1.1T-DFD-47B-4bit"

def merge_and_quantize():
    print("1. Load (BF16)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
    base_model = ErgoDenseForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    print("2. (merge_and_unload)...")
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR, device_map="cpu")
    model = model.merge_and_unload()

    print(f"3. {MERGED_BF16_DIR}...")
    model.save_pretrained(MERGED_BF16_DIR, max_shard_size="4.8GB", safe_serialization=True)
    tokenizer.save_pretrained(MERGED_BF16_DIR)

    del model, base_model
    torch.cuda.empty_cache()

    print("4. 4-bit (NF4) RTX 5090 (~26.5 GB)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    quant_model = ErgoDenseForCausalLM.from_pretrained(
        MERGED_BF16_DIR,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )

    quant_model.save_pretrained(FINAL_4BIT_DIR, max_shard_size="4.8GB", safe_serialization=True)
    tokenizer.save_pretrained(FINAL_4BIT_DIR)

    vram_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\n  {FINAL_4BIT_DIR}. VRAM: {vram_gb:.2f} GB")

if __name__ == "__main__":
    merge_and_quantize()
