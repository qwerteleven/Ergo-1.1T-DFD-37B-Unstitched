
import os
import glob
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from modeling_ergo_dense import ErgoDenseForCausalLM

MODEL_DIR = "./ergo_dense_47B_assembled"
OUTPUT_DIR = "./ergo_dense_47B_stitched_5090"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True,
)

device_map = {
    "model.embed_tokens": "cpu",
    "model.layers": 0,
    "model.norm": "cpu",
    "lm_head": "cpu",
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = ErgoDenseForCausalLM.from_pretrained(
    MODEL_DIR,
    quantization_config=bnb_config,
    device_map=device_map,
    dtype=torch.bfloat16,
)

ckpts = sorted(glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-50")), key=os.path.getmtime)
if ckpts:
    latest = ckpts[-1]
    print(f"Loading from {latest}...")
    lora_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["down_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    weights = load_file(os.path.join(latest, "adapter_model.safetensors"), device="cuda:0")
    set_peft_model_state_dict(model, weights)

model.eval()

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt")

with model.disable_adapter():
    for scale in [0.0, 0.25, 0.5, 1.0]:
        for layer in model.base_model.model.model.layers[1:]:
            layer.mlp.routed_scaling_factor = scale

        with torch.no_grad():
            out = model.generate(
                input_ids=inputs["input_ids"],
                max_new_tokens=15,
                do_sample=False,
                use_cache=False,
                pad_token_id=0,
                eos_token_id=1,
            )
        print(f"[OUT LORA] Scale {scale:<5} -> {tokenizer.decode(out[0])}")
