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


ckpts = sorted(glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-675")), key=os.path.getmtime)
if ckpts:
    latest = ckpts[-1]
    print(f"Loading {latest}...")
    lora_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["down_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    weights = load_file(os.path.join(latest, "adapter_model.safetensors"), device="cuda:0")
    set_peft_model_state_dict(model, weights)

model.eval()

prompt = "<|User|>\nWhat is the capital of France? Answer in one short sentence.\n<|Assistant|>\n"
inputs = tokenizer(prompt, return_tensors="pt")


with torch.no_grad():
    out = model.generate(
        input_ids=inputs["input_ids"],
        max_new_tokens=40,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )


print(tokenizer.decode(out[0], skip_special_tokens=False))
