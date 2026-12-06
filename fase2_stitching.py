import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import glob
import json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BitsAndBytesConfig, TrainerCallback
import transformers.modeling_utils as modeling_utils
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from trl import SFTTrainer, SFTConfig
from modeling_ergo_dense import ErgoDenseForCausalLM

modeling_utils.kernelize = lambda *args, **kwargs: None

MODEL_DIR = "./ergo_dense_47B_assembled"
OUTPUT_DIR = "./ergo_dense_47B_stitched_5090_v2"
TOTAL_TARGET_STEPS = 1200 


class ClearCacheCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 5 == 0:
            torch.cuda.empty_cache()

class StandardSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        if num_items_in_batch is not None:
            loss = loss * (inputs["labels"] != -100).sum() / num_items_in_batch
        return (loss, outputs) if return_outputs else loss

def get_latest_valid_checkpoint(output_dir: str):
    """Busca el último checkpoint que tenga adapter_model.safetensors íntegro."""
    ckpts = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")), key=os.path.getmtime, reverse=True)
    for ckpt in ckpts:
        adapter_path = os.path.join(ckpt, "adapter_model.safetensors")
        state_path = os.path.join(ckpt, "trainer_state.json")
        if os.path.exists(adapter_path) and os.path.getsize(adapter_path) > 10_000_000:
            step = 0
            if os.path.exists(state_path):
                with open(state_path, "r") as f:
                    step = json.load(f).get("global_step", 0)
            return ckpt, step
    return None, 0

def run_resilient_stitching():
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
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = ErgoDenseForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map=device_map,
        dtype=torch.bfloat16,
    )
    model.gradient_checkpointing_enable()

    tokenizer.bos_token_id = 2
    tokenizer.eos_token_id = 1
    tokenizer.pad_token_id = 0
    model.config.bos_token_id = 2
    model.config.eos_token_id = 1
    model.config.pad_token_id = 0

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["up_proj", "down_proj", "qkv_proj", "o_proj"],
        modules_to_save=["out_norm"], 
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    latest_ckpt, completed_steps = get_latest_valid_checkpoint(OUTPUT_DIR)
    if latest_ckpt is not None:
        print(f"--> {latest_ckpt} ({completed_steps}/{TOTAL_TARGET_STEPS})")
        weights = load_file(os.path.join(latest_ckpt, "adapter_model.safetensors"), device="cuda:0")
        set_peft_model_state_dict(model, weights)
        del weights
        torch.cuda.empty_cache()

    remaining_steps = TOTAL_TARGET_STEPS - completed_steps
    if remaining_steps <= 0:
        return

    samples_to_skip = completed_steps * 8

    def format_prompt(example):
        text = ""
        for turn in example["conversations"]:
            role = "User" if turn["from"] == "human" else "Assistant"
            text += f"<|{role}|>\n{turn['value']}\n"
        return {"text": text}

    dataset = load_dataset("HuggingFaceTB/cosmopedia-100k", split=f"train[{samples_to_skip}:{samples_to_skip + remaining_steps * 8}]")
    dataset = dataset.map(lambda ex: {"text": ex["text"]}, remove_columns=dataset.column_names)

    progress = completed_steps / TOTAL_TARGET_STEPS
    current_lr = max(1e-5, 5e-5 * (1.0 - 0.8 * progress))

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_steps=remaining_steps,
        learning_rate=current_lr,
        packing=True,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        warmup_steps=30, # if completed_steps == 0 else 5,
        bf16=True,
        logging_steps=10,
        save_steps=25,         
        save_total_limit=3,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataset_text_field="text",
        max_length=256,
        report_to="none",
    )

    trainer = StandardSFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=training_args,
        callbacks=[ClearCacheCallback()],
    )

    trainer.train()

    final_dir = os.path.join(OUTPUT_DIR, "final_adapter")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"{final_dir}")

if __name__ == "__main__":
    run_resilient_stitching()
