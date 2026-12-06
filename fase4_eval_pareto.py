import os
import json
import time
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from transformers import AutoTokenizer
from modeling_ergo_dense import ErgoDenseForCausalLM

FINAL_4BIT_DIR = "./Ergo-1.1T-DFD-47B-4bit"
RESULTS_FILE = "./pareto_benchmark_results.json"

def benchmark_throughput_and_vram(model, tokenizer, gen_tokens: int = 256):
    torch.cuda.reset_peak_memory_stats(0)
    prompt = "Explain the mathematical formulation of Mixture-of-Experts routing and derive its computational complexity."
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

    # Warmup
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=gen_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    tokens_generated = out.shape[1] - inputs["input_ids"].shape[1]
    tps = tokens_generated / elapsed
    peak_vram_gb = torch.cuda.max_memory_allocated(0) / (1024**3)

    return {
        "tokens_per_second": round(tps, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
    }

def run_pareto_benchmarks():
    tokenizer = AutoTokenizer.from_pretrained(FINAL_4BIT_DIR)
    model = ErgoDenseForCausalLM.from_pretrained(
        FINAL_4BIT_DIR,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    print("1. (tokens/s) VRAM...")
    hw_metrics = benchmark_throughput_and_vram(model, tokenizer)
    print(f"   ->: {hw_metrics['tokens_per_second']} tok/s | VRAM: {hw_metrics['peak_vram_gb']} GB")

    print("2. (GSM8K, MMLU-Pro, ARC-Challenge)...")
    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=4)

    eval_results = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=["gsm8k", "mmlu_pro", "arc_challenge"],
        num_fewshot=5,
        log_samples=False,
    )

    summary = {
        "model": "Ergo-1.1T-DFD-47B-4bit (Layer-wise Data-Free All-Expert Distillation)",
        "original_vram_gb": 626.0,
        "compressed_vram_gb": hw_metrics["peak_vram_gb"],
        "compression_ratio": round(626.0 / hw_metrics["peak_vram_gb"], 2),
        "throughput_tok_s": hw_metrics["tokens_per_second"],
        "benchmarks": {
            task: {
                k: round(v * 100, 2) if isinstance(v, float) and "stderr" not in k else v
                for k, v in metrics.items()
            }
            for task, metrics in eval_results["results"].items()
        }
    }

    with open(RESULTS_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PARETO ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    run_pareto_benchmarks()
