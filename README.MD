# Ergo-1.1T-DFD: Can We Collapse a 1.1T-Parameter MoE into a Dense Model Without Training Data?
### An Open Research Experiment & Call for Community Collaboration

weights on huggingface: https://huggingface.co/qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched

This repository documents an ongoing, open-science attempt to compress a frontier Mixture-of-Experts model (**Amazon-FMR/Ergo**, ~1.1T total parameters / 626 GB in MXFP4) into a **~36.8B parameter dense model** (~21 GB in 4-bit) using **layer-wise, data-free functional distillation** followed by lightweight end-to-end stitching.

> **Status & Call for Help:** The first stage (collapsing all 63 MoE layers of 256 experts each into dense MLPs using calibrated noise alone) succeeded with **0.91–0.97 cosine similarity** per layer on a single RTX 5090. However, the second stage (**end-to-end cross-layer stitching**) has hit a convergence plateau (`loss ~ 7.3`) due to strict single-GPU memory limits (32 GB VRAM) and lack of deeper expertise in large-scale post-distillation alignment. **I am opening all code, findings, and failure logs to the community to help solve the final stitching bottleneck.**

---

## 1. The Core Idea

Frontier MoE models are sparse at inference time (activating only Top-8 out of 256 experts in Amazon Ergo), yet they still require >600 GB of memory just to hold all experts. Existing MoE-to-Dense compression methods require massive GPU clusters and terabytes of pretraining data.

This project tests whether we can **decouple structural compression from data alignment** by combining four ideas from recent literature:

1. **Preserving the Shared Backbone (*DeepSeekMoE*, Dai et al., 2024):** Fine-grained MoEs split each FFN into an always-active *Shared Expert* and sparsely routed experts. We keep the *Shared Expert* 100% untouched so the model never loses its core representational highway, compressing only the 256 routed experts.
2. **All-Expert Consensus Instead of Top-K (*Every Expert Matters*, Zhang et al., 2025):** Rather than mimicking noisy discrete Top-8 routing, we query **all 256 experts simultaneously** and compute a soft consensus weighted equally (50% / 50%) by each expert's activation energy ($L_2$ norm) and the native router's affinity logits.
3. **Data-Free Probing (*ZSKD / DeepInversion*, Nayak et al., 2019; Yin et al., 2020):** Instead of feeding real text through a 626 GB model, we probe each normalized layer independently using isotropic Gaussian noise $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ and train a dense student block (`8192 -> 24576 -> 8192`) to match the 256-expert consensus.
4. **Low-Rank End-to-End Stitching (*MoE-to-Dense*, Krafton AI, 2025; *QLoRA*, Dettmers et al., 2023):** Once all 63 layers are distilled in isolation (~90 seconds per layer), they are stitched back into the official `ErgoForCausalLM` backbone and fine-tuned with QLoRA to remove cross-layer friction.

---

## 2. What Worked & Why the Results Are Promising

Even without access to a server cluster or training corpora, Stage 1 produced strong empirical evidence that the routed manifold of a 1.1T model can be compressed blindly:

* **High Functional Fidelity Without Data:** Across layers `1..63`, the dense student blocks matched the 256-expert consensus on unseen probe vectors with **0.9187 cosine similarity in Layer 1** and **0.947–0.972 cosine similarity from Layer 2 onward**, taking only ~90 seconds per layer on a single RTX 5090.
* **96% Footprint Reduction:** The assembled dense model shrinks from **626 GB** down to **~36.8B parameters (~21–25 GB in 4-bit)**, fitting entirely inside a single 32 GB consumer GPU.
* **Initial Stitching Signal:** When connecting all 63 distilled blocks together for the first time, cross-entropy loss dropped rapidly from an uncalibrated `353.4` down to `~7.3`, proving that gradients flow cleanly across all 64 layers and that the underlying semantic representations survived the collapse.

**Why this matters if solved:** If the remaining stitching bottleneck is resolved, anyone with a single 24–32 GB GPU could compress >1T-parameter open-weight MoEs into fast, locally deployable ~35B–47B dense models without needing enterprise clusters.

---

## 3. Where We Are Stuck (The Exact Technical Bottlenecks)

Right now, end-to-end QLoRA stitching stalls around **`loss ~ 7.2–7.4`**, producing broken/repetitive text. I currently lack both the hardware headroom and the deeper theoretical/engineering background to push past this point.

Here are the **four specific hypotheses** for where the error is coming from—and where community help is most needed:

### Bottleneck 1: Distribution Shift Between Gaussian Noise and Real Activations (`up_proj` & `out_norm` Frozen)
* **What is happening:** The distilled student blocks were trained on isotropic Gaussian noise $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, whereas real hidden states after `pre_feedforward_layernorm` are highly anisotropic.
* **Why it hurts:** Due to VRAM limits, initial stitching only placed LoRA adapters on output projections (`down_proj`, `o_proj`), leaving `up_proj` (before the non-linear `SiLU` gate) and the per-layer output scale `out_norm` frozen. A linear adapter on the output cannot easily undo a non-linear misactivation at the input.

### Bottleneck 2: Gain Mismatch Against the Intact *Shared Expert* ($\eta = \sqrt{8}$)
* **What is happening:** Amazon Ergo scales its routed branch by `moe_routed_scaling_factor` ($\sqrt{8} \approx 2.8284$) before adding it to the *Shared Expert*. However, our softmax consensus over 256 experts has a different variance profile than Top-8 sum routing.
* **Why it hurts:** Multiplying our distilled output by `2.8284` may be drowning out the intact *Shared Expert* signal across all 63 layers before LoRA can rescale it.

### Bottleneck 3: Extreme Hardware Constraints (32 GB VRAM & 262k Vocabulary)
* **What is happening:** Amazon Ergo uses a massive **262,144-token vocabulary**. Unquantized `embed_tokens` and `lm_head` alone consume **8.6 GB**, leaving almost no room alongside the 64 quantized layers (~21.8 GB) on a single 32 GB GPU under Windows WDDM.
* **Why it hurts:** Offloading `embed_tokens`, `norm`, and `lm_head` to CPU with `BitsAndBytes` 4-bit forces tiny batch sizes (`batch=1`, `seq_len=160–256`), restricts which layers/modules can have trainable adapters without triggering driver resets, and slows iteration down to ~20+ hours per run.

### Bottleneck 4: Suboptimal Stitching Objective (Next-Token CE vs. Hidden-State Distillation)
* **What is happening:** We are trying to realign 63 deep layers simultaneously using only final-token Cross-Entropy loss (`SFTTrainer`) on a small dataset.
* **Why it hurts:** With 64 layers in series, final-layer CE gradients suffer from high variance and slow credit assignment to early layers (`layers.1..15`), where the initial cosine similarity (`0.918`) was lowest. Aligning intermediate hidden states directly against the teacher (or using progressive layer-group unfreezing on multi-GPU hardware) would likely converge orders of magnitude faster.

---

## 4. How You Can Help

If you have access to **multi-GPU compute (e.g., 2×–8× A100/H100 or 48 GB+ GPUs)** or experience in **MoE distillation, layer-wise alignment, or post-quantization recovery**, any contribution is welcome:

1. **Test Full-Module Stitching Without OOM:** Run `fase2_stitching_resilient.py` with LoRA enabled on **all projections (`up_proj`, `down_proj`, `qkv_proj`, `o_proj`) + trainable `out_norm`** and longer context (`seq_len >= 1024`) on continuous pretraining text (e.g., FineWeb-Edu / Cosmopedia) without CPU offloading.
2. **Calibrate the Routed Scaling Factor ($\eta$):** Evaluate the optimal initial scaling ratio between the distilled dense branch and the intact `Shared Expert` before stitching begins.
3. **Hidden-State Alignment:** Replace or augment pure Cross-Entropy stitching with intermediate layer activation matching against teacher checkpoints.

---

## 5. Repository Map

* `distill_ergo_all_layers.py` — Stage 1: Streaming MXFP4 $\rightarrow$ FP8 dequantization and data-free all-expert consensus distillation (`layers.1..63`).
* `assemble_ergo_dense.py` & `convert_keys_to_official.py` — Extracts intact shared weights, injects the 63 distilled dense blocks, and aligns tensor keys with Hugging Face's native `ErgoForCausalLM`.
* `modeling_ergo_dense.py` — Model definition subclassing `ErgoForCausalLM` (includes a forward pre-hook workaround for the upstream `uint8` dtype cast bug under 4-bit `BitsAndBytes`).
* `fase2_stitching_resilient.py` — Fault-tolerant single-GPU QLoRA stitching script with automatic checkpoint recovery.
* `fase3_merge_and_quantize.py` & `fase4_eval_pareto.py` — CPU adapter merging, 4-bit export, and `lm-eval` benchmarking scripts (ready to run once stitching converges).

---

## References

* **DeepSeekMoE:** Dai et al., *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*, arXiv:2401.06066 (2024).
* **Every Expert Matters:** Zhang et al., *"Every Expert Matters: Towards Effective Knowledge Distillation for Mixture-of-Experts Language Models"*, arXiv:2502.12947 (2025).
* **MoE-to-Dense:** Krafton AI Research, *"Training Compact Dense Language Models via Layer-Wise Mixture-of-Experts Distillation"* (RAON-1 Nano, 2025).
* **Merge, Then Compress:** Li et al., *"Merge, Then Compress: Demystifying Efficient SMoE with Routing Information"*, ICLR (2024).
* **Data-Free KD:** Nayak et al., *"Zero-Shot Knowledge Distillation in Deep Networks"*, ICML (2019); Yin et al., *"Dreaming to Distill: Data-Free Knowledge Transfer via DeepInversion"*, CVPR (2020).
* **QLoRA:** Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"*, NeurIPS (2023).
