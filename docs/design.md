# Design decisions

Working notes behind the formulas. The README will carry the user-facing version with references.

## Units
- All memory quantities are `int` bytes end to end. GiB (2^30) only appears when rendering.
- Fractions such as `gpu_memory_utilization` are floats only at the boundary; the result is
  converted to bytes with `int(...)` (floor) immediately.

## GPU catalog
- VRAM is the total reported by CUDA (`torch.cuda.mem_get_info()[1]`, what vLLM uses),
  not the marketing figure. Each entry records where its number came from; entries not
  measured on real hardware are marked unverified.
- FP8 support is tracked per GPU *and* per attention backend: FP8 KV cache on Ampere (A100)
  depends on the backend, so it is checked, never assumed.

## Model parsing (config.json)
- `max_model_len` upper bound is `max_position_embeddings` as published. It is never multiplied
  by `rope_scaling.factor`: Llama 3.1 already ships 131072, and Qwen2.5's YaRN is not active
  by default.
- Sliding window is detected via `use_sliding_window` when present (Qwen2.5 sets
  `sliding_window` but disables it with `use_sliding_window: false`), otherwise via a non-null
  `sliding_window` (Mistral v0.1). v1 reports it and warns; it does not model it.

## Weights
1. Preferred source: `metadata.total_size` from `model.safetensors.index.json` (bytes on disk).
   - Single-file checkpoints have no index; read the safetensors header instead.
   - DeepSeek-V3: `total_size` includes the MTP layer (`model.layers.{num_hidden_layers}.*`),
     which vLLM does not load without speculative decoding. Detect it in `weight_map` and
     subtract its estimated size.
   - `total_size` already reflects the checkpoint's own quantization; if the user asks for a
     different one, fall back to the config estimate.
2. Fallback: estimate from config.json, flagged as such in the output. For DeepSeek, account
   for `first_k_dense_replace` dense layers, shared experts and the excluded MTP layer.

## KV cache
- TP validation: require `n_kv % TP == 0` or `TP % n_kv == 0`, so `n_kv_gpu` is an integer
  (`n_kv / TP`, or 1 when KV heads are replicated).
- MLA: latent cache `L * (kv_lora_rank + qk_rope_head_dim) * b_kv`, replicated per TP rank.
- `block_size`: 16 by default, 64 for MLA (FlashMLA). Overridable, since other backends differ.

## Budget
- Activation peak includes sampler logits: `max_num_seqs * vocab_size * 4` bytes (fp32).
- Remaining activation and non-torch overheads are heuristics calibrated against vLLM logs.

## vLLM reference version
- Pinned in `kvcp.VLLM_REFERENCE_VERSION`, printed by the CLI and stated in the README.
