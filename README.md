# SmolLM-135M-Transformer-Implementation-from-Scratch-Jan-2026-May-2026

Built a 135M-parameter causal language model from scratch in PyTorch, implementing every transformer component without high-level library abstractions — then validated output correctness against HuggingFace's reference SmolLM-135M at the token level.

What I built:
 - Rotary Position Embedding (RoPE): frequency table generation, position-aware Q/K rotation, KV-cache-safe sequence length handling
 - Grouped-Query Attention (GQA): KV-head sharing via repeat_kv, scaled dot-product attention (1/√head_dim), causal masking, W_output projection
 - SwiGLU Feed-Forward Network: 3-layer MLP (gate / up / down) with SiLU gating — matching LLaMA-family architecture
 - RMSNorm: pre-norm architecture with numerically correct inverse-RMS scaling via torch.rsqrt
 - Full decoder stack: 30 LlamaDecoder layers with residual connections, tied embeddings, and a causal LM head

Outcome: model produces token-for-token identical outputs to HuggingFace's SmolLM-135M on greedy decoding benchmarks.
