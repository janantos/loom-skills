# Facet: vision

The package has image input (`cfg["vision"]`: mmproj file, projector family, image markers, M-RoPE). Text-only requests and the text programs are unchanged. The encoders, the projector families (gemma4v, qwen3vl_merger, qwen2.5vl_merger, muse-glimmer), how to add one and the pitfalls are in the vision encoders node (`arch/vision/porting.md`, printed after this file for the porting topic); the vision gate is in topic benchmark.

## Encoder attention kernel (choice vision.attn.kernel)

Full (unwindowed) attention layers go through `gen_vision.attention_full`, choice `vision.attn.kernel` (this facet's
scope.json sets `x3pv`). The legacy `scalar` kernel (one 32-lane workgroup per query and head, every key row from global
memory) grows with the square of the patch count: the Qwen3.8-27B projector took ~65 s for a 1437x1372 image (7972
patches x 27 layers) on Strix Halo, against ~10 s in llama.cpp. `vision/attn_wmma.py` tiles it on WMMA (that image: 10.2 s
end to end, text prefill included; Inkling-2-Mini 87 -> 2.2 s). `x3pv` splits Q, K, P and V into f16 high + low parts (3 WMMAs per product):
1e-4 vs NumPy and encoder row-cos 0.99998 (scalar 0.99997); plain `f16` moves greedy replies earlier than the scalar
kernel's own 1-ulp sensitivity on Inkling-2-Mini. x3pv needs 56 KiB of workgroup memory at head_dim <= 72, 63.5 KiB at
80; above that `attention_full` steps down to f16 (<= 96), then to scalar. Windowed layers keep `gen_vision.attention`.
