"""Kernel unit tests for a gen_llm.py build: numpy references from gguf dequantization.

usage: python make_kernel_tests.py CONFIG.json OUTDIR      (tools venv: gguf, numpy)
       run_kernel_tests.sh PACKAGE OUTDIR                  (loom-test on the GPU)
Covers g_embed, the decode matvecs (1- and 4-token variants; with ACT_Q8, the default, g_quant_q8 + the
int8-activation 1-/4-/8-/16-token variants for formats.ICODES) for one tensor of each (format, K) of the trunk and the MTP block, the QK-norm + RoPE kernel (incl. head_dim 256 / partial
RoPE, q/k/v biases), and for hybrid models the whole gated delta-net chain on a span that
continues a stored recurrent state (conv, history commit, q/k norms,
recurrence, gated norm, published state). Extend it
when you add a kernel: a kernel that passes here but breaks end-to-end is
usually a launch-shape/indexing assumption (e.g. one-wave rows), so test the
real shapes of the model, not toy ones.
"""
import json, sys, os, numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_choices  # noqa: E402  the choices the model's kernels were generated with (resolved.env of the package, else resolved here)
kb_choices.apply_for_tests(json.load(open(sys.argv[1])))
from mv_rows import pick_r, iq_r, flash2_deep_from  # noqa: E402
from gen_gemm import HELPER as GEMM_HELPER, IQ4_NATIVE as _IQ4_NATIVE, Q3_K_NATIVE as _Q3_K_NATIVE  # noqa: E402
_IQ4_NATIVE_FMTS = frozenset(({"iq4_xs", "iq4_nl"} if _IQ4_NATIVE else set()) | ({"q3_k"} if _Q3_K_NATIVE else set()))   # prefill.gemm.iq4_native / q3_k_native: their own 128/256-row GEMMs, tested like the K-quants'
_MIXED_FMTS = {"q4_k", "q5_k", "q6_k"} | ({"iq4_xs"} if _IQ4_NATIVE else set()) \
    | ({"iq4_nl"} if _IQ4_NATIVE and os.environ.get("GEMM_M256_MIXED_NL", "0").strip().lower() not in ("", "0", "false", "no", "off") else set()) \
    | ({"q3_k"} if _Q3_K_NATIVE else set())   # gen_llm.M256_MIXED_FMTS
from gen_gemm_rdna4 import f16o_swiglu as _f16o_on  # noqa: E402  formats with no 256-row (_m256) GEMM
ACT_Q8 = os.environ.get("ACT_Q8", "1") == "1"   # gen_llm.py's default: int8 activations for these formats
from formats import ICODES as IQ_FMTS  # noqa: E402  (gen_llm.py takes int8 activations for these)
import attn_rules  # noqa: E402


def q8_ref(xs):
    """llama.cpp quantize_q8_1 per 32-value group (d = amax/127 rounded to F16, q = round(x/d)): the dequantized
    activations the _q8 kernels contract with."""
    g = xs.reshape(xs.shape[0], -1, 32).astype(np.float32)
    d = np.abs(g).max(-1, keepdims=True) / np.float32(127)
    v = np.divide(g, d, out=np.zeros_like(g), where=d > 0)
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return (q * d.astype(np.float16).astype(np.float32)).reshape(xs.shape)


cfg = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
def QS(c): return c.get("q_scale") or 1.0   # granite: the score scale folded into the stored queries (gen_llm.qk_rope)
from formats import split_parts, SPLIT  # noqa: E402
if (cfg.get("source") or {}).get("kind") == "safetensors":   # an HF checkpoint (inspect_safetensors.py): its own bytes, numpy references
    import st_tensors
    T = st_tensors.load(cfg)
    def raw(name): return np.asarray(T[name].data).view(np.int8).reshape(-1)
    def deq(name):
        t = T[name]; v = t.values()
        return v.reshape(int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else np.asarray(v, dtype=np.float32)
else:
    T = {t.name: t for p in split_parts(cfg["gguf"]) for t in GGUFReader(p).tensors}
    def raw(name): return np.asarray(T[name].data).view(np.int8).reshape(-1)
    def deq(name):
        t = T[name]; return dequantize(np.asarray(t.data), t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else np.asarray(t.data, dtype=np.float32)
# The layers whose projections get matvec / GEMM cases: the trunk, then the MTP (NextN) block (cfg["mtp"]["layers"]), whose
# matrices can have formats or shapes no trunk layer has (bartowski Qwen3.8-27B: a Q4_0 block on a Q6_K / Q8_0 trunk, and the
# 2*hidden-wide eh_proj): its proposals launch those kernels on every drafted step.
KT_LAYERS = list(range(cfg["layers"])) + [li for li in (cfg.get("mtp") or {}).get("layers", []) if li >= cfg["layers"]]
def layer_ffn(li):
    f = cfg["ffn"]
    return (f[li] if li < len(f) else max(f)) if isinstance(f, list) else f
def layer_heads(li):
    lh = cfg.get("layer_heads") or []
    return lh[li] if li < len(lh) else cfg["heads"]
def raw_scale(name): return np.asarray(T[name].scale).view(np.int8).reshape(-1)   # the scale plane of a split-plane format (formats.SPLIT)
def split_w(name, tag, key="w"):
    """(file decl, launch arg, launch type) of a split-plane weight's scale operand, saved as <tag>_<key>s; empty for other formats."""
    if T[name].tensor_type.name.lower() not in SPLIT:
        return "", "", ""
    ws = raw_scale(name); save(f"{tag}_{key}s", ws)
    return f'  %{key}s = check.file.read.npy path("{tag}_{key}s.npy") : {ty(ws)}\n', f", %{key}s", ", " + ty(ws)
G_GROUPED = (cfg.get("gdn") or {}).get("v_order") == "grouped"   # HF value heads are grouped by key head (gen_gdn.kh_line); GGUF files hold them tiled
H, D, QH, KVH, eps = cfg["hidden"], cfg["head_dim"], cfg["heads"], cfg["kv_heads"], cfg["rms_eps"]
rng = np.random.default_rng(0)


def ffn_act(g):
    """The FFN gate activation of the reference: gelu-tanh for GEGLU (cfg ffn_act "gelu"), else SiLU (SwiGLU)."""
    if cfg.get("ffn_act") == "gelu":
        return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))
    return g / (1 + np.exp(-g))
cases = []
KS = os.environ.get("KTEST_HEADS_SFX", "")   # a child run for a narrower query-head count (see the end): _h<heads>
def save(n, a): np.save(os.path.join(out, n + KS + ".npy"), a)
# The output gate as llama.cpp applies it (cfg attn_gate_act): sigmoid, or softplus (laguna, applied per head by
# g_gate_heads); gate_mul is what the combine / flash kernels apply to the gate buffer (softplus: the value as stored).
def gate_act(g): return np.log1p(np.exp(g)) if cfg.get("attn_gate_act") == "softplus" else 1 / (1 + np.exp(-g))
def gate_mul(g): return g if cfg.get("attn_gate_act") == "softplus" else gate_act(g)
def tile_starts(info):
    """First tokens of the 16-token tiles g_attention_fallback_list gives to flash2: live, one row, consecutive
    positions, the first at a position multiple of 16. Every other token is the listed fallback's."""
    return [s for s in range(len(info) - 15)
            if info[s, 1] % 16 == 0 and (info[s:s + 16, 0] == info[s, 0]).all() and (info[s:s + 16, 2] != 0).all()
            and (info[s:s + 16, 1] == info[s, 1] + np.arange(16)).all()]
def covered_tokens(info):
    cov = np.zeros(len(info), bool)
    for s in tile_starts(info): cov[s:s + 16] = True
    return cov
def partial_tokens(info):
    """Tokens g_attention_flash2_partial computes: those of a run of 9 or more tokens (one row, consecutive positions, live)
    that no whole tile covers (the run's head and tail blocks, or all of it when it never fills a block)."""
    cov = covered_tokens(info); out = np.zeros(len(info), bool); i = 0
    while i < len(info):
        j = i
        while info[j, 2] != 0 and j + 1 < len(info) and info[j + 1, 2] != 0 and info[j + 1, 0] == info[i, 0] and info[j + 1, 1] == info[j, 1] + 1:
            j += 1
        if info[i, 2] != 0 and j - i + 1 >= 9:
            out[i:j + 1] = ~cov[i:j + 1]
        i = j + 1
    return out
def flash_covered(info):
    """Tokens the flash kernels (whole tiles and partial tiles) compute; every other token is the listed fallback's."""
    return covered_tokens(info) | partial_tokens(info)
def list_launch(tv, t, info, sfx=""):
    """Build the epoch's work lists from INFO (%tiles, %flist, %fcount, each + SFX); TV: the token count's SSA value."""
    return (f"  %tiles{sfx} = check.generate.fill value(1073741823) : tensor<{t}xi32>\n  %flist{sfx} = check.generate.fill value(0) : tensor<{t}xi32>\n"
            f"  %fcount{sfx} = check.generate.fill value(0) : tensor<64xi32>\n"
            f"  kernel.launch @g_attention_fallback_list[{tv}]({tv}, {info}, %tiles{sfx}, %flist{sfx}, %fcount{sfx}) : "
            f"[index](index, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{t}xi32>, tensor<64xi32>)\n")
def ty(a): return "tensor<" + "x".join(map(str, a.shape)) + "x" + {"float32": "f32", "int8": "i8", "int32": "i32", "float16": "f16"}[str(a.dtype)] + ">"
# 1. embed
ids = np.array([0, cfg['vocab'] - 1, cfg['vocab'] // 2, 1000], dtype=np.int32); t = len(ids)
# M-RoPE (cfg "mrope"): the rope kernel also reads the epoch metadata (one span, offset 0: rotary position =
# KV position, as in a text-only epoch) and the input buffer (unused without media)
MR = bool(cfg.get("mrope"))
if MR:
    save("mr_meta", np.array([1] + [0] * 15, np.int32))
def mr_decl(t):
    return (f"  %mr_meta = check.file.read.npy path(\"mr_meta.npy\") : tensor<16xi32>\n  %mr_ids = check.generate.fill value(0) : tensor<{t * 8}xi32>\n" if MR else "")
MR_ARGS = ", %mr_meta, %mr_ids" if MR else ""
def mr_types(t):
    return f", tensor<16xi32>, tensor<{t * 8}xi32>" if MR else ""
# image input (cfg "vision"): g_embed also takes the epoch metadata and token info; plain epochs have metadata word 2 = 0
VIS = bool(cfg.get("vision"))
VMETA = (f"\n  %meta = check.generate.fill value(0) : tensor<4xi32>\n  %tinfo = check.generate.fill value(0) : tensor<{t}x4xi32>" if VIS else "")
VARGS = ", %meta, %tinfo" if VIS else ""
VTYPES = f", tensor<4xi32>, tensor<{t}x4xi32>" if VIS else ""
E = deq("token_embd.weight"); w = deq("blk.0.attn_norm.weight")
x = E[ids]
if cfg.get("embed_norm"): x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)  # weightless embedding RMSNorm
if cfg.get("embed_scale"): x = x * cfg["embed_scale"]
h = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
tab = raw("token_embd.weight")
for n, a in [("e_ids", ids), ("e_tab", tab), ("e_w", w.astype(np.float32)), ("e_x", x.astype(np.float32)), ("e_h", h.astype(np.float32))]: save(n, a)
cases.append(f"""check.case public @embed {{
  %t = check.literal value({t}) : index
  %ids = check.file.read.npy path("e_ids.npy") : {ty(ids)}
  %tab = check.file.read.npy path("e_tab.npy") : {ty(tab)}
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("e_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("e_h.npy") : tensor<{t}x{H}xf32>
  %x = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  %h = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>{VMETA}
  kernel.launch @g_embed[%t](%t, %ids{VARGS}, %tab, %w, %x, %h) : [index](index, {ty(ids)}{VTYPES}, {ty(tab)}, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
if VIS:   # a media epoch: 8-word records, token 1 carries a feature row (copied unscaled), all inputs live
    rng = np.random.default_rng(0); feat = rng.standard_normal(H).astype(np.float32)
    recs = np.zeros((t, 8), np.int32); recs[:, 0] = ids; recs[1, 1] = t * 32
    packet = np.concatenate([recs.reshape(-1), feat.view(np.int32)])
    meta = np.array([t, 0, 1, 0], np.int32); tinfo = np.zeros((t, 4), np.int32); tinfo[:, 2] = 1
    xm = x.astype(np.float32).copy()
    xm[1] = feat / np.sqrt((feat * feat).mean() + 1e-5) if cfg.get("embed_norm") else feat   # the weightless embedding norm applies to features too
    hm = xm / np.sqrt((xm * xm).mean(-1, keepdims=True) + eps) * w
    for n, a in [("m_pk", packet), ("m_meta", meta), ("m_info", tinfo), ("m_x", xm.astype(np.float32)), ("m_h", hm.astype(np.float32))]: save(n, a)
    # DeepStack: g_deepstack adds feature slice `level` of image inputs (tokens 1 and 3) to x and renormalizes h
    NDS = int((cfg.get("vision") or {}).get("deepstack") or 0)
    if NDS:
        level = NDS; drng = np.random.default_rng(7)
        drows = drng.standard_normal((2, (NDS + 1) * H)).astype(np.float32)
        drecs = np.zeros((t, 8), np.int32); drecs[:, 0] = ids; drecs[1, 1] = t * 32; drecs[3, 1] = t * 32 + (NDS + 1) * H * 4
        dpk = np.concatenate([drecs.reshape(-1), drows.reshape(-1).view(np.int32)])
        x0 = drng.standard_normal((t, H)).astype(np.float32); h0 = drng.standard_normal((t, H)).astype(np.float32)
        xd, hd = x0.copy(), h0.copy()
        for j, tok in enumerate((1, 3)):
            xd[tok] = x0[tok] + drows[j, level * H:(level + 1) * H]
            hd[tok] = xd[tok] / np.sqrt((xd[tok] * xd[tok]).mean() + eps) * w
        for n, a in [("d_pk", dpk), ("d_x0", x0), ("d_h0", h0), ("d_x", xd), ("d_h", hd.astype(np.float32))]: save(n, a)
        cases.append(f"""check.case public @deepstack_media {{
  %t = check.literal value({t}) : index
  %level = check.literal value({level}) : index
  %pk = check.file.read.npy path("d_pk.npy") : {ty(dpk)}
  %meta = check.file.read.npy path("m_meta.npy") : tensor<4xi32>
  %tinfo = check.file.read.npy path("m_info.npy") : tensor<{t}x4xi32>
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %x = check.file.read.npy path("d_x0.npy") : tensor<{t}x{H}xf32>
  %h = check.file.read.npy path("d_h0.npy") : tensor<{t}x{H}xf32>
  %ex = check.file.read.npy path("d_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("d_h.npy") : tensor<{t}x{H}xf32>
  kernel.launch @g_deepstack[%t](%t, %level, %pk, %meta, %tinfo, %w, %x, %h) : [index](index, index, {ty(dpk)}, tensor<4xi32>, tensor<{t}x4xi32>, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
    cases.append(f"""check.case public @embed_media {{
  %t = check.literal value({t}) : index
  %pk = check.file.read.npy path("m_pk.npy") : {ty(packet)}
  %meta = check.file.read.npy path("m_meta.npy") : tensor<4xi32>
  %tinfo = check.file.read.npy path("m_info.npy") : tensor<{t}x4xi32>
  %tab = check.file.read.npy path("e_tab.npy") : {ty(tab)}
  %w = check.file.read.npy path("e_w.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("m_x.npy") : tensor<{t}x{H}xf32>
  %eh = check.file.read.npy path("m_h.npy") : tensor<{t}x{H}xf32>
  %x = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  %h = check.generate.fill value(0.0) : tensor<{t}x{H}xf32>
  kernel.launch @g_embed[%t](%t, %pk, %meta, %tinfo, %tab, %w, %x, %h) : [index](index, {ty(packet)}, tensor<4xi32>, tensor<{t}x4xi32>, {ty(tab)}, tensor<{H}xf32>, tensor<{t}x{H}xf32>, tensor<{t}x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
# 2. matvec per (tensor) for t=1 and t=4 variants
seen = set(); todo = []
VD = cfg["gdn"]["inner"] if cfg.get("gdn") else 0
for li in KT_LAYERS:
    for nm_, K in [("attn_q", H), ("attn_k", H), ("attn_v", H), ("ffn_down", layer_ffn(li)), ("attn_output", layer_heads(li) * D), ("ffn_gate", H),
                   ("attn_qkv", H), ("attn_gate", H), ("ssm_alpha", H), ("ssm_out", VD),
                   ("ffn_gate_shexp", H), ("ffn_down_shexp", (cfg.get("moe") or {}).get("shared_ffn", 0)), ("nextn.eh_proj", 2 * H)]:
        name = f"blk.{li}.{nm_}.weight"
        if name not in T:
            continue
        key = (T[name].tensor_type.name.lower(), K)
        if key not in seen: seen.add(key); todo.append((name, K))
for name, K in todo:
    fmt = T[name].tensor_type.name.lower(); W = deq(name); n = W.shape[0]
    for tg in (1, 4):
        if ACT_Q8 and fmt in IQ_FMTS:
            break
        xs = rng.standard_normal((tg, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
        tag = name.replace(".", "_") + f"_t{tg}"
        save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        kern = f"g_mv_{fmt}_k{K}" + ("_t4" if tg == 4 else "")
        _R = pick_r(n, K, tg)   # the variant the model launches (gen_llm uses the same rule)
        if _R != 16: kern += f"_r{_R}"
        wt = ty(raw(name))
        sd, sa, st = split_w(name, tag)
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
    if ACT_Q8 and fmt in IQ_FMTS:   # g_quant_q8 then the int8 matvec, at the 1-, 4- and 8-token variants
        for tg in (1, 4, 8, 16):
            xs = rng.standard_normal((tg, K)).astype(np.float32); y = q8_ref(xs).astype(np.float64) @ W.T.astype(np.float64)
            tag = name.replace(".", "_") + f"_q8_t{tg}"
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            _R = iq_r(n, K, tg)   # gen_llm.py mv_name's rule
            kern = f"g_mv_{fmt}_k{K}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{_R}" if _R != 16 else "")
            _R1 = iq_r(n, K, 1)
            k1 = f"g_mv_{fmt}_k{K}_q8" + (f"_r{_R1}" if _R1 != 16 else "")
            # verify == decode: the multi-token variant must round every token exactly as the 1-token kernel
            # (run here over the same tg tokens) does
            same = (f"""  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y1) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {ty(raw(name))}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
""" if tg > 1 else "")
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
{same}  check.return
}}
""")
# 2'. split-plane formats: every output width of one K picks its own rows-per-workgroup variant (pick_r), and prefill takes the 16-row
# 4-token kernel for a 48-row projection (gen_llm.lin_mv): one case per (K, output width) the model's projections have beyond section 2's first
seen_split = {(T[nm].tensor_type.name.lower(), K, int(T[nm].shape[1])) for nm, K in todo}
for li in range(cfg["layers"]):
    for nm_, K in [("attn_q", H), ("attn_k", H), ("attn_v", H), ("attn_qkv", H), ("attn_gate", H), ("ssm_alpha", H), ("ssm_beta", H), ("ssm_out", VD)]:
        name = f"blk.{li}.{nm_}.weight"
        if name not in T or T[name].tensor_type.name.lower() not in SPLIT:
            continue
        n = int(T[name].shape[1]); key = (T[name].tensor_type.name.lower(), K, n)
        if key in seen_split or nm_ == "attn_gate" and cfg.get("attn_gate") == "per_head":
            continue
        seen_split.add(key); fmt = key[0]; W = deq(name)
        for tg in (1, 4):
            xs = rng.standard_normal((tg, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
            tag = name.replace(".", "_") + f"_t{tg}"
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            kern = f"g_mv_{fmt}_k{K}" + ("_t4" if tg == 4 else ""); _R = pick_r(n, K, tg)
            if _R != 16: kern += f"_r{_R}"
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if ACT_Q8 and fmt in IQ_FMTS:   # the int8-activation variants of this width (decode.mxfp4s.act_q8): g_quant_q8 then g_mv_<fmt>_k<K>[_t<tg>]_q8[_r<R>]
            for tg in (1, 4, 8, 16):
                xs = rng.standard_normal((tg, K)).astype(np.float32); y = q8_ref(xs).astype(np.float64) @ W.T.astype(np.float64)
                tag = name.replace(".", "_") + f"_q8_t{tg}"
                save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
                _R = iq_r(n, K, tg); kern = f"g_mv_{fmt}_k{K}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{_R}" if _R != 16 else "")
                wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
                cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %xq, %w{sa}, %y) : [index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {wt}{st}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if n % 16 == 0 and pick_r(n, K, 4) != 16 and nm_ in ("ssm_alpha", "ssm_beta"):   # prefill's 16-row 4-token kernel (lin_mv) on the same weight
            xs = rng.standard_normal((4, K)).astype(np.float32); y = xs @ W.T.astype(np.float64)
            tag = name.replace(".", "_") + "_t4r16"
            save(tag + "_w", raw(name)); save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
            wt = ty(raw(name)); sd, sa, st = split_w(name, tag)
            cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value(4) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("{tag}_w.npy") : {wt}
{sd}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<4x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<4x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<4x{n}xf32>
  kernel.launch @g_mv_{fmt}_k{K}_t4[%n, %t](%n, %t, %acc, %x, %w{sa}, %y) : [index, index](index, index, i32, tensor<4x{K}xf32>, {wt}{st}, tensor<4x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<4x{n}xf32>
  check.return
}}
""")
# 2a. per-head attention gate (cfg attn_gate "per_head"): n = heads rows, run by gen_llm.lin_mv on f32 activations at
# every token count: the 1-token and 4-token kernels at the decode R, and the 4-token R=16 kernel prefill takes
if cfg.get("attn_gate") == "per_head":
    name = next(f"blk.{i}.attn_gate.weight" for i in range(cfg["layers"]) if f"blk.{i}.attn_gate.weight" in T)
    fmt = T[name].tensor_type.name.lower(); W = deq(name); n = W.shape[0]
    R1 = pick_r(n, H, 1)
    variants = [(1, R1), (4, R1)] + ([(4, 16)] if R1 != 16 and n % 16 == 0 else [])
    save("hg_w", raw(name)); wt = ty(raw(name))
    for tg, R in variants:
        xs = rng.standard_normal((tg, H)).astype(np.float32); y = xs @ W.T.astype(np.float64)
        tag = f"hg_t{tg}_r{R}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        kern = f"g_mv_{fmt}_k{H}" + (f"_t{tg}" if tg > 1 else "") + (f"_r{R}" if R != 16 else "")
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("hg_w.npy") : {wt}
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{H}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w, %y) : [index, index](index, index, i32, tensor<{tg}x{H}xf32>, {wt}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
# 2b. int8 gate/up (swiglu) matvec: the 8/16-token variants (BFLY_PERM, 32 rows) equal the 1-token kernel bit for bit
# (one layer per gate format: the trunk's, then an MTP block's of another format, whose cases get the suffix _l<layer>)
_gl = {}
for li in KT_LAYERS:
    if f"blk.{li}.ffn_gate.weight" in T and f"blk.{li}.ffn_up.weight" in T:
        _gl.setdefault(T[f"blk.{li}.ffn_gate.weight"].tensor_type, li)
for _gi, _g in enumerate(_gl.values() if ACT_Q8 else ()):
    _sx = "" if _gi == 0 else f"_l{_g}"
    gn, un = f"blk.{_g}.ffn_gate.weight", f"blk.{_g}.ffn_up.weight"
    fmt = T[gn].tensor_type.name.lower(); n = int(T[gn].shape[1])
    if fmt in IQ_FMTS and T[un].tensor_type.name.lower() == fmt:
        save(f"sw{_sx}_g", raw(gn)); save(f"sw{_sx}_u", raw(un)); gt, ut = ty(raw(gn)), ty(raw(un))
        for tg in (8, 16):
            save(f"sw{_sx}_x{tg}", rng.standard_normal((tg, H)).astype(np.float32))
            R1, Rt = iq_r(n, H, 1, True), iq_r(n, H, tg, True)
            k1 = f"g_mv_{fmt}_k{H}_swiglu_q8" + (f"_r{R1}" if R1 != 16 else "")
            kt = f"g_mv_{fmt}_k{H}_swiglu_t{tg}_q8" + (f"_r{Rt}" if Rt != 16 else "")
            sig = f"[index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {gt}, {ut}, tensor<{tg}x{n}xf32>)"
            cases.append(f"""check.case public @mvsw_same_t{tg}{_sx} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("sw{_sx}_g.npy") : {gt}
  %wu = check.file.read.npy path("sw{_sx}_u.npy") : {ut}
  %x = check.file.read.npy path("sw{_sx}_x{tg}.npy") : tensor<{tg}x{H}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * H}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{H}xf32>, tensor<{tg}x{2 * H}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y) : {sig}
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y1) : {sig}
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        # the 1-token kernel against numpy: act(gate) * up on the int8 activations (SwiGLU, or GEGLU for ffn_act gelu)
        xs = rng.standard_normal((1, H)).astype(np.float32); xq = q8_ref(xs).astype(np.float64)
        ysw = ffn_act(xq @ deq(gn).T.astype(np.float64)) * (xq @ deq(un).T.astype(np.float64))
        save(f"sw{_sx}_x1", xs); save(f"sw{_sx}_y1", ysw.astype(np.float32))
        R1 = iq_r(n, H, 1, True)
        k1 = f"g_mv_{fmt}_k{H}_swiglu_q8" + (f"_r{R1}" if R1 != 16 else "")
        cases.append(f"""check.case public @mvsw_ref_t1{_sx} {{
  %n = check.literal value({n}) : index
  %t = check.literal value(1) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %w = check.file.read.npy path("sw{_sx}_g.npy") : {gt}
  %wu = check.file.read.npy path("sw{_sx}_u.npy") : {ut}
  %x = check.file.read.npy path("sw{_sx}_x1.npy") : tensor<1x{H}xf32>
  %e = check.file.read.npy path("sw{_sx}_y1.npy") : tensor<1x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<1x{2 * H}xi8>
  %y = check.generate.fill value(0.0) : tensor<1x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<1x{H}xf32>, tensor<1x{2 * H}xi8>)
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %w, %wu, %y) : [index, index](index, index, i32, tensor<1x{2 * H}xi8>, {gt}, {ut}, tensor<1x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<1x{n}xf32>
  check.return
}}
""")
# 2b'. g_silu_mul (layers whose ffn_gate and ffn_up formats differ: two projections, then act(gate) * up in place).
# GEGLU builds only: the SwiGLU kernel's bounds are proven from the model's launch (constant n), not as a test root.
if cfg.get("ffn_act") == "gelu" and any(f"blk.{li}.ffn_gate.weight" in T and f"blk.{li}.ffn_up.weight" in T
       and T[f"blk.{li}.ffn_gate.weight"].tensor_type != T[f"blk.{li}.ffn_up.weight"].tensor_type for li in range(cfg["layers"])):
    FFW = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
    fg = (2 * rng.standard_normal((3, FFW))).astype(np.float32); fu = rng.standard_normal((3, FFW)).astype(np.float32)
    save("sm_f", fg); save("sm_u", fu); save("sm_y", (ffn_act(fg.astype(np.float64)) * fu).astype(np.float32))
    cases.append(f"""check.case public @silu_mul {{
  %t = check.literal value(3) : index
  %n = check.literal value({FFW}) : index
  %f = check.file.read.npy path("sm_f.npy") : tensor<3x{FFW}xf32>
  %u = check.file.read.npy path("sm_u.npy") : tensor<3x{FFW}xf32>
  %e = check.file.read.npy path("sm_y.npy") : tensor<3x{FFW}xf32>
  kernel.launch @g_silu_mul[%t](%t, %n, %f, %u) : [index](index, index, tensor<3x{FFW}xf32>, tensor<3x{FFW}xf32>)
  check.expect.close actual(%f) expected(%e) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{FFW}xf32>
  check.return
}}
""")
# 2c. int8 pair matvecs (gen_llm PAIR_PROJ: attention q + gate, k + v of one format and shape): at 8 and 16 tokens
# each output equals the 1-token single-weight kernel on that weight bit for bit
_al = {}   # one layer per attention format (the trunk's, then an MTP block's of another format: cases suffixed _l<layer>)
for li in KT_LAYERS:
    if f"blk.{li}.attn_q.weight" in T:
        _al.setdefault(T[f"blk.{li}.attn_q.weight"].tensor_type, li)
for _ai, _a, pa, pb in [(i, l, x, y) for i, l in enumerate(_al.values()) for x, y in (("attn_q", "attn_gate"), ("attn_k", "attn_v"))]:
    if not ACT_Q8:
        break
    _px = "" if _ai == 0 else f"_l{_a}"
    an, bn = f"blk.{_a}.{pa}.weight", f"blk.{_a}.{pb}.weight"
    if bn not in T or T[an].tensor_type != T[bn].tensor_type or tuple(T[an].shape) != tuple(T[bn].shape):
        continue
    fmt = T[an].tensor_type.name.lower(); n = int(T[an].shape[1])
    if fmt not in IQ_FMTS or H // 32 > 1024:
        continue
    save(f"pr{_px}_{pa}_a", raw(an)); save(f"pr{_px}_{pa}_b", raw(bn)); at, bt = ty(raw(an)), ty(raw(bn))
    for tg in (8, 16):
        save(f"pr{_px}_{pa}_x{tg}", rng.standard_normal((tg, H)).astype(np.float32))
        R1, Rt = iq_r(n, H, 1), iq_r(n, H, tg, 2)
        k1 = f"g_mv_{fmt}_k{H}_q8" + (f"_r{R1}" if R1 != 16 else "")
        kt = f"g_mv_{fmt}_k{H}_pair_t{tg}_q8" + (f"_r{Rt}" if Rt != 16 else "")
        s1 = f"[index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {at}, tensor<{tg}x{n}xf32>)"
        cases.append(f"""check.case public @mvpair_{pa}_t{tg}{_px} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({H}) : index
  %acc = check.literal value(0) : i32
  %wa = check.file.read.npy path("pr{_px}_{pa}_a.npy") : {at}
  %wb = check.file.read.npy path("pr{_px}_{pa}_b.npy") : {bt}
  %x = check.file.read.npy path("pr{_px}_{pa}_x{tg}.npy") : tensor<{tg}x{H}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * H}xi8>
  %ya = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %yb = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %ea = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  %eb = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{H}xf32>, tensor<{tg}x{2 * H}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, %wa, %wb, %ya, %yb) : [index, index](index, index, i32, tensor<{tg}x{2 * H}xi8>, {at}, {bt}, tensor<{tg}x{n}xf32>, tensor<{tg}x{n}xf32>)
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %wa, %ea) : {s1}
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, %wb, %eb) : {s1}
  check.expect.close actual(%ya) expected(%ea) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.expect.close actual(%yb) expected(%eb) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
# 3. qk norm + rope on q (live = 0: no KV store)
t = 4; pos = np.array([0, 1, 7, 300])
A0 = next(i for i in range(cfg["layers"]) if i not in set(cfg.get("recurrent_layers", [])))
RD = cfg.get("rope_dims") or D
qn = deq(f"blk.{A0}.attn_q_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
kn = deq(f"blk.{A0}.attn_k_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
q = rng.standard_normal((t, QH, D)).astype(np.float32); k = rng.standard_normal((t, KVH, D)).astype(np.float32); v = rng.standard_normal((t, KVH, D)).astype(np.float32)
def norm(a, w): return a / np.sqrt((a * a).mean(-1, keepdims=True) + eps) * w
def yarn(inv, y=cfg.get("rope_scaling"), rd=RD, theta=cfg["rope_theta"]):
    """(frequencies, cos/sin scale) of llama.cpp's YaRN y (a rope_scaling block; gen_llm.yarn_constants) for a RoPE of
    rd rotated dims and base theta; unchanged without YaRN (y None or not yarn)."""
    if (y or {}).get("type") != "yarn":
        return inv, 1.0
    f, n0 = float(y["factor"]), float(y["orig_ctx"])
    dim = lambda rot: rd * np.log(n0 / (rot * 2 * np.pi)) / (2 * np.log(theta))
    low, high = max(0.0, np.floor(dim(y.get("beta_fast", 32.0)))), min(rd - 1.0, np.ceil(dim(y.get("beta_slow", 1.0))))
    ramp = np.clip((np.arange(len(inv)) - low) / max(0.001, high - low), 0, 1)
    return inv * (1 - (1 - 1 / f) * ramp), y.get("attn_factor", 1.0) * (1 + 0.1 * np.log(f))
def rope(a, RD=RD, theta=cfg["rope_theta"], factors=cfg.get("rope_freq_factors"), y=cfg.get("rope_scaling"), at=None):
    """RoPE of a (tokens x heads x D) at positions `at` (default: the global pos)."""
    inv = theta ** (-np.arange(0, RD // 2) * 2.0 / RD)
    if factors:   # llama3 rope_freqs: each pair's frequency divided by its factor
        inv = inv / np.asarray(factors[:RD // 2], np.float64)
    inv, msc = yarn(inv, y, RD, theta); ang = (pos if at is None else at)[:, None] * inv[None]
    c, s = np.cos(ang)[:, None] * msc, np.sin(ang)[:, None] * msc
    if cfg["rope_type"] == "neox":
        a1, a2 = a[..., :RD // 2], a[..., RD // 2:RD]; return np.concatenate([a1 * c - a2 * s, a2 * c + a1 * s, a[..., RD:]], -1)
    a1, a2 = a[..., 0::2], a[..., 1::2]; o = np.empty_like(a); o[..., 0::2] = a1 * c - a2 * s; o[..., 1::2] = a2 * c + a1 * s; return o
# attention projection biases (cfg "attn_bias", qwen2): g_qk_rope_store adds them to q/k/v before the norm and RoPE
BIAS = cfg.get("attn_bias") or []
BW = {"q": QH * D, "k": KVH * D, "v": KVH * D}
bq, bk, bv = (deq(f"blk.{A0}.attn_{p}.bias").astype(np.float32).reshape(-1, D) if p in BIAS else np.zeros((BW[p] // D, D), np.float32)
              for p in "qkv")
for p, b_ in zip("qkv", (bq, bk, bv)):
    if p in BIAS: save(f"b_{p}", b_.reshape(-1))
B_DECL = "".join(f'  %b{p} = check.file.read.npy path("b_{p}.npy") : tensor<{BW[p]}xf32>\n' for p in BIAS)
B_ARGS = "".join(f", %b{p}" for p in BIAS)
B_TYPES = "".join(f", tensor<{BW[p]}xf32>" for p in BIAS)
qe = QS(cfg) * rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq)
info = np.zeros((t, 4), np.int32); info[:, 1] = pos
for n, a in [("r_q", q.reshape(t, -1)), ("r_k", k.reshape(t, -1)), ("r_v", v.reshape(t, -1)), ("r_qn", qn.astype(np.float32)), ("r_kn", kn.astype(np.float32)), ("r_qe", qe.reshape(t, -1).astype(np.float32)), ("r_info", info), ("r_orig", np.zeros(64, np.int32))]: save(n, a)
cases.append(f"""check.case public @qk_rope {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value(1) : i32
  %ctx = check.literal value(1024) : index
  %pool = check.literal value(1024) : index
  %q = check.file.read.npy path("r_q.npy") : tensor<{t}x{QH * D}xf32>
  %k = check.file.read.npy path("r_k.npy") : tensor<{t}x{KVH * D}xf32>
  %v = check.file.read.npy path("r_v.npy") : tensor<{t}x{KVH * D}xf32>
  %qn = check.file.read.npy path("r_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("r_kn.npy") : tensor<{D}xf32>
  %info = check.file.read.npy path("r_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("r_orig.npy") : tensor<64xi32>
  %qe = check.file.read.npy path("r_qe.npy") : tensor<{t}x{QH * D}xf32>
  %arena = check.generate.fill value(0.0) : tensor<1024xf16>
{B_DECL}{mr_decl(t)}  kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena{MR_ARGS}{B_ARGS}) : [index](index, index, i32, index, index, tensor<{t}x{QH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t}x4xi32>, tensor<64xi32>, tensor<1024xf16>{mr_types(t)}{B_TYPES})
  check.expect.close actual(%q) expected(%qe) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{QH * D}xf32>
  check.return
}}
""")
# 3'. sliding layers with their own rotary dims / base at the same head_dim (gen_llm SWA_ROPE): g_qk_rope_store_swa
RD_SWA, TH_SWA = cfg.get("rope_dims_swa") or RD, cfg.get("rope_theta_swa") or cfg["rope_theta"]
if cfg.get("sliding_layers") and (cfg.get("head_dim_swa") or D) == D and ((RD_SWA, TH_SWA) != (RD, cfg["rope_theta"]) or
        bool(cfg.get("rope_scaling")) and cfg.get("rope_scaling_swa") == "none"):
    qs = rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq, RD_SWA, TH_SWA, None, None)   # no frequency factors, no YaRN
    save("r_qs", qs.reshape(t, -1).astype(np.float32))
    cases.append(cases[-1].replace("@qk_rope {", "@qk_rope_swa {").replace("@g_qk_rope_store[", "@g_qk_rope_store_swa[")
                 .replace('path("r_qe.npy")', 'path("r_qs.npy")'))
# 3a. output head (argmax over the vocabulary) for one selected span of 3 tokens
t = 3
head_name = "output.weight" if "output.weight" in T else "token_embd.weight"
Wh = deq(head_name).astype(np.float64)
_PKG_TEXT = []
_PKG_PROPOSAL_COUNTS = False


def _pkg_llm_text():
    """The generated llm.loom of the package under test (next to the config, or in a build dir beside it), or None."""
    global _PKG_PROPOSAL_COUNTS
    if _PKG_TEXT:
        return _PKG_TEXT[0]
    import glob
    d = os.path.dirname(os.path.abspath(sys.argv[1]))
    cands = [os.path.join(d, g) for g in ("pkg/program/llm.loom", "*/pkg/program/llm.loom")] \
        + [os.path.join(os.path.dirname(d), g) for g in ("pkg/program/llm.loom", "*/pkg/program/llm.loom")]
    text = None
    for c in cands:
        for f in glob.glob(c) if c else []:
            if text is None:   # a split library (split_library.py): the program file and its kernel files
                import split_library
                text = split_library.library_text(os.path.dirname(f), os.path.basename(f))
                service = os.path.join(os.path.dirname(f), "service.loom")
                if os.path.isfile(service):
                    with open(service, encoding="utf-8") as roles:
                        _PKG_PROPOSAL_COUNTS = any(
                            "func.def public @text_publish_epoch_v1(" in line and "%proposal_counts: buffer" in line
                            for line in roles
                        )
    _PKG_TEXT.append(text)
    return text


import re as _re_hp  # noqa: E402
# Heads read as several load-time prepared tensors (gen_llm.HEAD_PIECES: decode.head.verify, draft.propose.head_pieces), from the package's
# llm.loom: (prefix, rows, piece rows, pieces, format, kernel suffix, root)
HEAD_PIECE_SETS = [(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5), m.group(6), m.group(7))
                   for m in _re_hp.finditer(r"// head pieces: (\S+) rows=(\d+) piece=(\d+) n=(\d+) fmt=(\w+) suffix=(\S*) on (%\w+)", _pkg_llm_text() or "")]
VHEAD = next((p for p in HEAD_PIECE_SETS if p[6] == "%weights"), None)   # the verified head is a load-time Q8_0 copy of a BF16 head


def q8_rows_dot(W, xs, rows=8192):
    """Logits of the load-time Q8_0 copy of BF16 rows W (llama.cpp quantize_row_q8_0: d = amax/127 as F16, q = round(x/d))
    with activations xs (S x H), float64, in row blocks (a whole 248320-row head at once would need tens of GB)."""
    out = np.zeros((xs.shape[0], W.shape[0]))
    for a in range(0, W.shape[0], rows):
        g = W[a:a + rows].astype(np.float32).reshape(-1, 32)
        d = np.abs(g).max(-1, keepdims=True) / np.float32(127)
        v = np.divide(g, d, out=np.zeros_like(g), where=d > 0)
        q = np.sign(v) * np.floor(np.abs(v) + 0.5)
        wq = (q * d.astype(np.float16).astype(np.float32)).reshape(-1, W.shape[1]).astype(np.float64)
        out[:, a:a + rows] = xs.astype(np.float64) @ wq.T
    return out


hs = rng.standard_normal((t, H)).astype(np.float32)
HEAD_Q8 = ACT_Q8 and T[head_name].tensor_type.name.lower() in IQ_FMTS
logits = Wh @ (q8_ref(hs[-1:])[0] if HEAD_Q8 else hs[-1]).astype(np.float64)
if VHEAD:   # decode.head.verify: the kernels read g_prep_bf16r_q8_0's copy of the BF16 head with int8 activations
    logits = q8_rows_dot(Wh, q8_ref(hs[-1:]))[0]
VQB = cfg["vocab"] * H // 32 * 34   # bytes of that copy
VQ_PREP = (f"""  %vb = check.literal value({cfg["vocab"] * H // 32}) : index
  %vo = check.literal value(0) : i64
  %wq = check.generate.fill value(0) : tensor<{VQB}xi8>
  kernel.launch @g_prep_bf16r_q8_0[%vb](%vb, %vo, %vo, %vo, %wq, %w) : [index](index, i64, i64, i64, tensor<{VQB}xi8>, {{hwt}})
""")
meta = np.zeros(4 + 9, np.int32); meta[0] = 1; meta[4 + 0] = t; meta[4 + 6] = 1
order = np.argsort(-logits)
for n, a in [("hd_meta", meta), ("hd_h", hs), ("hd_w", raw(head_name)), ("hd_out", np.array([order[0]], np.int32))]:
    save(n, a)
CH = (cfg["vocab"] + 127) // 128
eos = set([cfg["eos_id"]] + cfg.get("extra_eos_ids", []))
print("head test: expected token", order[0], "logit gap to runner-up", float(logits[order[0]] - logits[order[1]]))
hwt = ty(raw(head_name))
cases.append(f"""check.case public @head_argmax {{
  %spans = check.literal value(1) : index
  %t = check.literal value({t}) : index
  %meta = check.file.read.npy path("hd_meta.npy") : tensor<13xi32>
  %h = check.file.read.npy path("hd_h.npy") : tensor<{t}x{H}xf32>
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %expect = check.file.read.npy path("hd_out.npy") : tensor<1xi32>
  %partials = check.generate.fill value(0) : tensor<{CH * 2}xi32>
  %logits = check.generate.fill value(0.0) : tensor<{CH * 128}xf32>
  %out = check.generate.fill value(0) : tensor<1xi32>
""" + (f"""  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x{2 * H}xi8>)
""" + (VQ_PREP.replace("{hwt}", hwt) + f"""  kernel.launch @g_head_mv_q8[%spans](%spans, %t, %meta, %hq, %wq, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{2 * H}xi8>, tensor<{VQB}xi8>, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""" if VHEAD else
      f"""  kernel.launch @g_head_mv_q8[%spans](%spans, %t, %meta, %hq, %w, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{2 * H}xi8>, {hwt}, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""") if HEAD_Q8 or VHEAD else
      f"""  kernel.launch @g_head_mv[%spans](%spans, %t, %meta, %h, %w, %partials, %logits) : [index](index, index, tensor<13xi32>, tensor<{t}x{H}xf32>, {hwt}, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>)""") + f"""
  kernel.launch @g_head_select[%spans](%spans, %meta, %partials, %logits, %out) : [index](index, tensor<13xi32>, tensor<{CH * 2}xi32>, tensor<{CH * 128}xf32>, tensor<1xi32>)
  check.expect.equal actual(%out) expected(%expect) : tensor<1xi32>
  check.return
}}
""")
# 3a''. logits export (loom-skills#736): the flagged selected span's full row lands in `outputs` at the 32768-byte region, bit-exact;
# a selected span without the top_k flag and a flagged span beyond the slots export nothing. (Softcap models: the capped value, close.)
LS, SLOTS = 3, 2
lg = np.random.default_rng(736).standard_normal((LS, CH * 128)).astype(np.float32) * 5   # its own generator: a draw from `rng` would shift every later case's inputs
lg[:, cfg["vocab"]:] = -3.0e38                                       # padded columns, as g_head_mv writes them
lm = np.zeros(4 + 9 * LS, np.int32); lm[0] = LS
lm[4 + 6] = 1; lm[4 + 7] = (1 << 30) | 40                            # span 0: selected, export flag, k = 40
lm[4 + 9 + 6] = 1; lm[4 + 9 + 7] = 40                                # span 1: selected, no flag
lm[4 + 18 + 6] = 1; lm[4 + 18 + 7] = (1 << 30) | 40                  # span 2: flagged but beyond the slots
region = 32768 // 4
exp_out = np.zeros(region + LS * CH * 128, np.float32)
_sc = cfg.get("logit_softcap") or 0.0
if not _sc and os.environ.get("FINAL_SOFTCAP", "0") not in ("", "0"):   # gen_llm.py's (choice sampling.final_softcap)
    _sc = cfg.get("final_softcap") or 0.0
if _sc:
    _ls = cfg.get("logit_scale") or 1.0
    row = np.where(np.arange(CH * 128) < cfg["vocab"], _sc * np.tanh(lg[0] * (_ls / _sc)), lg[0])
elif cfg.get("logit_divisor"):   # granite: the exported row is the logits divided by granite.logit_scale (padded columns stay)
    row = np.where(np.arange(CH * 128) < cfg["vocab"], lg[0] / np.float32(cfg["logit_divisor"]), lg[0])
else:
    row = lg[0]
exp_out[region:region + CH * 128] = row
for n, a in [("lx_meta", lm), ("lx_logits", lg), ("lx_out", exp_out)]:
    save(n, a)
cases.append(f"""check.case public @logits_export {{
  %spans = check.literal value({LS}) : index
  %slots = check.literal value({SLOTS}) : index
  %meta = check.file.read.npy path("lx_meta.npy") : tensor<{lm.size}xi32>
  %logits = check.file.read.npy path("lx_logits.npy") : tensor<{LS}x{CH * 128}xf32>
  %expect = check.file.read.npy path("lx_out.npy") : tensor<{exp_out.size}xf32>
  %out = check.generate.fill value(0.0) : tensor<{exp_out.size}xf32>
  kernel.launch @g_logits_export[%spans](%spans, %slots, %meta, %logits, %out) : [index](index, index, tensor<{lm.size}xi32>, tensor<{LS}x{CH * 128}xf32>, tensor<{exp_out.size}xf32>)
  check.expect.close actual(%out) expected(%expect) atol({"1.0e-3" if _sc or cfg.get("logit_divisor") else "0.0"}) rtol({"1.0e-3" if _sc or cfg.get("logit_divisor") else "0.0"}) nan(different) : tensor<{exp_out.size}xf32>
  check.return
}}
""")
# 3a'. multi-span int8 head: the 4/8/16-span kernels must give every span's logits and argmax partials bit-identical to
# the 1-span kernel (verification rounds like decode); 16 and 12 live spans (a partial span group)
if HEAD_Q8 or VHEAD:   # VHEAD: over the load-time Q8_0 copy (g_prep_bf16r_q8_0) of the BF16 head
    hwq = f"tensor<{VQB}xi8>" if VHEAD else hwt
    for S in (16, 12):
        hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
        for j in range(S):
            hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
        save(f"hdm_meta{S}", hm); save(f"hdm_h{S}", rng.standard_normal((S, H)).astype(np.float32))
        mt, ht = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>"
        def hl(k, tag):
            return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CH * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CH * 128}xf32>\n"
                    f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, {'%wq' if VHEAD else '%w'}, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {hwq}, tensor<{S * CH * 2}xi32>, tensor<{S * CH * 128}xf32>)\n")
        variants = [("g_head_mv_t4_q8", "4"), ("g_head_mv_t8_q8", "8"), ("g_head_mv_t16_q8", "16")]
        cases.append(f"""check.case public @head_spans{S} {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %meta = check.file.read.npy path("hdm_meta{S}.npy") : {mt}
  %h = check.file.read.npy path("hdm_h{S}.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + (VQ_PREP.replace("{hwt}", hwt) if VHEAD else "") + hl("g_head_mv_q8", "1") + "".join(hl(k, tag) for k, tag in variants) + "".join(
            f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CH * 128}xf32>\n"
            f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CH * 2}xi32>\n" for _, tag in variants) + "  check.return\n}\n")
# 3b. attention chain: [q/gate split] -> qk norm + rope + paged KV store -> split-K attention -> combine (gate)
t, ctx = 4, 64
pos = np.arange(t)
gate_kind = cfg.get("attn_gate", False)
q = rng.standard_normal((t, QH, D)).astype(np.float32); k = rng.standard_normal((t, KVH, D)).astype(np.float32)
v = rng.standard_normal((t, KVH, D)).astype(np.float32); gate = rng.standard_normal((t, QH, D)).astype(np.float32)
qr = QS(cfg) * rope(norm(q + bq, qn) if cfg["qk_norm"] else q + bq); kr = rope(norm(k + bk, kn) if cfg["qk_norm"] else k + bk)
# the paged KV cache holds F16 K and V: with large biases (k up to |130|) their rounding moves the output past atol
kr, vs = (a.astype(np.float16).astype(np.float32) for a in (kr, v + bv))
att = np.zeros((t, QH, D))
sinks = deq(f"blk.{A0}.attn_sinks.weight") if cfg.get("attn_sinks") else np.zeros(QH, np.float32)
for hh in range(QH):
    kv = hh // (QH // KVH); sc = qr[:, hh] @ kr[:, kv].T / np.sqrt(D); sc[np.triu_indices(t, 1)] = -1e30
    if cfg.get("attn_sinks"):
        mx = np.maximum(sc.max(-1, keepdims=True), sinks[hh]); pr = np.exp(sc - mx); pr /= pr.sum(-1, keepdims=True) + np.exp(sinks[hh] - mx)
    else:
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    att[:, hh] = pr @ vs[:, kv]
gh = rng.standard_normal((t, QH)).astype(np.float32)   # per-head gate logits (attn_gate "per_head")
if gate_kind == "per_head":
    gate = np.repeat(gh[:, :, None], D, 2)
if gate_kind:
    att = att * gate_act(gate)
blocks = (ctx + 15) // 16
orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)  # record: map origin 40; identity page map
info = np.zeros((t, 4), np.int32); info[:, 1] = pos; info[:, 2] = 1
S = 64
for n, a in [("a_q", q.reshape(t, -1)), ("a_k", k.reshape(t, -1)), ("a_v", v.reshape(t, -1)), ("a_g", gate.reshape(t, -1)),
             ("a_qg", np.stack([q, gate], 2).reshape(t, -1)), ("a_gh", gh), ("a_qkv", np.concatenate([q, k, v], 1).reshape(t, -1)), ("a_info", info), ("a_orig", orig), ("a_sinks", sinks.astype(np.float32)), ("a_o", att.reshape(t, -1).astype(np.float32))]:
    save(n, a)
QD = QH * D
split_text = ""
if gate_kind == "fused_q":
    split_text = f"""  %qg = check.file.read.npy path("a_qg.npy") : tensor<{t}x{2 * QD}xf32>
  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %g) : [index](index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>)
"""
if gate_kind == "per_head":   # g_gate_heads broadcasts each head's logit over its D dims
    split_text += f"""  %gh = check.file.read.npy path("a_gh.npy") : tensor<{t}x{QH}xf32>
  kernel.launch @g_gate_heads[%t](%t, %gh, %g) : [index](index, tensor<{t}x{QH}xf32>, tensor<{t}x{QD}xf32>)
"""
QKV = cfg.get("attn_qkv", False)
if QKV:   # one fused [q | k | v] projection row per token: g_split_qkv fills q, k and v
    split_text += f"""  %qkv = check.file.read.npy path("a_qkv.npy") : tensor<{t}x{QD + 2 * KVH * D}xf32>
  kernel.launch @g_split_qkv[%t](%t, %qkv, %q, %k, %v) : [index](index, tensor<{t}x{QD + 2 * KVH * D}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>)
"""
cases.append(f"""check.case public @attention_chain {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value(1) : i32
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = {"check.generate.fill value(0.0)" if gate_kind == "fused_q" or QKV else 'check.file.read.npy path("a_q.npy")'} : tensor<{t}x{QD}xf32>
  %g = {"check.generate.fill value(0.0)" if gate_kind in ("fused_q", "per_head") else 'check.file.read.npy path("a_g.npy")'} : tensor<{t}x{QD}xf32>
  %k = {"check.generate.fill value(0.0)" if QKV else 'check.file.read.npy path("a_k.npy")'} : tensor<{t}x{KVH * D}xf32>
  %v = {"check.generate.fill value(0.0)" if QKV else 'check.file.read.npy path("a_v.npy")'} : tensor<{t}x{KVH * D}xf32>
  %qn = check.file.read.npy path("r_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("r_kn.npy") : tensor<{D}xf32>
  %info = check.file.read.npy path("a_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("a_orig.npy") : tensor<{10 + blocks}xi32>
  %eo = check.file.read.npy path("a_o.npy") : tensor<{t}x{QD}xf32>
  %sinks = check.file.read.npy path("a_sinks.npy") : tensor<{QH}xf32>
  %arena = check.generate.fill value(0.0) : tensor<{2 * ctx * KVH * D}xf16>
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
{split_text}{B_DECL}{mr_decl(t)}  kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena{MR_ARGS}{B_ARGS}) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{t}x{KVH * D}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, tensor<{2 * ctx * KVH * D}xf16>{mr_types(t)}{B_TYPES})
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, tensor<{2 * ctx * KVH * D}xf16>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, {"%sinks" if cfg.get("attn_sinks") else "%g" if gate_kind else "%q"}, %o) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {f"tensor<{QH}xf32>" if cfg.get("attn_sinks") else f"tensor<{t}x{QD}xf32>"}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
""")
if gate_kind == "fused_q" and os.environ.get("ROPE_QG") == "1":   # choice prefill.attn.rope_qg: the fused q|gate RoPE kernel replaces g_split_qgate + g_qk_rope_store
    _c = cases[-1].replace("@attention_chain", "@attention_chain_qg", 1)
    _c = _c.replace(f"  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %g) : [index](index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>)\n", "", 1)
    _c = _c.replace("kernel.launch @g_qk_rope_store[%t](%t, %layer, %rope, %ctx, %pool, %q, ", "kernel.launch @g_qk_rope_store_qg[%t](%t, %layer, %rope, %ctx, %pool, %qg, %q, %g, ", 1)
    _c = _c.replace(f": [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>,",
                    f": [index](index, index, i32, index, index, tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>,", 1)
    assert "@g_qk_rope_store_qg[" in _c and "@g_split_qgate" not in _c and f"tensor<{t}x{2 * QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x{KVH * D}xf32>" in _c
    cases.append(_c)
# 3b'. the same chain on a KV pool of more than 2^20 positions whose pages sit at the top of it (the SDK sizes the pool from --memory_bytes;
# the kernels' `llm.pool` range is 16..2147483584): K and V written by g_qk_rope_store and read by g_attention_split at byte offsets past 2^31,
# against the same numpy reference. A package whose KV per position is too large for a 2^31-element arena has no such case.
# Every chain case gets one (the plain `@attention_chain`, and a kit with one chain per head dim, e.g. gemma4's `@attention_chain_d<D>`, which
# also appends cases after its chains): found by name, its KV width read from its own arena.
import re as _re
for _c0 in [c for c in cases if _re.match(r"\s*check\.case public @attention_chain(?:_d\d+)? \{", c)]:
    _kd = int(_re.search(r"%arena = check\.generate\.fill value\(0\.0\) : tensor<(\d+)xf16>", _c0)[1]) // (2 * ctx)   # K and V elements of one position
    _big = max(1048576 + 4096, -(-1_300_000_000 // (2 * _kd)))
    _big = -(-_big // 64) * 64
    if 2 * _big * _kd >= 2**31:
        continue
    _ob = orig.copy(); _ob[10:] = _big // 16 - blocks + np.arange(blocks)   # physical pages: the last `blocks` pages of the pool
    save(f"a_orig_big{_big}", _ob)
    _c = _c0.replace("@attention_chain", "@attention_bigpool", 1).replace(f"%pool = check.literal value({ctx})", f"%pool = check.literal value({_big})")
    _c = _re.sub(r'path\("a_orig\d*\.npy"\)', f'path("a_orig_big{_big}.npy")', _c).replace(f"tensor<{2 * ctx * _kd}xf16>", f"tensor<{2 * _big * _kd}xf16>")
    assert _c != _c0 and f"{2 * _big * _kd}xf16" in _c and f"a_orig_big{_big}.npy" in _c
    cases.append(_c)
    print(f"attention_bigpool: pool {_big} positions ({2 * _big * _kd * 2 / 2**30:.1f} GiB arena), pages {_big // 16 - blocks}..{_big // 16 - 1}")
# 3c. prefill attention on a span that CONTINUES stored KV: history positions [0, p0) are written
# by g_qk_rope_store, then a span at p0 (t tokens, the last `pad` rows not live) runs the prefill
# path (g_attention_flash2 on the listed 16-token tiles + the listed split/combine fallback for the
# rest) and, separately, the decode path (g_attention_split + combine). Both vs numpy, on a
# sliding and a non-sliding layer with that layer's real norms and sinks.
# The decode half's tolerance matches the flash half's atol: scalar.expf<afn> carries ~1e-3 relative error, which sits at the old 1.5e-3
# for a small output element (Flint pc_part_2 after a new case shifted the random stream: 1.62e-3 against 1.61e-3 allowed).
# vision.non_causal (gen_flash2.py): the flash kernels take %vis (the last position each token sees). Ordinary cases get it
# from g_token_vis on text-only inputs (vis = position: the causal references hold); prefill_cont_case(span=(a, b)) marks
# new tokens a..b-1 as one image's rows (8-word media records) and checks flash2 against the non-causal reference.
NC = bool((cfg.get("vision") or {}).get("non_causal"))
def prefill_cont_case(li, p0, t, pad, tag, qscale=1.0, span=None):
    sl = 1 if li in set(cfg.get("sliding_layers", [])) else 0
    rp = 0 if li in set(cfg.get("nope_layers", [])) else 1
    W = cfg.get("sliding_window") or 0
    qn_ = (deq(f"blk.{li}.attn_q_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)) * np.float32(qscale)
    kn_ = deq(f"blk.{li}.attn_k_norm.weight") if cfg["qk_norm"] else np.ones(D, np.float32)
    snk = deq(f"blk.{li}.attn_sinks.weight").astype(np.float32) if cfg.get("attn_sinks") else np.zeros(QH, np.float32)
    n = p0 + t; ctx = ((n + 15) // 16) * 16 + 64; blocks = ctx // 16
    allpos = np.arange(n)
    qa = (rng.standard_normal((n, QH, D)) * (1.0 if cfg["qk_norm"] else qscale)).astype(np.float32); ka = rng.standard_normal((n, KVH, D)).astype(np.float32)
    va = rng.standard_normal((n, KVH, D)).astype(np.float32)
    qr_ = norm(qa, qn_) if cfg["qk_norm"] else qa; kr_ = norm(ka, kn_) if cfg["qk_norm"] else ka
    if rp: qr_, kr_ = rope(qr_, at=allpos), rope(kr_, at=allpos)
    qr_ = QS(cfg) * qr_   # the kernel scales the stored queries whether or not it rotates
    kf = kr_.astype(np.float16).astype(np.float64); vf = va.astype(np.float16).astype(np.float64)
    live = np.ones(t, bool); live[t - pad:] = False
    def attend(limit):
        out = np.zeros((t, QH, D))
        for i in range(t):
            if not live[i]: continue
            p = p0 + i; lo = max(0, p - (W - 1)) if (sl and W) else 0; hi = limit(i, p)
            for hh in range(QH):
                kv = hh // (QH // KVH)
                sc = kf[lo:hi + 1, kv] @ qr_[p, hh].astype(np.float64) / np.sqrt(D)
                mx = max(sc.max(), snk[hh]) if cfg.get("attn_sinks") else sc.max()
                pr = np.exp(sc - mx); den = pr.sum() + (np.exp(snk[hh] - mx) if cfg.get("attn_sinks") else 0.0)
                out[i, hh] = (pr @ vf[lo:hi + 1, kv]) / den
        return out
    att = attend(lambda i, p: p)
    att_nc = attend(lambda i, p: p0 + span[1] - 1 if span[0] <= i < span[1] else p) if span else att
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    hinfo = np.zeros((p0, 4), np.int32); hinfo[:, 1] = allpos[:p0]; hinfo[:, 2] = 1
    sinfo = np.zeros((t, 4), np.int32); sinfo[:, 1] = allpos[p0:]; sinfo[:, 2] = live
    att_f = np.where(flash_covered(sinfo)[:, None, None], att_nc, 0.0)   # flash2 and its partial kernel write the listed tiles only
    if NC:   # the media records g_token_vis reads: word 1 (feature byte offset) nonzero on the span's rows; metadata word 2 = mixed
        vids = np.zeros((t, 8), np.int32); vids[:, 0] = 1
        if span: vids[span[0]:span[1], 1] = 4096
        save(f"{tag}_vids", vids.reshape(-1)); save(f"{tag}_vmeta", np.array([0, 0, 1 if span else 0, 0], np.int32))
    for nn, a in [("hq", qa[:p0].reshape(p0, -1)), ("hk", ka[:p0].reshape(p0, -1)), ("hv", va[:p0].reshape(p0, -1)), ("hinfo", hinfo),
                  ("sq", qa[p0:].reshape(t, -1)), ("sk", ka[p0:].reshape(t, -1)), ("sv", va[p0:].reshape(t, -1)), ("sinfo", sinfo),
                  ("orig", orig), ("qn", qn_.astype(np.float32)), ("kn", kn_.astype(np.float32)), ("sinks", snk), ("o", att.reshape(t, -1).astype(np.float32)), ("of", att_f.reshape(t, -1).astype(np.float32)),
                  # a used KV pool: positions this sequence never wrote hold another sequence's keys and values
                  ("arena", (rng.standard_normal(2 * ctx * KVH * D) * 4).astype(np.float16))]:
        save(f"{tag}_{nn}", a)
    print(f"{tag}: layer {li} sliding={sl} rope={rp} p0={p0} t={t} pad={pad} |o| max {np.abs(att).max():.4f} mean {np.abs(att).mean():.5f}")
    QD = QH * D; KD = KVH * D; AR = f"tensor<{2 * ctx * KD}xf16>"; OT = f"tensor<{t}x{QD}xf32>"
    S = 64; S16 = 16
    VIS = (f'  %vids = check.file.read.npy path("{tag}_vids.npy") : tensor<{t * 8}xi32>\n  %vmeta = check.file.read.npy path("{tag}_vmeta.npy") : tensor<4xi32>\n'
           f"  %vis = check.generate.fill value(0) : tensor<{t}xi32>\n"
           f"  kernel.launch @g_token_vis[%st](%st, %vids, %vmeta, %sinfo, %vis) : [index](index, tensor<{t * 8}xi32>, tensor<4xi32>, tensor<{t}x4xi32>, tensor<{t}xi32>)\n") if NC else ""
    gt = f"tensor<{QH}xf32>" if cfg.get("attn_sinks") else OT
    # a gated model's flash2 and combine kernels scale the output by the gate: pass a saturated one so the numpy reference (ungated) holds
    # (the query used to stand in for it, which scaled every element by sigmoid(q): LFM3-1.7B pc_gqa, expected -0.038 vs -0.027)
    gate_fill = "1.0" if cfg.get("attn_gate_act") == "softplus" else "40.0"   # sigmoid(40) = 1.0 in f32; softplus gates hold the value
    gv = "%sinks" if cfg.get("attn_sinks") else "%pcgate" if cfg.get("attn_gate") else "%sq"
    # projection biases (if the model has them) are zero here: g_qk_rope_store's bias add is checked by @qk_rope
    ZB_DECL = "".join(f"  %zb{p} = check.generate.fill value(0.0) : tensor<{BW[p]}xf32>\n" for p in BIAS)
    ZB_ARGS = "".join(f", %zb{p}" for p in BIAS)
    def st(tt, pre):
        mr = (f"  %{pre}mr_meta = check.file.read.npy path(\"mr_meta.npy\") : tensor<16xi32>\n  %{pre}mr_ids = check.generate.fill value(0) : tensor<{tt * 8}xi32>\n" if MR else "")
        mra = f", %{pre}mr_meta, %{pre}mr_ids" if MR else ""
        return (mr + f"  kernel.launch @g_qk_rope_store[%{pre}t](%{pre}t, %layer, %rope, %ctx, %pool, %{pre}q, %{pre}k, %{pre}v, %qn, %kn, %{pre}info, %orig, %arena{mra}{ZB_ARGS}) : "
                f"[index](index, index, i32, index, index, tensor<{tt}x{QD}xf32>, tensor<{tt}x{KD}xf32>, tensor<{tt}x{KD}xf32>, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{tt}x4xi32>, tensor<{10 + blocks}xi32>, {AR}{mr_types(tt)}{B_TYPES})\n")
    cases.append(f"""check.case public @{tag} {{
  %ht = check.literal value({p0}) : index
  %st = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %rope = check.literal value({rp}) : i32
  %sliding = check.literal value({sl}) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %hq = check.file.read.npy path("{tag}_hq.npy") : tensor<{p0}x{QD}xf32>
  %hk = check.file.read.npy path("{tag}_hk.npy") : tensor<{p0}x{KD}xf32>
  %hv = check.file.read.npy path("{tag}_hv.npy") : tensor<{p0}x{KD}xf32>
  %hinfo = check.file.read.npy path("{tag}_hinfo.npy") : tensor<{p0}x4xi32>
  %sq = check.file.read.npy path("{tag}_sq.npy") : {OT}
  %sk = check.file.read.npy path("{tag}_sk.npy") : tensor<{t}x{KD}xf32>
  %sv = check.file.read.npy path("{tag}_sv.npy") : tensor<{t}x{KD}xf32>
  %sinfo = check.file.read.npy path("{tag}_sinfo.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("{tag}_orig.npy") : tensor<{10 + blocks}xi32>
  %qn = check.file.read.npy path("{tag}_qn.npy") : tensor<{D}xf32>
  %kn = check.file.read.npy path("{tag}_kn.npy") : tensor<{D}xf32>
  %sinks = check.file.read.npy path("{tag}_sinks.npy") : tensor<{QH}xf32>
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
  %eof = check.file.read.npy path("{tag}_of.npy") : {OT}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o_pre = check.generate.fill value(0.0) : {OT}
{f"  %pcgate = check.generate.fill value({gate_fill}) : {OT}" + chr(10) if cfg.get("attn_gate") and not cfg.get("attn_sinks") else ""}  %o_dec = check.generate.fill value(0.0) : {OT}
{ZB_DECL}{st(p0, "h")}{st(t, "s")}{list_launch("%st", t, "%sinfo")}{VIS}  kernel.launch @g_attention_flash2[%st](%st, %layer, %sliding, %ctx, %pool, %sq, {gv}, %sinfo, %tiles, %orig, %arena, %o_pre{", %vis" if NC else ""}) : [index](index, index, i32, index, index, {OT}, {gt}, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{10 + blocks}xi32>, {AR}, {OT}{f", tensor<{t}xi32>" if NC else ""})
  kernel.launch @g_attention_split[%st](%st, %layer, %sliding, %ctx, %pool, %sq, %sinfo, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, {OT}, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, {AR}, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%st](%st, %sliding, %sinfo, %pacc, %pml, {gv}, %o_dec) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {gt}, {OT})
  check.expect.close actual(%o_dec) expected(%eo) atol(2.5e-3) rtol(3.0e-3) nan(different) : {OT}
  check.expect.close actual(%o_pre) expected(%eof) atol(2.5e-3) rtol(1.0e-2) nan(different) : {OT}
  check.return
}}
""")
# gen_llm.gqa_split: head_dim 128 packages (drafting ones too, but the segment path) decode past attn_rules.ATTN_GQA_FROM visible keys with the K/V-once kernel body;
# no other case here reaches 4096 keys, so this span (4296 keys, decode path vs numpy) is its only coverage
_draft = cfg.get("draft") or json.loads(os.environ.get("LLM_DRAFT") or "null") or {}
from gen_gdn import single_form  # noqa: E402  the recurrence form gen_llm.py built (one form for MTP drafting)
single_form(_draft.get("kind"))
_seg = bool(_draft.get("kind") and D in (64, 128) and KVH <= 2)   # gen_llm.seg_tokens(): drafting builds with few KV heads take the segment path
_gqa = attn_rules.gqa(bool(_draft.get("kind")), _seg, D) and attn_rules.paged(attn_rules.UNROLL) and attn_rules.butterfly(attn_rules.UNROLL)
if _gqa and D in (64, 128) and os.environ.get("PREFILL_CONT", "1") != "0":
    prefill_cont_case(A0, attn_rules.ATTN_GQA_FROM + 200, 16, 0, "pc_gqa")
if cfg.get("attn_sinks") and os.environ.get("PREFILL_CONT", "1") != "0":
    _sl = cfg.get("sliding_layers") or []
    _ns = [i for i in range(cfg["layers"]) if i not in set(_sl) and i not in set(cfg.get("recurrent_layers", []))]
    _p0 = max(300, (cfg.get("sliding_window") or 0) + 100)
    for _li in ([_sl[0]] if _sl else []) + _ns[:1]:
        prefill_cont_case(_li, _p0, 48, 0, f"pc_full_{_li}")     # 3 uniform tiles: flash2 only
        prefill_cont_case(_li, _p0, 48, 7, f"pc_part_{_li}")     # last tile partly padding: listed fallback
        prefill_cont_case(_li, _p0, 48, 0, f"pc_small_{_li}", 0.1)  # small scores: the sink dominates the softmax
        prefill_cont_case(_li, 64, 64, 60, f"pc_reuse_{_li}")    # a reused 64-token prefix, 4 new tokens in a 64-row epoch
if NC:   # positions 40..103 (partial tile, 3 whole tiles, partial tile); image rows at 50..89: their keys run past their tiles
    _sl = cfg.get("sliding_layers") or []
    _gl = [i for i in range(cfg["layers"]) if i not in set(_sl) and i not in set(cfg.get("recurrent_layers", []))]
    for _li in ([_sl[0]] if _sl else []) + _gl[:1]:
        prefill_cont_case(_li, 40, 64, 0, f"pc_noncausal_{_li}", span=(10, 50))
# 3d. long-context decode over verification spans (gen_llm.py seg_attention: drafting builds, head_dim 64/128, at
# most 2 KV heads): one decode epoch of three sequences, KV written straight into a paged pool (each row its own
# pages). Row 0's 8-token span crosses SEG_MIN (the first tokens stay on g_attention_split, then a span, then tokens
# past the span length one at a time), row 1 is one span at a position that is not block-aligned (partial first and
# last blocks), row 2 a single token. g_attention_split then g_attention_combine; every token vs numpy (causal, per row).
def seg_case(li):
    G_ = QH // KVH; SEG_MIN = int(os.environ.get("SEG_MIN", "8192"))   # gen_llm.py's
    TS = min(cfg["draft"]["depth"] + 1, 65536 // (G_ * 4 * (D + 32)))
    rows = [(0, SEG_MIN - 3, 8), (1, SEG_MIN + 37, TS), (2, SEG_MIN + 100, 1)]   # (row, first position, tokens)
    ctx = ((max(p + n for _, p, n in rows) + 15) // 16) * 16 + 32; blocks = ctx // 16; R = len(rows); pool = R * ctx
    info, toks = [], []
    for r, p0, n in rows:
        for i in range(n):
            info.append([r, p0 + i, 1, 0]); toks.append((r, p0 + i))
    info = np.array(info, np.int32); t = len(toks)
    kv = (rng.standard_normal((R, ctx, 2, KVH, D)) * 0.5).astype(np.float16)   # [row, position, K/V, head, dim]
    # each query points at the key one position AFTER its own (scaled up): a key leaking past a token's causal end
    # dominates its output, and an off-by-one or a span-shared range shows at once
    q = rng.standard_normal((t, QH, D)).astype(np.float32)
    for i, (r, p) in enumerate(toks):
        q[i] += 3 * kv[r, p + 1, 0].astype(np.float32)[np.arange(QH) // G_]
    orig = np.zeros(10 * R + R * blocks, np.int32)
    arena = np.zeros((2, pool, KVH, D), np.float16)
    for r in range(R):
        orig[r * 10 + 8] = (10 * R + r * blocks) * 4
        orig[10 * R + r * blocks:10 * R + (r + 1) * blocks] = np.arange(blocks) + r * blocks
        arena[0, r * ctx:(r + 1) * ctx] = kv[r, :, 0]; arena[1, r * ctx:(r + 1) * ctx] = kv[r, :, 1]
    att = np.zeros((t, QH, D))
    for i, (r, p) in enumerate(toks):
        for hh in range(QH):
            k_, v_ = kv[r, :p + 1, 0, hh // G_].astype(np.float64), kv[r, :p + 1, 1, hh // G_].astype(np.float64)
            sc = k_ @ q[i, hh].astype(np.float64) / np.sqrt(D); pr = np.exp(sc - sc.max())
            att[i, hh] = pr @ v_ / pr.sum()
    tag = f"seg_batch_{li}"
    for nn, a in [("q", q.reshape(t, -1)), ("info", info), ("orig", orig), ("arena", arena.reshape(-1)), ("o", att.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{nn}", a)
    print(f"{tag}: {t} tokens in {R} rows (span {TS}), positions {SEG_MIN - 3}..{SEG_MIN + 100}")
    QD, S = QH * D, 64
    OT, IT, RT, AR = f"tensor<{t}x{QD}xf32>", f"tensor<{t}x4xi32>", f"tensor<{len(orig)}xi32>", f"tensor<{2 * pool * KVH * D}xf16>"
    PA, PM = f"tensor<{t * QH * S * D}xf32>", f"tensor<{t * QH * S * 2}xf32>"
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : {OT}
  %info = check.file.read.npy path("{tag}_info.npy") : {IT}
  %orig = check.file.read.npy path("{tag}_orig.npy") : {RT}
  %arena = check.file.read.npy path("{tag}_arena.npy") : {AR}
  %eo = check.file.read.npy path("{tag}_o.npy") : {OT}
  %pacc = check.generate.fill value(0.0) : {PA}
  %pml = check.generate.fill value(0.0) : {PM}
  %o = check.generate.fill value(0.0) : {OT}
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, {OT}, {IT}, {RT}, {AR}, {PA}, {PM})
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, %q, %o) : [index](index, i32, {IT}, {PA}, {PM}, {OT}, {OT})
  check.expect.close actual(%o) expected(%eo) atol(1.5e-3) rtol(3.0e-3) nan(different) : {OT}
  check.return
}}
""")
# the drafting settings: the config's (a package's llm_config.json) or build.py's LLM_DRAFT (a pre-build cfg.json)
cfg.setdefault("draft", json.loads(os.environ.get("LLM_DRAFT") or "null"))
if cfg.get("draft") and not cfg.get("attn_gate") and not cfg.get("attn_sinks"):   # combine's gate input: none here
    seg_case([i for i in range(cfg["layers"]) if i not in set(cfg.get("sliding_layers") or []) | set(cfg.get("recurrent_layers", []))][0])
# 4. gated delta-net chain on one 5-token span at position 3 that continues the reader slot
if cfg.get("recurrent_layers"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_gdn import gdn_geometry
    G = gdn_geometry(cfg); HK, HV, DK, DV, K, C, VD = (G[k] for k in ("HK", "HV", "DK", "DV", "K", "C", "VD"))
    li = cfg["recurrent_layers"][0]; b = f"blk.{li}."
    conv_w = deq(b + "ssm_conv1d.weight").reshape(C, K).astype(np.float32)
    a_log = deq(b + "ssm_a").astype(np.float32); dt = deq(b + "ssm_dt.bias").astype(np.float32); nw = deq(b + "ssm_norm.weight").astype(np.float32)
    t, p0 = 40, 3   # over 32 tokens: the recurrence stores its outputs in 32-step batches
    qkv = rng.standard_normal((t, C)).astype(np.float32); hist0 = rng.standard_normal((K - 1, C)).astype(np.float32)
    S0 = (0.1 * rng.standard_normal((HV, DV, DK))).astype(np.float32)  # [head][b][a]
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    z = rng.standard_normal((t, VD)).astype(np.float32)
    full = np.concatenate([hist0, qkv], 0)
    conv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(t)])
    silu = conv / (1 + np.exp(-conv)); hist1 = full[-(K - 1):]
    qs, ks, vs = silu[:, :HK * DK].reshape(t, HK, DK), silu[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), silu[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK)
    S = S0.astype(np.float64).copy(); raw_o = np.zeros((t, HV, DV))
    for i in range(t):
        for h in range(HV):
            kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
            g = np.log1p(np.exp(alpha[i, h] + dt[h])) * a_log[h]
            St = S[h] * np.exp(g)                      # [b][a]
            d = (vs[i, h] - St @ k) / (1 + np.exp(-beta[i, h]))
            St = St + np.outer(d, k); S[h] = St; raw_o[i, h] = St @ q
    o = raw_o / np.sqrt((raw_o ** 2).mean(-1, keepdims=True) + eps) * nw * (z.reshape(t, HV, DV) / (1 + np.exp(-z.reshape(t, HV, DV))))
    LB, SB = G["layer_bytes"], G["state_bytes"]
    arena = np.zeros(2 * LB // 4, np.float32)
    arena[:SB // 4] = S0.reshape(-1); arena[SB // 4:SB // 4 + (K - 1) * C] = hist0.reshape(-1)
    expect = arena.copy(); expect[LB // 4:LB // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    expect[LB // 4 + SB // 4:LB // 4 + SB // 4 + (K - 1) * C] = hist1.reshape(-1)
    meta = np.zeros(4 + 9, np.int32); meta[0] = 1; meta[4 + 0] = t; meta[4 + 1] = p0; meta[4 + 3] = 0; meta[4 + 4] = 0
    origins = np.zeros(5, np.int64); origins[0] = 0; origins[1] = LB; origins[3] = p0
    info = np.zeros((t, 4), np.int32); info[:, 1] = p0 + np.arange(t); info[:, 2] = 1
    for n, a in [("g_meta", meta), ("g_orig", origins.view(np.int32)), ("g_info", info), ("g_arena", arena), ("g_expect", expect),
                 ("g_qkv", qkv), ("g_conv_w", conv_w.reshape(-1)), ("g_silu", silu.astype(np.float32)), ("g_inv", inv.astype(np.float32)),
                 ("g_alpha", alpha), ("g_beta", beta), ("g_a", a_log), ("g_dt", dt), ("g_nw", nw), ("g_z", z),
                 ("g_raw", raw_o.reshape(t, VD).astype(np.float32)), ("g_o", o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * LB // 4}xf32>"
    cases.append(f"""check.case public @gdn_chain {{
  %t = check.literal value({t}) : index
  %spans = check.literal value(1) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("g_meta.npy") : tensor<13xi32>
  %orig = check.file.read.npy path("g_orig.npy") : tensor<10xi32>
  %info = check.file.read.npy path("g_info.npy") : tensor<{t}x4xi32>
  %arena = check.file.read.npy path("g_arena.npy") : {AT}
  %expect = check.file.read.npy path("g_expect.npy") : {AT}
  %qkv = check.file.read.npy path("g_qkv.npy") : tensor<{t}x{C}xf32>
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %esilu = check.file.read.npy path("g_silu.npy") : tensor<{t}x{C}xf32>
  %einv = check.file.read.npy path("g_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("g_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("g_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %nw = check.file.read.npy path("g_nw.npy") : tensor<{DV}xf32>
  %z = check.file.read.npy path("g_z.npy") : tensor<{t}x{VD}xf32>
  %eraw = check.file.read.npy path("g_raw.npy") : tensor<{t}x{VD}xf32>
  %eo = check.file.read.npy path("g_o.npy") : tensor<{t}x{VD}xf32>
  %silu = check.generate.fill value(0.0) : tensor<{t}x{C}xf32>
  %inv = check.generate.fill value(0.0) : tensor<{t}x{2 * HK}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena, %qkv, %w, %silu) : [index](index, index, index, tensor<13xi32>, tensor<{t}x4xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>, tensor<{C * K}xf32>, tensor<{t}x{C}xf32>)
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena, %qkv) : [index](index, index, index, tensor<13xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>)
  kernel.launch @g_gdn_qk_norm[%t](%t, %silu, %inv) : [index](index, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>)
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena, %silu, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, tensor<13xi32>, tensor<10xi32>, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>)
  kernel.launch @g_gdn_norm_gate[%t](%t, %info, %raw, %nw, %z, %o) : [index](index, tensor<{t}x4xi32>, tensor<{t}x{VD}xf32>, tensor<{DV}xf32>, tensor<{t}x{VD}xf32>, tensor<{t}x{VD}xf32>)
  check.expect.close actual(%silu) expected(%esilu) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{C}xf32>
  check.expect.close actual(%inv) expected(%einv) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{t}x{2 * HK}xf32>
  check.expect.close actual(%raw) expected(%eraw) atol(1.0e-4) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%o) expected(%eo) atol(1.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
# 4b. g_gdn_recurrence alone on one launch of two spans: a fresh 37-token span (position 0) and a 5-token span that
# continues its reader slot, plus a 70-token span that runs in the prefill-form kernel (odd lengths: partial output batches; each span's own reader/writer slots).
if cfg.get("recurrent_layers"):
    from gen_gdn import chunk_mode as _cm, chunk11_mode as _cm11
    _c11 = _cm11(gdn_geometry(cfg))
    _chunk = bool(_cm(gdn_geometry(cfg))) or bool(_c11)   # chunked prefill kernel: spans of 64+ tokens are its (case gdn_chunk_spans), so this case keeps every span under 64
    spans_ = [(37, 0, False), (63 if _chunk else 70, 0, False), (5, 10, True)]; t = sum(L for L, _, _ in spans_); ns = len(spans_)
    x = rng.standard_normal((t, C)).astype(np.float32)
    qs, ks, vs = x[:, :HK * DK].reshape(t, HK, DK), x[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), x[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs.astype(np.float64) ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks.astype(np.float64) ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK).astype(np.float32)
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    arena = np.zeros(2 * ns * LB // 4, np.float32); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    origins = np.zeros((ns, 5), np.int64); raw_o = np.zeros((t, HV, DV)); first = 0; finals = []
    for si, (L, p0, cont) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0]; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]
        S = np.zeros((HV, DV, DK))
        if cont:
            S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32)
            arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); S = S0.astype(np.float64)
        for i in range(first, first + L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ k) / (1 + np.exp(-float(beta[i, h])))
                S[h] = St + np.outer(d, k); raw_o[i, h] = S[h] @ q
        finals.append((wr, S)); first += L
    expect = arena.copy()
    for wr, S in finals:
        expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    for n, a in [("gr_meta", meta), ("gr_orig", origins.reshape(-1).view(np.int32)), ("gr_arena", arena), ("gr_expect", expect),
                 ("gr_x", x), ("gr_inv", inv), ("gr_alpha", alpha), ("gr_beta", beta), ("gr_raw", raw_o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * ns * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"
    from gen_gdn import gdn_geometry as _gg, recurrence_pf as _rpf
    PF_LAUNCH = f'\n  kernel.launch @g_gdn_recurrence_pf[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>)' if _rpf(_gg(cfg)) else ""
    cases.append(f"""check.case public @gdn_recurrence_spans {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("gr_meta.npy") : {MT}
  %orig = check.file.read.npy path("gr_orig.npy") : {OT}
  %arena = check.file.read.npy path("gr_arena.npy") : {AT}
  %expect = check.file.read.npy path("gr_expect.npy") : {AT}
  %x = check.file.read.npy path("gr_x.npy") : tensor<{t}x{C}xf32>
  %inv = check.file.read.npy path("gr_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("gr_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gr_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %eraw = check.file.read.npy path("gr_raw.npy") : tensor<{t}x{VD}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>){PF_LAUNCH}
  check.expect.close actual(%raw) expected(%eraw) atol(1.0e-4) rtol(2.0e-3) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
def _pend_fix(arena, nslots):
    """decode.spec.gdn_fold_defer: test slots at the layer stride LB hold layer 0 only; its pending fold lives at the slot + pend_base
    (gen_gdn.gdn_geometry): the arena is extended to hold every slot's block and the blocks are zero (no pending fold)."""
    Gp = gdn_geometry(cfg)
    if not Gp.get("pend_stride"):
        return arena
    from gen_gdn import FOLD_W as _fw, PEND_HEAD as _ph
    block = (_ph + _fw * (HK * DK + VD + HV) * 4) // 4
    need = ((nslots - 1) * LB + Gp["pend_base"]) // 4 + block
    arena = np.concatenate([arena, np.zeros(max(0, need - arena.size), arena.dtype)])
    for sl in range(nslots):
        b = (sl * LB + Gp["pend_base"]) // 4
        arena[b:b + block] = 0
    return arena


# 4d. decode.spec.gdn_fold (gen_gdn.fold_kernels): a drafted verification of three speculative spans (4 tokens at a fork: reader !=
# writer, accepted 2; 4 tokens accepted 4; 3 tokens accepted 1), once with the fold path (g_gdn_conv_bank, g_gdn_recurrence_rec, then
# g_gdn_fold + g_gdn_fold_hist on the committed packet) and once with the replay path it replaces (verification, then conv + commit +
# q/k norms + recurrence over the accepted inputs). The verification outputs and the published state + conv history must be EQUAL
# (bit-exact); the replay's state is also checked against numpy so neither path is trivially unchanged.
from gen_gdn import fold_enabled as _fold_on  # noqa: E402
if cfg.get("recurrent_layers") and cfg.get("draft") and _fold_on(gdn_geometry(cfg)):
    spans_ = [(4, 10, 2, True), (4, 20, 4, False), (3, 30, 1, False)]   # (length, start, accepted, at the fork: reader != writer)
    t = sum(L for L, _, _, _ in spans_); ns = len(spans_)
    qkv = rng.standard_normal((t, C)).astype(np.float32)
    alpha = rng.standard_normal((t, HV)).astype(np.float32); beta = rng.standard_normal((t, HV)).astype(np.float32)
    arena = _pend_fix(np.zeros(2 * ns * LB // 4, np.float32), 2 * ns); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    comm = np.zeros(4 + 9 * ns, np.int32); comm[0] = ns
    origins = np.zeros((ns, 5), np.int64); info = np.zeros((t, 4), np.int32); info2 = np.zeros((t, 4), np.int32)
    expect = None; first = 0; finals = []
    for si, (L, p0, acc, fork) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0] if fork else [rd, rd, 0, 0, 0]
        src = rd
        S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32); h0 = rng.standard_normal((K - 1, C)).astype(np.float32)
        arena[src // 4:src // 4 + SB // 4] = S0.reshape(-1); arena[src // 4 + SB // 4:src // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
        meta[4 + 9 * si:4 + 9 * si + 9] = [L, p0, 0, si, first, 0, 4, 0, 0]
        comm[4 + 9 * si:4 + 9 * si + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]
        info[first:first + L] = [[0, p0 + i, 1, si] for i in range(L)]
        info2[first:first + L] = [[0, p0 + i, 1 if i < acc else 0, si] for i in range(L)]
        full = np.concatenate([h0, qkv[first:first + acc]], 0).astype(np.float64)
        cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(acc)]); sv = cv / (1 + np.exp(-cv))
        qs_, ks_, vs_ = sv[:, :HK * DK].reshape(acc, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(acc, HK, DK), sv[:, 2 * HK * DK:].reshape(acc, HV, DV)
        ks_ = ks_ / np.sqrt((ks_ ** 2).sum(-1, keepdims=True) + eps)
        S = S0.astype(np.float64)
        for i in range(acc):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                d = (vs_[i, h] - St @ ks_[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                S[h] = St + np.outer(d, ks_[i, kh])
        finals.append((wr if fork else rd, S, full[-(K - 1):]))
        first += L
    expect = arena.copy()
    for w_, S, h1 in finals:
        expect[w_ // 4:w_ // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
        expect[w_ // 4 + SB // 4:w_ // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
    for n, a in [("gf_meta", meta), ("gf_comm", comm), ("gf_orig", origins.reshape(-1).view(np.int32)), ("gf_info", info), ("gf_info2", info2),
                 ("gf_arena", arena), ("gf_expect", expect), ("gf_qkv", qkv), ("gf_alpha", alpha), ("gf_beta", beta)]:
        save(n, a)
    from gen_gdn import FOLD_W as _FW
    AT = f"tensor<{arena.size}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"; IT = f"tensor<{t}x4xi32>"
    XT, ST, VT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>"
    BX, BK, BD = (f"tensor<{ns * _FW}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}"
    cases.append(f"""check.case public @gdn_fold_vs_replay {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %meta = check.file.read.npy path("gf_meta.npy") : {MT}
  %comm = check.file.read.npy path("gf_comm.npy") : {MT}
  %orig = check.file.read.npy path("gf_orig.npy") : {OT}
  %info = check.file.read.npy path("gf_info.npy") : {IT}
  %info2 = check.file.read.npy path("gf_info2.npy") : {IT}
  %arena1 = check.file.read.npy path("gf_arena.npy") : {AT}
  %arena2 = check.file.read.npy path("gf_arena.npy") : {AT}
  %expect = check.file.read.npy path("gf_expect.npy") : {AT}
  %qkv = check.file.read.npy path("gf_qkv.npy") : {XT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("gf_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gf_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %s1 = check.generate.fill value(0.0) : {XT}
  %i1 = check.generate.fill value(0.0) : {ST}
  %r1 = check.generate.fill value(0.0) : {VT}
  %bx = check.generate.fill value(0.0) : {BX}
  %bk = check.generate.fill value(0.0) : {BK}
  %bd = check.generate.fill value(0.0) : {BD}
  %s2 = check.generate.fill value(0.0) : {XT}
  %i2 = check.generate.fill value(0.0) : {ST}
  %r2 = check.generate.fill value(0.0) : {VT}
  %s3 = check.generate.fill value(0.0) : {XT}
  %i3 = check.generate.fill value(0.0) : {ST}
  %r3 = check.generate.fill value(0.0) : {VT}
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, %meta, %info, %orig, %arena1, %qkv, %w, %s1, %bx, %bk) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s1, %i1) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1, %bd) : {REC}, {BD})
  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bk, %bd) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bx) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena2, %qkv, %w, %s2) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s2, %i2) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %comm, %info2, %orig, %arena2, %qkv, %w, %s3) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %comm, %orig, %arena2, %qkv) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s3, %i3) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %comm, %orig, %arena2, %s3, %i3, %alpha, %beta, %a, %dt, %r3) : {REC})
  check.expect.equal actual(%r1) expected(%r2) : {VT}
  check.expect.equal actual(%arena1) expected(%arena2) : {AT}
  check.expect.close actual(%arena2) expected(%expect) atol(1.0e-4) rtol(1.0e-3) nan(different) : {AT}
  check.return
}}
""")
# 4e. decode.spec.gdn_fold_defer (gen_gdn.defer_kernels): two drafted verifications of three speculative spans in a row (the first at a
# fork: reader != writer), once with the eager fold (g_gdn_fold after each acceptance; g_gdn_pend + g_gdn_pend_clear also run so the
# pending blocks hold the same bytes) and once deferred (g_gdn_pend only; the second verification's recurrence applies the first's
# pending fold, a publishing epoch's g_gdn_flush + g_gdn_pend_clear the second's). The second verification's outputs and the final
# arena must be EQUAL (bit-exact); the deferred outputs are also checked against numpy (the first round's accepted steps in the state).
from gen_gdn import defer_enabled as _defer_on  # noqa: E402
if cfg.get("recurrent_layers") and cfg.get("draft") and _defer_on(gdn_geometry(cfg)):
    Gd = gdn_geometry(cfg); LBd = Gd["layer_bytes"]   # test slots at the layer stride (layer 0 only); each one's pending block at pend_base
    from gen_gdn import FOLD_W as _FW, PEND_HEAD as _PH
    AW = ((2 * len([0, 1, 2])) * LBd + Gd["pend_base"] + _PH + _FW * (HK * DK + VD + HV) * 4 + 255) // 256 * 64   # f32 words of the arena
    r1 = [(4, 10, 2, True), (4, 20, 4, False), (3, 30, 1, False)]   # (length, start, accepted, at the fork)
    r2 = [(4, 3), (3, 1), (4, 4)]                                      # (length, accepted) of the second verification
    ns = len(r1); t = sum(L for L, _, _, _ in r1); assert t == sum(L for L, _ in r2)
    qkv1 = rng.standard_normal((t, C)).astype(np.float32); qkv2 = rng.standard_normal((t, C)).astype(np.float32)
    al1, be1, al2, be2 = (rng.standard_normal((t, HV)).astype(np.float32) for _ in range(4))
    # + a fourth row that forks from the first row's writer slot at its retained position (the final publishing epoch: two spans read
    # that slot, g_gdn_flush applies its pending fold once) and publishes to a slot of its own
    assert ns == 3; arena = np.zeros(AW, np.float32); origins = np.zeros((ns + 1, 5), np.int64)
    mk = lambda: np.zeros(4 + 9 * ns, np.int32)
    m1, c1, m2, c2, m2p = mk(), mk(), mk(), mk(), mk()
    m3 = np.zeros(4 + 9 * (ns + 1), np.int32)
    for m in (m1, c1, m2, c2, m2p):
        m[0] = ns
    m3[0] = ns + 1
    i1 = np.zeros((t, 4), np.int32); i2 = np.zeros((t, 4), np.int32)
    raw2 = np.zeros((t, HV, DV)); f1 = f2 = 0
    for si, ((L1, p0, a1, fork), (L2, a2)) in enumerate(zip(r1, r2)):
        rd, wr = 2 * si * LBd, (2 * si + 1) * LBd
        origins[si] = [rd, wr, 0, p0, 0] if fork else [rd, rd, 0, 0, 0]
        S0 = (0.3 * rng.standard_normal((HV, DV, DK))).astype(np.float32); h0 = rng.standard_normal((K - 1, C)).astype(np.float32)
        arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
        p1 = p0 + a1
        m1[4 + 9 * si:4 + 9 * si + 9] = [L1, p0, 0, si, f1, 0, 4, 0, 0]; c1[4 + 9 * si:4 + 9 * si + 9] = [a1, p0, 0, si, f1, 0, 0, 0, 0]
        m2[4 + 9 * si:4 + 9 * si + 9] = [L2, p1, 0, si, f2, 0, 4, 0, 0]; c2[4 + 9 * si:4 + 9 * si + 9] = [a2, p1, 0, si, f2, 0, 0, 0, 0]
        m2p[4 + 9 * si:4 + 9 * si + 9] = [1, p1, 0, si, 0, 0, 0, 0, 0]; m3[4 + 9 * si:4 + 9 * si + 9] = [1, p1 + a2, 0, si, 0, 0, 0, 0, 0]
        i1[f1:f1 + L1] = [[0, p0 + i, 1, si] for i in range(L1)]; i2[f2:f2 + L2] = [[0, p1 + i, 1, si] for i in range(L2)]
        # numpy: the second verification's outputs from the state after the first one's accepted steps
        full = np.concatenate([h0, qkv1[f1:f1 + a1], qkv2[f2:f2 + L2]], 0).astype(np.float64)
        rows = [(qkv1, al1, be1, f1 + i) for i in range(a1)] + [(qkv2, al2, be2, f2 + i) for i in range(L2)]
        S = S0.astype(np.float64)
        for n, (_, al, be, ti) in enumerate(rows):
            cv = (full[n:n + K] * conv_w.T).sum(0); sv = cv / (1 + np.exp(-cv))
            qs_, ks_, vs_ = sv[:HK * DK].reshape(HK, DK), sv[HK * DK:2 * HK * DK].reshape(HK, DK), sv[2 * HK * DK:].reshape(HV, DV)
            qs_ = qs_ / np.sqrt((qs_ ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks_ = ks_ / np.sqrt((ks_ ** 2).sum(-1, keepdims=True) + eps)
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(al[ti, h]) + dt[h])) * a_log[h])
                d = (vs_[h] - St @ ks_[kh]) / (1 + np.exp(-float(be[ti, h])))
                S[h] = St + np.outer(d, ks_[kh])
                if n >= a1:
                    raw2[ti, h] = S[h] @ qs_[kh]
        f1 += L1; f2 += L2
    w0, pr = origins[0][1], r1[0][1] + r1[0][2] + r2[0][1]
    origins[ns] = [w0, 2 * ns * LBd, 0, pr, 0]; m3[4 + 9 * ns:4 + 9 * ns + 9] = [1, pr, 0, ns, 0, 0, 0, 0, 0]
    for n, a in [("gd_m1", m1), ("gd_c1", c1), ("gd_m2", m2), ("gd_c2", c2), ("gd_m2p", m2p), ("gd_m3", m3), ("gd_orig", origins.reshape(-1).view(np.int32)),
                 ("gd_i1", i1), ("gd_i2", i2), ("gd_arena", arena), ("gd_q1", qkv1), ("gd_q2", qkv2), ("gd_al1", al1), ("gd_be1", be1),
                 ("gd_al2", al2), ("gd_be2", be2), ("gd_raw2", raw2.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    from gen_gdn import FOLD_W as _FW
    AT = f"tensor<{AW}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * (ns + 1)}xi32>"; IT = f"tensor<{t}x4xi32>"
    M3 = f"tensor<{4 + 9 * (ns + 1)}xi32>"
    XT, ST, VT, HT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>", f"tensor<{t}x{HV}xf32>"
    BX, BK, BD = (f"tensor<{ns * _FW}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, {HT}, {HT}, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}, {BD})"
    TWO = "[index, index](index, index"

    def rnd(ar, m, c, inf, q, al, be, tag, eager, clear_m):
        s = f"""  %s{tag} = check.generate.fill value(0.0) : {XT}
  %i{tag} = check.generate.fill value(0.0) : {ST}
  %r{tag} = check.generate.fill value(0.0) : {VT}
  %bx{tag} = check.generate.fill value(0.0) : {BX}
  %bk{tag} = check.generate.fill value(0.0) : {BK}
  %bd{tag} = check.generate.fill value(0.0) : {BD}
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, {m}, {inf}, %orig, {ar}, {q}, %w, %s{tag}, %bx{tag}, %bk{tag}) : [index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, {m}, %orig, {ar}, {q}) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  kernel.launch @g_gdn_qk_norm[%t](%t, %s{tag}, %i{tag}) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, {m}, %orig, {ar}, %s{tag}, %i{tag}, {al}, {be}, %a, %dt, %r{tag}, %bd{tag}) : {REC}
"""
        if eager:
            s += f"  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bk{tag}, %bd{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})\n"
        s += f"""  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bx{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_pend[%spans, %layers](%t, %spans, {m}, {c}, %orig, {ar}, %bk{tag}, %bd{tag}) : {TWO}, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
"""
        if eager:
            cs, ct = ("%spans3", M3) if clear_m == "%m3" else ("%spans", MT)
            s += f"  kernel.launch @g_gdn_pend_clear[{cs}, %layers](%t, {cs}, {clear_m}, %orig, {ar}) : {TWO}, {ct}, {OT}, {AT})\n"
        return s
    fin = lambda ar: (f"  kernel.launch @g_gdn_flush[%spans3, %layers](%t, %spans3, %m3, %orig, {ar}) : {TWO}, {M3}, {OT}, {AT})\n"
                      f"  kernel.launch @g_gdn_pend_clear[%spans3, %layers](%t, %spans3, %m3, %orig, {ar}) : {TWO}, {M3}, {OT}, {AT})\n")
    cases.append(f"""check.case public @gdn_fold_defer {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %spans3 = check.literal value({ns + 1}) : index
{"".join(f'  %{n} = check.file.read.npy path("gd_{n}.npy") : {MT}{chr(10)}' for n in ("m1", "c1", "m2", "c2", "m2p"))}  %m3 = check.file.read.npy path("gd_m3.npy") : {M3}
  %orig = check.file.read.npy path("gd_orig.npy") : {OT}
  %i1 = check.file.read.npy path("gd_i1.npy") : {IT}
  %i2 = check.file.read.npy path("gd_i2.npy") : {IT}
  %ae = check.file.read.npy path("gd_arena.npy") : {AT}
  %ad = check.file.read.npy path("gd_arena.npy") : {AT}
  %q1 = check.file.read.npy path("gd_q1.npy") : {XT}
  %q2 = check.file.read.npy path("gd_q2.npy") : {XT}
{"".join(f'  %{n} = check.file.read.npy path("gd_{n}.npy") : {HT}{chr(10)}' for n in ("al1", "be1", "al2", "be2"))}  %eraw2 = check.file.read.npy path("gd_raw2.npy") : {VT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
{rnd("%ae", "%m1", "%c1", "%i1", "%q1", "%al1", "%be1", "e1", True, "%m2p")}{rnd("%ae", "%m2", "%c2", "%i2", "%q2", "%al2", "%be2", "e2", True, "%m3")}{fin("%ae")}{rnd("%ad", "%m1", "%c1", "%i1", "%q1", "%al1", "%be1", "d1", False, None)}{rnd("%ad", "%m2", "%c2", "%i2", "%q2", "%al2", "%be2", "d2", False, None)}{fin("%ad")}  check.expect.equal actual(%rd2) expected(%re2) : {VT}
  check.expect.equal actual(%ad) expected(%ae) : {AT}
  check.expect.close actual(%rd2) expected(%eraw2) atol(1.0e-4) rtol(2.0e-3) nan(different) : {VT}
  check.return
}}
""")
# 4c. g_gdn_chunk_rdna4 (gfx12 chunked prefill, gen_gdn_chunk.py) alone on three spans of 64+ tokens: a fresh 130-token span (two full chunks and a
# 2-token tail), a 64-token span that continues a stored state (one full chunk) and a fresh 97-token span; f16 WMMA products with f32 state, so the
# tolerances are those of f16 operands (about 1e-3 of the largest value), not of the f32 sequential kernel.
def _chunk_case(cname, pre, spans_, kerns, seed=None):
    rng_ = rng if seed is None else np.random.default_rng(seed)
    t = sum(L for L, _, _ in spans_); ns = len(spans_)
    x = rng_.standard_normal((t, C)).astype(np.float32)
    qs, ks, vs = x[:, :HK * DK].reshape(t, HK, DK), x[:, HK * DK:2 * HK * DK].reshape(t, HK, DK), x[:, 2 * HK * DK:].reshape(t, HV, DV)
    qinv = 1 / np.sqrt((qs.astype(np.float64) ** 2).sum(-1) + eps); kinv = 1 / np.sqrt((ks.astype(np.float64) ** 2).sum(-1) + eps)
    inv = np.stack([qinv, kinv], -1).reshape(t, 2 * HK).astype(np.float32)
    alpha = rng_.standard_normal((t, HV)).astype(np.float32); beta = rng_.standard_normal((t, HV)).astype(np.float32)
    arena = np.zeros(2 * ns * LB // 4, np.float32); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    origins = np.zeros((ns, 5), np.int64); raw_o = np.zeros((t, HV, DV)); first = 0; finals = []
    for si, (L, p0, cont) in enumerate(spans_):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0]; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]
        S = np.zeros((HV, DV, DK))
        if cont:
            S0 = (0.3 * rng_.standard_normal((HV, DV, DK))).astype(np.float32)
            arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); S = S0.astype(np.float64)
        for i in range(first, first + L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK); q = qs[i, kh] * qinv[i, kh] / np.sqrt(DK); k = ks[i, kh] * kinv[i, kh]
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ k) / (1 + np.exp(-float(beta[i, h])))
                S[h] = St + np.outer(d, k); raw_o[i, h] = S[h] @ q
        finals.append((wr, S)); first += L
    expect = arena.copy()
    for wr, S in finals:
        expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
    for n, a in [(f"{pre}_meta", meta), (f"{pre}_orig", origins.reshape(-1).view(np.int32)), (f"{pre}_arena", arena), (f"{pre}_expect", expect),
                 (f"{pre}_x", x), (f"{pre}_inv", inv), (f"{pre}_alpha", alpha), (f"{pre}_beta", beta), (f"{pre}_raw", raw_o.reshape(t, VD).astype(np.float32))]:
        save(n, a)
    AT = f"tensor<{2 * ns * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"
    _scale = float(np.abs(raw_o).max()); _sscale = float(max(np.abs(S).max() for _, S in finals))
    cases.append(f"""check.case public @{cname} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("{pre}_meta.npy") : {MT}
  %orig = check.file.read.npy path("{pre}_orig.npy") : {OT}
  %arena = check.file.read.npy path("{pre}_arena.npy") : {AT}
  %expect = check.file.read.npy path("{pre}_expect.npy") : {AT}
  %x = check.file.read.npy path("{pre}_x.npy") : tensor<{t}x{C}xf32>
  %inv = check.file.read.npy path("{pre}_inv.npy") : tensor<{t}x{2 * HK}xf32>
  %alpha = check.file.read.npy path("{pre}_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("{pre}_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %eraw = check.file.read.npy path("{pre}_raw.npy") : tensor<{t}x{VD}xf32>
  %raw = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
{"".join(f"  kernel.launch @{k}[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %inv, %alpha, %beta, %a, %dt, %raw) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{t}x{2 * HK}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, tensor<{t}x{VD}xf32>){chr(10)}" for k in kerns)}  check.expect.close actual(%raw) expected(%eraw) atol({3e-3 * _scale:.3e}) rtol(1.0e-2) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
if cfg.get("recurrent_layers") and _chunk:
    # the launch of the long spans: gfx11 g_gdn_chunk (its gfx12 twin g_gdn_chunk_rdna4 on gfx12), the pf kernel in "pf" mode, else the gfx12 kernel
    _ck = {"group": "g_gdn_chunk", "pf": "g_gdn_recurrence_pf"}.get(_c11, "g_gdn_chunk_rdna4")
    from gen_gdn import chunk11_fuse as _cf11, chunk11_gate as _cg11, fused11_mode as _f11m, skip_long_whole as _slwm
    _fz, _gt, _f11 = _cf11(gdn_geometry(cfg)), _cg11(gdn_geometry(cfg)), _f11m(gdn_geometry(cfg))
    _slw = bool((_fz or _f11) and _slwm(gdn_geometry(cfg)))   # g_gdn_qk_norm_s (skips the long spans) in the chain
    if _f11:   # the fused pair takes the long spans (case gdn_chunkf_serve): conv skips them, the norm-gate is g_gdn_norm_gate_s
        _fz = _gt = True
    if not (_fz or _gt):   # the fused chunk kernel reads the raw projection / writes the gated output (case gdn_chunkf_serve)
        _chunk_case("gdn_chunk_spans", "gc", [(130, 0, False), (64, 10, True), (97, 0, False)], [_ck])
    if _c11 and not (_fz or _gt):
        # gdn_chunk_mixed: the serving shape of a prompt epoch beside decode/verify spans: both kernels of the split launched on one packet,
        # each span (fresh 130, continuing 5, continuing 64, continuing 1, fresh 97, continuing 63) must be run by exactly one of them
        _chunk_case("gdn_chunk_mixed", "gm", [(130, 0, False), (5, 10, True), (64, 10, True), (1, 7, True), (97, 0, False), (63, 3, True)],
                    ["g_gdn_recurrence", _ck], seed=51)
# 4c'. hybrid.gdn.chunk11_fuse: the whole GDN chain of a serving-shaped epoch as the program runs it (g_gdn_conv and g_gdn_qk_norm for the spans
# under 64, g_gdn_recurrence, g_gdn_chunk with its own conv + norms on the raw projection, the history commit, g_gdn_norm_gate) against float64:
# spans fresh 130, continuing 5, continuing 64, continuing 1, fresh 97, continuing 63 (continuing spans start from a stored state AND conv history).
if cfg.get("recurrent_layers") and _chunk and _c11 == "group" and (_fz or _gt):
    _sp = [(130, 0, False), (5, 10, True), (64, 10, True), (1, 7, True), (97, 0, False), (63, 3, True)]
    r = np.random.default_rng(53)
    t = sum(L for L, _, _ in _sp); ns = len(_sp)
    x = (1.5 * r.standard_normal((t, C))).astype(np.float32)
    alpha = r.standard_normal((t, HV)).astype(np.float32); beta = r.standard_normal((t, HV)).astype(np.float32)
    z = r.standard_normal((t, VD)).astype(np.float32)
    arena = np.zeros(2 * ns * LB // 4, np.float32); meta = np.zeros(4 + 9 * ns, np.int32); meta[0] = ns
    origins = np.zeros((ns, 5), np.int64); raw_o = np.zeros((t, HV, DV)); finals = []; info = np.zeros((t, 4), np.int32); first = 0
    for si, (L, p0, cont) in enumerate(_sp):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0]; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]
        info[first:first + L] = np.stack([np.full(L, si), p0 + np.arange(L), np.ones(L), np.full(L, si)], -1)
        S = np.zeros((HV, DV, DK)); hist = np.zeros((K - 1, C))
        if cont:
            S0 = (0.3 * r.standard_normal((HV, DV, DK))).astype(np.float32); h0 = r.standard_normal((K - 1, C)).astype(np.float32)
            arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
            S = S0.astype(np.float64); hist = h0.astype(np.float64)
        full = np.concatenate([hist, x[first:first + L].astype(np.float64)], 0)
        cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(L)]); sv = cv / (1 + np.exp(-cv))
        qs, ks, vs = sv[:, :HK * DK].reshape(L, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(L, HK, DK), sv[:, 2 * HK * DK:].reshape(L, HV, DV)
        qs = qs / np.sqrt((qs ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks = ks / np.sqrt((ks ** 2).sum(-1, keepdims=True) + eps)
        for i in range(L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ ks[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                S[h] = St + np.outer(d, ks[i, kh]); raw_o[first + i, h] = S[h] @ qs[i, kh]
        finals.append((wr, S, full[-(K - 1):])); first += L
    zz = z.reshape(t, HV, DV).astype(np.float64)
    o = raw_o / np.sqrt((raw_o ** 2).mean(-1, keepdims=True) + eps) * nw * (zz / (1 + np.exp(-zz)))
    expect = arena.copy()
    for wr, S, h1 in finals:
        expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
        expect[wr // 4 + SB // 4:wr // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
    for n, a in [("meta", meta), ("orig", origins.reshape(-1).view(np.int32)), ("info", info), ("arena", arena), ("expect", expect), ("x", x),
                 ("alpha", alpha), ("beta", beta), ("z", z), ("o", o.reshape(t, VD).astype(np.float32))]:
        save(f"gcf_{n}", a)
    AT = f"tensor<{2 * ns * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ns}xi32>"; OT = f"tensor<{10 * ns}xi32>"; XT = f"tensor<{t}x{C}xf32>"
    IT = f"tensor<{t}x{2 * HK}xf32>"; HT = f"tensor<{t}x{HV}xf32>"; VT = f"tensor<{t}x{VD}xf32>"
    _oscale = float(np.abs(o).max()); _sscale = float(max(np.abs(S).max() for _, S, _ in finals))
    _rec = f"(%t, %spans, %layer, %meta, %orig, %arena, @X@, %inv, %alpha, %beta, %a, %dt, %raw@W@) : [index](index, index, index, {MT}, {OT}, {AT}, {XT}, {IT}, {HT}, {HT}, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}@WT@)"
    _F11_LAUNCH = ""
    if _f11:   # g_gdn_fa + g_gdn_fb in g_gdn_chunk's place (the launch line below is dropped)
        from gen_gdn_fused import nslots_bytes as _nsb11
        _WT11 = f"tensor<{((t + 31) // 32 + ns + 1) * _nsb11(gdn_geometry(cfg)) // 4}xf32>"
        _F11_LAUNCH = (f"%work = check.generate.fill value(0.0) : {_WT11}\n"
                       f"  kernel.launch @g_gdn_fa[%t, %spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %w, %alpha, %beta, %a, %dt, %work) : [index, index](index, index, index, {MT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {HT}, {HT}, tensor<{HV}xf32>, tensor<{HV}xf32>, {_WT11})\n"
                       f"  kernel.launch @g_gdn_fb[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %work, %nw, %z, %o) : [index](index, index, index, {MT}, {OT}, {AT}, {XT}, {_WT11}, tensor<{DV}xf32>, {VT}, {VT})\n  //")
    cases.append(f"""check.case public @gdn_chunkf_serve {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ns}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("gcf_meta.npy") : {MT}
  %orig = check.file.read.npy path("gcf_orig.npy") : {OT}
  %info = check.file.read.npy path("gcf_info.npy") : tensor<{t}x4xi32>
  %arena = check.file.read.npy path("gcf_arena.npy") : {AT}
  %expect = check.file.read.npy path("gcf_expect.npy") : {AT}
  %x = check.file.read.npy path("gcf_x.npy") : {XT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("gcf_alpha.npy") : {HT}
  %beta = check.file.read.npy path("gcf_beta.npy") : {HT}
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %nw = check.file.read.npy path("g_nw.npy") : tensor<{DV}xf32>
  %z = check.file.read.npy path("gcf_z.npy") : {VT}
  %eo = check.file.read.npy path("gcf_o.npy") : {VT}
  %silu = check.generate.fill value(0.0) : {XT}
  %inv = check.generate.fill value(0.0) : {IT}
  %raw = check.generate.fill value(0.0) : {VT}
  %o = check.generate.fill value(0.0) : {VT}
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena, %x, %w, %silu) : [index](index, index, index, {MT}, tensor<{t}x4xi32>, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT})
  {f"kernel.launch @g_gdn_qk_norm_s[%t](%t, %spans, %meta, %info, %silu, %inv) : [index](index, index, {MT}, tensor<{t}x4xi32>, {XT}, {IT})" if _slw else f"kernel.launch @g_gdn_qk_norm[%t](%t, %silu, %inv) : [index](index, {XT}, {IT})"}
  kernel.launch @g_gdn_recurrence[%spans]{_rec.replace("@X@", "%silu").replace("@W@", "").replace("@WT@", "")}
  {_F11_LAUNCH if _f11 else ""}kernel.launch @g_gdn_chunk[%spans]{_rec.replace("@X@", "%x" if _fz else "%silu").replace("@W@", (", %w" if _fz else "") + (", %nw, %z, %o" if _gt else "")).replace("@WT@", (f", tensor<{C * K}xf32>" if _fz else "") + (f", tensor<{DV}xf32>, {VT}, {VT}" if _gt else ""))}
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x) : [index](index, index, index, {MT}, {OT}, {AT}, {XT})
  {f"kernel.launch @g_gdn_norm_gate_s[%t](%t, %spans, %meta, %info, %raw, %nw, %z, %o) : [index](index, index, {MT}, tensor<{t}x4xi32>, {VT}, tensor<{DV}xf32>, {VT}, {VT})" if _gt else f"kernel.launch @g_gdn_norm_gate[%t](%t, %info, %raw, %nw, %z, %o) : [index](index, tensor<{t}x4xi32>, {VT}, tensor<{DV}xf32>, {VT}, {VT})"}
  check.expect.close actual(%o) expected(%eo) atol({1e-2 * _oscale:.3e}) rtol(2.0e-2) nan(different) : {VT}
  check.expect.close actual(%arena) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
    if _f11:   # the fused pair replaced the g_gdn_chunk launch
        cases[-1] = "\n".join(l for l in cases[-1].split("\n") if not l.startswith("  //kernel.launch @g_gdn_chunk"))
    if _gt and not _f11 and 'export("g_gdn_chunk_o16")' in (_pkg_llm_text() or ""):
        # gen_llm GDN_O16: the same chain with the F16 producers of GEMM epochs (g_gdn_chunk_o16, g_gdn_norm_gate_s_o16 + unit row scales);
        # the norm-gate gets an info whose last row is padding (zero f16 row, scale 0); the other kernels keep the live info
        _i2 = info.copy(); _i2[-1, 2] = 0
        _o16 = o.reshape(t, VD).copy(); _o16[-1] = 0
        _so = np.ones((t, 2), np.float32); _so[-1] = 0
        for n, a in [("info2", _i2), ("o16", _o16.astype(np.float16)), ("so", _so)]:
            save(f"gcf_{n}", a)
        c = cases[-1].replace("@gdn_chunkf_serve {", "@gdn_chunkf_serve_o16 {", 1)
        HV16 = f"tensor<{t}x{VD}xf16>"
        c = c.replace(f'  %eo = check.file.read.npy path("gcf_o.npy") : {VT}\n',
                      f'  %eo = check.file.read.npy path("gcf_o16.npy") : {HV16}\n  %info2 = check.file.read.npy path("gcf_info2.npy") : tensor<{t}x4xi32>\n'
                      f'  %eso = check.file.read.npy path("gcf_so.npy") : tensor<{t}x2xf32>\n  %so = check.generate.fill value(7.0) : tensor<{t}x2xf32>\n', 1)
        c = c.replace(f"  %o = check.generate.fill value(0.0) : {VT}\n", f"  %o = check.generate.fill value(7.0) : {HV16}\n", 1)
        lines = c.split("\n")
        for i, l in enumerate(lines):
            if "kernel.launch @g_gdn_chunk[" in l:
                lines[i] = l.replace("@g_gdn_chunk[", "@g_gdn_chunk_o16[", 1).replace(f", {VT}, {VT})", f", {VT}, {HV16})")
            elif "kernel.launch @g_gdn_norm_gate_s[" in l:
                lines[i] = (f"  kernel.launch @g_gdn_norm_gate_s_o16[%t](%t, %spans, %meta, %info2, %raw, %nw, %z, %o, %so) : [index](index, index, {MT}, "
                            f"tensor<{t}x4xi32>, {VT}, tensor<{DV}xf32>, {VT}, {HV16}, tensor<{t}x2xf32>)")
            elif l.startswith("  check.expect.close actual(%o) "):
                lines[i] = (l.replace(f": {VT}", f": {HV16}") + f"\n  check.expect.close actual(%so) expected(%eso) atol(0.0) rtol(0.0) nan(different) : tensor<{t}x2xf32>")
        cases.append("\n".join(lines))
# 4d. g_gdn_fa_rdna4 + g_gdn_fb_rdna4 (gfx12 fused prefill, gen_gdn_fused.py) against float64 (conv, norms, recurrence, norm-gate of the whole
# chain; f16-operand tolerances as gdn_chunk_spans). gdn_fused_spans: four prompt spans packed back to back (fresh 130, continuing 64, fresh 97,
# continuing 2: the history commit shifts the stored rows). gdn_fused_serve: the serving shape of a mixed epoch: 8 span packets of which 6 are
# live (the 2 stale ones must be ignored), 1- and 3-token decode / verify spans beside prompt spans, rows packed in another order than the
# packets with gaps and padding rows (the workspace slots must not collide for any packing order).
from gen_gdn import fused_mode as _fm
if cfg.get("recurrent_layers") and _fm(gdn_geometry(cfg)):
    from gen_gdn_fused import nslots_bytes as _nsb

    def _gdn_fused_case(name, spans_, firsts, t, ncfg, stale, r):
        """spans_: (length, start, continuing) per live packet; firsts: each one's first row; t rows (gaps and padding are zero rows);
        ncfg span packets, live ones first, then `stale` (length, start, first) packets past the header count."""
        ns = len(spans_)
        x = (1.5 * r.standard_normal((t, C))).astype(np.float32)
        alpha = r.standard_normal((t, HV)).astype(np.float32); beta = r.standard_normal((t, HV)).astype(np.float32)
        z = r.standard_normal((t, VD)).astype(np.float32)
        arena = (0.1 * r.standard_normal(2 * ncfg * LB // 4)).astype(np.float32); meta = np.zeros(4 + 9 * ncfg, np.int32); meta[0] = ns
        origins = np.zeros((ncfg, 5), np.int64); raw_o = np.zeros((t, HV, DV)); finals = []; live = np.zeros(t, bool)
        for si in range(ncfg):
            origins[si] = [2 * si * LB, (2 * si + 1) * LB, 0, 0, 0]
        for k, (L, p0, f0) in enumerate(stale):
            si = ns + k; origins[si, 3] = p0; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]
        for si, ((L, p0, cont), first) in enumerate(zip(spans_, firsts)):
            rd, wr = 2 * si * LB, (2 * si + 1) * LB
            origins[si, 3] = p0; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, first]; live[first:first + L] = True
            S = np.zeros((HV, DV, DK)); hist = np.zeros((K - 1, C))
            if cont:
                S0 = (0.3 * r.standard_normal((HV, DV, DK))).astype(np.float32); h0 = r.standard_normal((K - 1, C)).astype(np.float32)
                arena[rd // 4:rd // 4 + SB // 4] = S0.reshape(-1); arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C] = h0.reshape(-1)
                S = S0.astype(np.float64); hist = h0.astype(np.float64)
            full = np.concatenate([hist, x[first:first + L].astype(np.float64)], 0)
            cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(L)]); sv = cv / (1 + np.exp(-cv))
            qs, ks, vs = sv[:, :HK * DK].reshape(L, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(L, HK, DK), sv[:, 2 * HK * DK:].reshape(L, HV, DV)
            qs = qs / np.sqrt((qs ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks = ks / np.sqrt((ks ** 2).sum(-1, keepdims=True) + eps)
            for i in range(L):
                for h in range(HV):
                    kh = (h // (HV // HK) if G_GROUPED else h % HK)
                    St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                    d = (vs[i, h] - St @ ks[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                    S[h] = St + np.outer(d, ks[i, kh]); raw_o[first + i, h] = S[h] @ qs[i, kh]
            finals.append((wr, S, full[-(K - 1):]))
        zz = z.reshape(t, HV, DV).astype(np.float64)
        o = raw_o / np.sqrt((raw_o ** 2).mean(-1, keepdims=True) + eps) * nw * (zz / (1 + np.exp(-zz)))
        o[~live] = 0.0   # rows of no live span (gaps, padding) are never written: the output buffer keeps its zero fill
        expect = arena.copy()
        for wr, S, h1 in finals:
            expect[wr // 4:wr // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
            expect[wr // 4 + SB // 4:wr // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
        tg = name.replace("gdn_fused_", "gf")
        for n, a in [("meta", meta), ("orig", origins.reshape(-1).view(np.int32)), ("arena", arena), ("expect", expect), ("x", x),
                     ("alpha", alpha), ("beta", beta), ("z", z), ("o", o.reshape(t, VD).astype(np.float32))]:
            save(f"{tg}_{n}", a)
        AT = f"tensor<{2 * ncfg * LB // 4}xf32>"; MT = f"tensor<{4 + 9 * ncfg}xi32>"; OT = f"tensor<{10 * ncfg}xi32>"
        WT = f"tensor<{((t + 31) // 32 + ncfg + 1) * _nsb(gdn_geometry(cfg)) // 4}xf32>"
        _oscale = float(np.abs(o).max()); _sscale = float(max(np.abs(S).max() for _, S, _ in finals))
        cases.append(f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ncfg}) : index
  %layer = check.literal value(0) : index
  %meta = check.file.read.npy path("{tg}_meta.npy") : {MT}
  %orig = check.file.read.npy path("{tg}_orig.npy") : {OT}
  %arena = check.file.read.npy path("{tg}_arena.npy") : {AT}
  %expect = check.file.read.npy path("{tg}_expect.npy") : {AT}
  %x = check.file.read.npy path("{tg}_x.npy") : tensor<{t}x{C}xf32>
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("{tg}_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("{tg}_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %nw = check.file.read.npy path("g_nw.npy") : tensor<{DV}xf32>
  %z = check.file.read.npy path("{tg}_z.npy") : tensor<{t}x{VD}xf32>
  %eo = check.file.read.npy path("{tg}_o.npy") : tensor<{t}x{VD}xf32>
  %work = check.generate.fill value(0.0) : {WT}
  %o = check.generate.fill value(0.0) : tensor<{t}x{VD}xf32>
  kernel.launch @g_gdn_fa_rdna4[%t, %spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %w, %alpha, %beta, %a, %dt, %work) : [index, index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, tensor<{C * K}xf32>, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {WT})
  kernel.launch @g_gdn_fb_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena, %x, %work, %nw, %z, %o) : [index](index, index, index, {MT}, {OT}, {AT}, tensor<{t}x{C}xf32>, {WT}, tensor<{DV}xf32>, tensor<{t}x{VD}xf32>, tensor<{t}x{VD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol({1e-2 * _oscale:.3e}) rtol(2.0e-2) nan(different) : tensor<{t}x{VD}xf32>
  check.expect.close actual(%arena) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
    _sp = [(130, 0, False), (64, 10, True), (97, 0, False), (2, 20, True)]
    _gdn_fused_case("gdn_fused_spans", _sp, [0, 130, 194, 291], 293, 4, [], rng)
    # packets: decode 1, prompt 150, verify 3, continuing prompt 64, decode 1, prompt 33; rows: 33 | gap 2 | 1 | 64 | gap 1 | 150 | 1 | 3 | pad 7
    _sp = [(1, 37, True), (150, 0, False), (3, 12, True), (64, 50, True), (1, 9, True), (33, 0, False)]
    _gdn_fused_case("gdn_fused_serve", _sp, [35, 101, 252, 36, 251, 0], 262, 8, [(40, 5, 0), (17, 0, 100)], np.random.default_rng(42))
# 4e. decode.spec.gdn_fold in a GEMM-shape verify epoch (gdn_fold_serve): the runtime packs other requests' prompt rows with the speculative
# spans (t >= 64), and under the fold @llm_verify runs the chain there (draft/gen_draft.drop_fused_gdn: the fused pair records no fold factors).
# Served gfx12 kernels: g_gdn_conv_bank, g_gdn_conv_commit, g_gdn_qk_norm, g_gdn_recurrence_rec (its gfx12 twin: spans under 64) + g_gdn_chunk_rdna4 (64+),
# then g_gdn_fold + g_gdn_fold_hist on the committed packet; against the replay path (verification with the plain kernels, then g_token_info on
# the replay packet: the speculative spans only, compacted, + conv / commit / q/k norm / recurrence over their accepted inputs). 8 packets, 6 live:
# speculative 4 at a fork (accepted 2), fresh prompt 150 (chunked), speculative 3 (accepted 3), continuing prompt 40, decode anchor 1,
# speculative 4 (accepted 1); rows in another order than the packets, gaps and padding, two stale packets. Verification outputs and the
# arena (every span's state and conv history, prompt spans included) must be EQUAL; the replay's arena is also checked against numpy.
if cfg.get("recurrent_layers") and cfg.get("draft") and _fold_on(gdn_geometry(cfg)) and _chunk:
    from gen_gdn import FOLD_W as _FW2
    r = np.random.default_rng(49)
    # (length, start, speculative, accepted, fork, fresh) per live packet, first row of each
    _sv = [(4, 37, True, 2, True, False), (150, 0, False, 150, False, True), (3, 12, True, 3, False, False), (40, 50, False, 40, False, False),
           (1, 9, False, 1, False, False), (4, 20, True, 1, False, False)]
    _fr = [42, 46, 197, 0, 200, 201]; t = 210; ncfg = 8; ns = len(_sv); stale = [(40, 5, 0), (17, 0, 100)]
    x = (1.5 * r.standard_normal((t, C))).astype(np.float32)
    alpha = r.standard_normal((t, HV)).astype(np.float32); beta = r.standard_normal((t, HV)).astype(np.float32)
    arena = _pend_fix((0.1 * r.standard_normal(2 * ncfg * LB // 4)).astype(np.float32), 2 * ncfg)
    meta = np.zeros(4 + 9 * ncfg, np.int32); meta[0] = ns; comm = np.zeros(4 + 9 * ncfg, np.int32); comm[0] = ns
    repl = np.zeros(4 + 9 * ncfg, np.int32); origins = np.zeros((ncfg, 5), np.int64); raw_o = np.zeros((t, HV, DV)); finals = []; k_r = 0
    for si in range(ncfg):
        origins[si] = [2 * si * LB, 2 * si * LB, 0, 0, 0]
    for k, (L, p0, f0) in enumerate(stale):
        si = ns + k; meta[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]; comm[4 + 9 * si:4 + 9 * si + 5] = [L, p0, 0, si, f0]
    for si, ((L, p0, spec, acc, fork, fresh), first) in enumerate(zip(_sv, _fr)):
        rd, wr = 2 * si * LB, (2 * si + 1) * LB
        origins[si] = [rd, wr, 0, p0, 0] if (fork or fresh) else [rd, rd, 0, 0, 0]
        meta[4 + 9 * si:4 + 9 * si + 9] = [L, p0, 0, si, first, 0, 4 if spec else 0, 0, 0]
        comm[4 + 9 * si:4 + 9 * si + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]
        if spec:
            repl[4 + 9 * k_r:4 + 9 * k_r + 9] = [acc, p0, 0, si, first, 0, 0, 0, 0]; k_r += 1
        S = np.zeros((HV, DV, DK)); hist = np.zeros((K - 1, C))
        if not fresh:
            S = arena[rd // 4:rd // 4 + SB // 4].reshape(HV, DV, DK).astype(np.float64)
            hist = arena[rd // 4 + SB // 4:rd // 4 + SB // 4 + (K - 1) * C].reshape(K - 1, C).astype(np.float64)
        full = np.concatenate([hist, x[first:first + L].astype(np.float64)], 0)
        cv = np.stack([(full[i:i + K] * conv_w.T).sum(0) for i in range(L)]); sv = cv / (1 + np.exp(-cv))
        qs, ks, vs = sv[:, :HK * DK].reshape(L, HK, DK), sv[:, HK * DK:2 * HK * DK].reshape(L, HK, DK), sv[:, 2 * HK * DK:].reshape(L, HV, DV)
        qs = qs / np.sqrt((qs ** 2).sum(-1, keepdims=True) + eps) / np.sqrt(DK); ks = ks / np.sqrt((ks ** 2).sum(-1, keepdims=True) + eps)
        Sa = None
        for i in range(L):
            for h in range(HV):
                kh = (h // (HV // HK) if G_GROUPED else h % HK)
                St = S[h] * np.exp(np.log1p(np.exp(float(alpha[first + i, h]) + dt[h])) * a_log[h])
                d = (vs[i, h] - St @ ks[i, kh]) / (1 + np.exp(-float(beta[first + i, h])))
                S[h] = St + np.outer(d, ks[i, kh]); raw_o[first + i, h] = S[h] @ qs[i, kh]
            if i + 1 == acc:
                Sa = S.copy()
        finals.append((wr if (fork or fresh) else rd, Sa, full[acc:acc + K - 1]))
    repl[0] = k_r
    expect = arena.copy()
    for w_, S, h1 in finals:
        expect[w_ // 4:w_ // 4 + SB // 4] = S.astype(np.float32).reshape(-1)
        expect[w_ // 4 + SB // 4:w_ // 4 + SB // 4 + (K - 1) * C] = h1.astype(np.float32).reshape(-1)
    for n, a in [("meta", meta), ("comm", comm), ("repl", repl), ("orig", origins.reshape(-1).view(np.int32)), ("arena", arena),
                 ("expect", expect), ("x", x), ("alpha", alpha), ("beta", beta), ("raw", raw_o.reshape(t, VD).astype(np.float32)),
                 ("info0", np.zeros((t, 4), np.int32))]:
        save(f"gv_{n}", a)
    AT = f"tensor<{arena.size}xf32>"; MT = f"tensor<{4 + 9 * ncfg}xi32>"; OT = f"tensor<{10 * ncfg}xi32>"; IT = f"tensor<{t}x4xi32>"
    XT, ST, VT = f"tensor<{t}x{C}xf32>", f"tensor<{t}x{2 * HK}xf32>", f"tensor<{t}x{VD}xf32>"
    BX, BK, BD = (f"tensor<{min(ncfg, 32) * _FW2}x{w}xf32>" for w in (C, HK * DK, VD + HV))
    REC = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT}, {ST}, tensor<{t}x{HV}xf32>, tensor<{t}x{HV}xf32>, tensor<{HV}xf32>, tensor<{HV}xf32>, {VT}"
    CONV = f"[index](index, index, index, {MT}, {IT}, {OT}, {AT}, {XT}, tensor<{C * K}xf32>, {XT}"
    COMMIT = f"[index](index, index, index, {MT}, {OT}, {AT}, {XT})"
    _scale = float(np.abs(raw_o).max()); _sscale = float(max(np.abs(S).max() for _, S, _ in finals))
    cases.append(f"""check.case public @gdn_fold_serve {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({ncfg}) : index
  %layer = check.literal value(0) : index
  %layers = check.literal value(1) : index
  %meta = check.file.read.npy path("gv_meta.npy") : {MT}
  %comm = check.file.read.npy path("gv_comm.npy") : {MT}
  %repl = check.file.read.npy path("gv_repl.npy") : {MT}
  %orig = check.file.read.npy path("gv_orig.npy") : {OT}
  %arena1 = check.file.read.npy path("gv_arena.npy") : {AT}
  %arena2 = check.file.read.npy path("gv_arena.npy") : {AT}
  %expect = check.file.read.npy path("gv_expect.npy") : {AT}
  %eraw = check.file.read.npy path("gv_raw.npy") : {VT}
  %x = check.file.read.npy path("gv_x.npy") : {XT}
  %w = check.file.read.npy path("g_conv_w.npy") : tensor<{C * K}xf32>
  %alpha = check.file.read.npy path("gv_alpha.npy") : tensor<{t}x{HV}xf32>
  %beta = check.file.read.npy path("gv_beta.npy") : tensor<{t}x{HV}xf32>
  %a = check.file.read.npy path("g_a.npy") : tensor<{HV}xf32>
  %dt = check.file.read.npy path("g_dt.npy") : tensor<{HV}xf32>
  %info = check.file.read.npy path("gv_info0.npy") : {IT}
  %info2 = check.file.read.npy path("gv_info0.npy") : {IT}
  %s1 = check.generate.fill value(0.0) : {XT}
  %i1 = check.generate.fill value(0.0) : {ST}
  %r1 = check.generate.fill value(0.0) : {VT}
  %bx = check.generate.fill value(0.0) : {BX}
  %bk = check.generate.fill value(0.0) : {BK}
  %bd = check.generate.fill value(0.0) : {BD}
  %s2 = check.generate.fill value(0.0) : {XT}
  %i2 = check.generate.fill value(0.0) : {ST}
  %r2 = check.generate.fill value(0.0) : {VT}
  %s3 = check.generate.fill value(0.0) : {XT}
  %i3 = check.generate.fill value(0.0) : {ST}
  %r3 = check.generate.fill value(0.0) : {VT}
  kernel.launch @g_token_info[%t](%t, %spans, %meta, %info) : [index](index, index, {MT}, {IT})
  kernel.launch @g_gdn_conv_bank[%t](%t, %spans, %layer, %meta, %info, %orig, %arena1, %x, %w, %s1, %bx, %bk) : {CONV}, {BX}, {BK})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s1, %i1) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence_rec[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1, %bd) : {REC}, {BD})
  kernel.launch @g_gdn_chunk_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena1, %s1, %i1, %alpha, %beta, %a, %dt, %r1) : {REC})
  kernel.launch @g_gdn_fold[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bk, %bd) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BK}, {BD})
  kernel.launch @g_gdn_fold_hist[%spans, %layers](%t, %spans, %meta, %comm, %orig, %arena1, %bx) : [index, index](index, index, {MT}, {MT}, {OT}, {AT}, {BX})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %meta, %info, %orig, %arena2, %x, %w, %s2) : {CONV})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s2, %i2) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_gdn_chunk_rdna4[%spans](%t, %spans, %layer, %meta, %orig, %arena2, %s2, %i2, %alpha, %beta, %a, %dt, %r2) : {REC})
  kernel.launch @g_token_info[%t](%t, %spans, %repl, %info2) : [index](index, index, {MT}, {IT})
  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer, %repl, %info2, %orig, %arena2, %x, %w, %s3) : {CONV})
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer, %repl, %orig, %arena2, %x) : {COMMIT}
  kernel.launch @g_gdn_qk_norm[%t](%t, %s3, %i3) : [index](index, {XT}, {ST})
  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer, %repl, %orig, %arena2, %s3, %i3, %alpha, %beta, %a, %dt, %r3) : {REC})
  check.expect.equal actual(%s1) expected(%s2) : {XT}
  check.expect.equal actual(%r1) expected(%r2) : {VT}
  check.expect.equal actual(%arena1) expected(%arena2) : {AT}
  check.expect.close actual(%r1) expected(%eraw) atol({3e-3 * _scale:.3e}) rtol(1.0e-2) nan(different) : {VT}
  check.expect.close actual(%arena2) expected(%expect) atol({3e-3 * _sscale:.3e}) rtol(1.0e-2) nan(different) : {AT}
  check.return
}}
""")
# g_row_scale_f16 (the GEMM A operand): per-row power-of-two scale 2^-e, e = clamp(floor(log2 max|x|) - 13, 0, 100),
# x16 = f16(x * scale); rows of very different magnitude, width = the FFN width (the widest the model uses).
if os.environ.get("GEMM_TESTS", "1") == "1":
    rs_k = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
    rs_x = (rng.standard_normal((3, rs_k)) * np.array([[1e-3], [1.0], [3e5]])).astype(np.float32)
    rs_e = np.clip(np.frexp(np.abs(rs_x).max(1))[1] - 1 - 13, 0, 100)
    rs_s = np.stack([2.0 ** -rs_e, 2.0 ** rs_e], 1).astype(np.float32)
    save("rs_x", rs_x); save("rs_s", rs_s); save("rs_h", (rs_x * rs_s[:, :1]).astype(np.float16))
    cases.append(f"""check.case public @row_scale_f16 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %x = check.file.read.npy path("rs_x.npy") : tensor<3x{rs_k}xf32>
  %es = check.file.read.npy path("rs_s.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs_h.npy") : tensor<3x{rs_k}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  kernel.launch @g_row_scale_f16[%rows](%rows, %k, %x, %s, %h) : [index](index, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<3x{rs_k}xf16>
  check.return
}}
""")
# g_post_add_norm_rs[_live] (gen_llm fuse_post_add_row_scale): x += (rmsnorm(y) * w_post if post norms else y);
# h = rmsnorm(x) * w_next; then g_row_scale_f16's scale / f16 row of h. _live: a row with info word 2 = 0 gets scale 0
# and a zero f16 row (x and h are still updated). _live_lv (gen_llm live_row_skip): a padding row only gets scale 0.
if os.environ.get("GEMM_TESTS", "1") == "1":
    pa_y = (rng.standard_normal((3, H)) * np.array([[1e-2], [1.0], [30.0]])).astype(np.float32)
    pa_x = (rng.standard_normal((3, H)) * np.array([[1.0], [1e2], [1e-3]])).astype(np.float32)
    pa_wp = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    pa_wn = (rng.standard_normal(H) * np.array([3e3])).astype(np.float32)
    def _rms(v, e): return v / np.sqrt((v.astype(np.float64) ** 2).mean(-1, keepdims=True) + e)
    pa_r = (_rms(pa_y, cfg.get("post_norm_eps", 1e-8)) * pa_wp) if cfg.get("post_norms") else pa_y
    pa_r = pa_r * (cfg.get("residual_scale") or 1.0)   # granite: the branch is scaled before it joins the residual
    pa_xe = (pa_x + pa_r).astype(np.float32)
    pa_h = (_rms(pa_xe, eps) * pa_wn).astype(np.float32)
    pa_e = np.clip(np.frexp(np.abs(pa_h).max(1))[1] - 1 - 13, 0, 100)
    pa_live = np.array([1, 0, 1])
    pa_info = np.zeros((3, 4), np.int32); pa_info[:, 2] = pa_live
    for live in (0, 1, 2):
        sc = np.stack([2.0 ** -pa_e, 2.0 ** pa_e], 1).astype(np.float32)
        if live:
            sc = sc * pa_live[:, None]
        h16 = (pa_h * sc[:, :1]).astype(np.float16)
        sfx, xs = ["", "_live", "_live_lv"][live], "_lv" if live == 2 else ""
        dead = pa_live[:, None] == 0 if live == 2 else np.zeros((3, 1), bool)
        for n, a in [("pa_y", pa_y), ("pa_x", pa_x), ("pa_wp", pa_wp), ("pa_wn", pa_wn), ("pa_xe" + xs, np.where(dead, pa_x, pa_xe)), ("pa_he" + xs, np.where(dead, 0, pa_h).astype(np.float32)),
                     ("pa_info", pa_info), ("pa_s" + sfx, sc.astype(np.float32)), ("pa_h16" + sfx, h16)]:
            save(n, a)
        info_decl = '  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>\n' if live else ""
        cases.append(f"""check.case public @post_add_norm_rs{sfx} {{
  %rows = check.literal value(3) : index
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("pa_xe{xs}.npy") : tensor<3x{H}xf32>
  %eh = check.file.read.npy path("pa_he{xs}.npy") : tensor<3x{H}xf32>
  %es = check.file.read.npy path("pa_s{sfx}.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16{sfx}.npy") : tensor<3x{H}xf16>
{info_decl}  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  kernel.launch @g_post_add_norm_rs{sfx}[%rows](%rows, {"%info, " if live else ""}%y, %wp, %x, %wn, %h, %s, %h16) : [index](index, {"tensor<3x4xi32>, " if live else ""}tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-5) rtol(1.0e-5) nan(different) : tensor<3x{H}xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-2) rtol(1.0e-4) nan(different) : tensor<3x{H}xf32>
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf16>
  check.return
}}
""")
# Prefill GEMMs (gen_gemm.py): y = (x16 . W^T) * inv per row, x16 the f16 row-scaled activations and inv the
# row's inverse scale (g_row_scale_f16's contract); swiglu: silu(gate) * up. One tensor per (format, K) the
# model's prefill uses: the 64-, 128- (_m128) and 256-row (_m256) kernels, two row tiles each.
from formats import DECODES as _GEMM_FMTS  # noqa: E402
def gemm_cases():
    seen_g = set()
    for li in KT_LAYERS:
        for nm_ in ("ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_output", "ssm_out", "nextn.eh_proj"):
            name = f"blk.{li}.{nm_}.weight"
            if name not in T or (nm_ == "attn_gate" and cfg.get("attn_gate") == "per_head"):   # per head: matvec only
                continue
            fmt = T[name].tensor_type.name.lower()
            up = f"blk.{li}.ffn_up.weight"
            sw = nm_ == "ffn_gate" and up in T and T[up].tensor_type == T[name].tensor_type and fmt not in SPLIT   # split formats: two projections + g_silu_mul
            if (fmt not in (_GEMM_FMTS if os.environ.get("KTEST_GEMM_ALL", "0") not in ("", "0") else IQ_FMTS | _IQ4_NATIVE_FMTS) and fmt not in SPLIT) or (fmt, sw) in seen_g:   # the formats with GEMM kernel tests (formats.ICODES; KTEST_GEMM_ALL=1: every GEMM format, e.g. bf16/f32/q4_0 on a new device)
                continue
            seen_g.add((fmt, sw))
            yield name, fmt, sw
    if os.environ.get("KTEST_GEMM_ALL", "0") not in ("", "0"):   # formats no named projection above has (gemma4's bf16 / f32 per-layer matrices ...): the smallest tile-able weight of each
        pick = {}
        for name, t in T.items():
            fmt = t.tensor_type.name.lower()
            if (fmt, False) in seen_g or fmt not in _GEMM_FMTS or not name.endswith(".weight") or len(t.shape) != 2:
                continue
            k_, n_ = int(t.shape[0]), int(t.shape[1])
            if k_ % 256 == 0 and n_ % 64 == 0 and n_ >= 128 and (fmt not in pick or k_ * n_ < pick[fmt][1]):
                pick[fmt] = (name, k_ * n_)
        for fmt, (name, _) in sorted(pick.items()):
            seen_g.add((fmt, False))
            yield name, fmt, False
if os.environ.get("GEMM_TESTS", "1") == "1":
    for name, fmt, swiglu in gemm_cases():
        W = deq(name); n, K = W.shape
        n_use = min(n, 1024 + n % 128)                # a slice of output rows keeps the reference cheap (an output
                                                      # width the 128-wide tiles do not divide keeps its remainder)
        Wr = raw(name).reshape(n, -1)[:n_use].reshape(-1)
        Ws = W[:n_use].astype(np.float64)
        if swiglu:
            up = name.replace("ffn_gate", "ffn_up"); U = deq(up)[:n_use].astype(np.float64); Ur = raw(up).reshape(n, -1)[:n_use].reshape(-1)
        base_k = f"g_gemm_{fmt}_{'swiglu' if swiglu else 'store'}"
        # gen_llm.linear launches the 128/256-row kernels only on output widths their 128-wide tiles divide
        big = n_use % (64 if swiglu else 128) == 0
        for rows, kern in ((128, base_k),) + (((256, base_k + "_m128"),) + (() if fmt in GEMM_HELPER else ((512, base_k + "_m256"),)) if big else ()):
            x16 = rng.standard_normal((rows, K)).astype(np.float16)
            inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
            sc = np.stack([np.ones(rows, np.float32), inv], 1)
            g = (x16.astype(np.float64) @ Ws.T) * inv[:, None]
            if swiglu:
                u = (x16.astype(np.float64) @ U.T) * inv[:, None]
                yv = ffn_act(g) * u   # GEGLU ports (gemma4) swap the GEMM's silu for gelu-tanh
            else:
                yv = g
            tag = f"gm_{fmt}_{'sw' if swiglu else 'st'}_{rows}"
            save(tag + "_x", x16); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32)); save(tag + "_w", Wr)
            wdecl = f'  %w = check.file.read.npy path("{tag}_w.npy") : {ty(Wr)}\n'
            wargs, wtys = "%w", ty(Wr)
            if fmt in SPLIT:   # the scale plane of the slice of output rows
                Sr = raw_scale(name).reshape(n, -1)[:n_use].reshape(-1); save(tag + "_ws", Sr)
                wdecl += f'  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(Sr)}\n'; wargs += ", %ws"; wtys += ", " + ty(Sr)
            if swiglu:
                save(tag + "_u", Ur); wdecl += f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(Ur)}\n'; wargs += ", %u"; wtys += ", " + ty(Ur)
            tol = 3.0e-2 * float(np.abs(yv).std() + 1e-6)
            _case = (f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>
  kernel.launch @{kern}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf32>
  check.return
}}
""")
            cases.append(_case)
            _acck = kern.replace("_store_m256", "_acc_m256")
            if not swiglu and kern.endswith("_store_m256") and f'export("{_acck}")' in (_pkg_llm_text() or ""):
                # gen_llm RESID_EPI: the 256-row accumulate kernel (y += x16 . W^T * inv: the residual add in the output GEMM's epilogue)
                y0 = (rng.standard_normal((rows, n_use)) * 3).astype(np.float32)
                save(tag + "_y0", y0); save(tag + "_ya", (y0.astype(np.float64) + yv).astype(np.float32))
                cases.append(_case.replace(f"@{tag} {{", f"@{tag}_acc {{", 1).replace(f'path("{tag}_y.npy")', f'path("{tag}_ya.npy")', 1)
                             .replace(f"  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>", f'  %y = check.file.read.npy path("{tag}_y0.npy") : tensor<{rows}x{n_use}xf32>', 1)
                             .replace(f"kernel.launch @{kern}[", f"kernel.launch @{_acck}[", 1))
            _qgk = kern.replace("_store_m256", "_store_m256_qgs")
            if not swiglu and kern.endswith("_store_m256") and f'export("{_qgk}")' in (_pkg_llm_text() or "") and n_use % (2 * D) == 0:
                # gen_llm QG_SPLIT: the fused query+gate projection's split in the epilogue: column c = head c / 2D, part (c / D) % 2 -> q / gate [row, head * D + dim]
                _y4 = yv.reshape(rows, n_use // (2 * D), 2, D)
                save(tag + "_qq", _y4[:, :, 0].reshape(rows, -1).astype(np.float32)); save(tag + "_qgt", _y4[:, :, 1].reshape(rows, -1).astype(np.float32))
                _h = n_use // 2
                cases.append(_case.replace(f"@{tag} {{", f"@{tag}_qgs {{", 1)
                             .replace(f'  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf32>\n',
                                      f'  %e = check.file.read.npy path("{tag}_qq.npy") : tensor<{rows}x{_h}xf32>\n  %e2 = check.file.read.npy path("{tag}_qgt.npy") : tensor<{rows}x{_h}xf32>\n', 1)
                             .replace(f"  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>\n",
                                      f"  %y = check.generate.fill value(7.0) : tensor<{rows}x{_h}xf32>\n  %y2 = check.generate.fill value(7.0) : tensor<{rows}x{_h}xf32>\n", 1)
                             .replace(f"kernel.launch @{kern}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf32>)",
                                      f"kernel.launch @{_qgk}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y, %y2) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{_h}xf32>, tensor<{rows}x{_h}xf32>)", 1)
                             .replace(f"  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf32>",
                                      f"  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{_h}xf32>\n"
                                      f"  check.expect.close actual(%y2) expected(%e2) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{_h}xf32>", 1))
                assert f"@{_qgk}[" in cases[-1] and "%e2" in cases[-1], tag
            _f16o11 = swiglu and kern.endswith("_m256") and os.environ.get("GEMM_M256_F16O", "0").lower() not in ("", "0", "false", "no", "off")
            for _f16o_k in ([f"{kern}_f16o_rdna4"] if swiglu and _f16o_on(cfg) else []) + ([f"{kern}_f16o"] if _f16o11 else []):
                    # the gfx12 f16-output swiglu twin (f16o_fuse.py's group): f16 result, scales_out = (1, 1) per live row and (0, 0) per dead
                    # row (a row whose input scale is 0: its x16 row is zeros); gfx12 only (ktest_select.py skips it elsewhere)
                    dead = rng.choice(rows, 5, replace=False)
                    x16d = x16.copy(); x16d[dead] = 0
                    scd = sc.copy(); scd[dead] = 0
                    gd = (x16d.astype(np.float64) @ Ws.T) * inv[:, None]; ud = (x16d.astype(np.float64) @ U.T) * inv[:, None]
                    yd = ffn_act(gd) * ud
                    so = np.ones((rows, 2), np.float32); so[dead] = 0
                    save(tag + "_xd", x16d); save(tag + "_sd", scd); save(tag + "_yd", yd.astype(np.float16)); save(tag + "_so", so)
                    cases.append(f"""check.case public @{tag}_{'f16o' if _f16o_k.endswith('_f16o') else 'f16o_rdna4'} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_xd.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{tag}_sd.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_yd.npy") : tensor<{rows}x{n_use}xf16>
  %eso = check.file.read.npy path("{tag}_so.npy") : tensor<{rows}x2xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf16>
  %so = check.generate.fill value(7.0) : tensor<{rows}x2xf32>
  kernel.launch @{_f16o_k}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y, %so) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf16>, tensor<{rows}x2xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf16>
  check.expect.close actual(%so) expected(%eso) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x2xf32>
  check.return
}}
""")
            if os.environ.get("KTEST_GEMM_ERR", "0") not in ("", "0"):   # error probe: the case again at 0.3 / 0.1 / 0.03 / 0.01 of its tolerance; the tightest one that passes bounds the error
                for f in (0.3, 0.1, 0.03, 0.01):
                    cases.append(_case.replace(f"@{tag} {{", f"@{tag}_x{round(f * 100)} {{", 1).replace(f"atol({tol:.3e}) rtol(1.0e-2)", f"atol({tol * f:.3e}) rtol({1.0e-2 * f:.3e})", 1))
                cases.append(_case.replace(f"@{tag} {{", f"@{tag}_err {{", 1).replace(f"atol({tol:.3e}) rtol(1.0e-2)", "atol(0.0) rtol(0.0)", 1))
# 3b-mixed. choice prefill.gemm.m256_mixed (gfx11): the mixed-format f16-output swiglu m256 kernel of a layer whose ffn_gate and
# ffn_up differ in format (gen_gemm.gemm_big256 fmt2 + f16out_m256): f16 result, scales_out (1, 1) per live row, (0, 0) per dead row
if os.environ.get("GEMM_TESTS", "1") == "1" and os.environ.get("GEMM_M256_MIXED_F16O", "0").lower() not in ("", "0", "false", "no", "off"):
    _seen_mx = set()
    for li in range(cfg["layers"]):
        gn, un = f"blk.{li}.ffn_gate.weight", f"blk.{li}.ffn_up.weight"
        if gn not in T or un not in T:
            continue
        fg, fu = T[gn].tensor_type.name.lower(), T[un].tensor_type.name.lower()
        if fg == fu or not {fg, fu} <= _MIXED_FMTS or (fg, fu) in _seen_mx:
            continue
        _seen_mx.add((fg, fu))
        W = deq(gn); n, K = W.shape; n_use = min(n, 1024)
        Ws = W[:n_use].astype(np.float64); U = deq(un)[:n_use].astype(np.float64)
        Wr = raw(gn).reshape(n, -1)[:n_use].reshape(-1); Ur = raw(un).reshape(n, -1)[:n_use].reshape(-1)
        rows = 512
        x16 = rng.standard_normal((rows, K)).astype(np.float16)
        inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
        sc = np.stack([np.ones(rows, np.float32), inv], 1)
        dead = rng.choice(rows, 5, replace=False)
        x16[dead] = 0; sc[dead] = 0
        yd = ffn_act((x16.astype(np.float64) @ Ws.T) * inv[:, None]) * ((x16.astype(np.float64) @ U.T) * inv[:, None])
        so = np.ones((rows, 2), np.float32); so[dead] = 0
        tag = f"gm_{fg}_{fu}_sw_{rows}_f16o"
        save(tag + "_x", x16); save(tag + "_s", sc); save(tag + "_y", yd.astype(np.float16)); save(tag + "_so", so); save(tag + "_w", Wr); save(tag + "_u", Ur)
        tol = 3.0e-2 * float(np.abs(yd).std() + 1e-6)
        cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
  %w = check.file.read.npy path("{tag}_w.npy") : {ty(Wr)}
  %u = check.file.read.npy path("{tag}_u.npy") : {ty(Ur)}
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf16>
  %eso = check.file.read.npy path("{tag}_so.npy") : tensor<{rows}x2xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf16>
  %so = check.generate.fill value(7.0) : tensor<{rows}x2xf32>
  kernel.launch @g_gemm_{fg}_{fu}_swiglu_m256_f16o[%rows, %n](%rows, %k, %n, %x, %s, %w, %u, %y, %so) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {ty(Wr)}, {ty(Ur)}, tensor<{rows}x{n_use}xf16>, tensor<{rows}x2xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n_use}xf16>
  check.expect.close actual(%so) expected(%eso) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x2xf32>
  check.return
}}
""")
# 3b'. the producers' fp8 twins (gen_mxfp4s.fuse_mxfp4s_f8; choice prefill.gemm.mxfp4s_f8, gfx12 only) against numpy's e4m3 rounding. The fp8 GEMM itself is tested by the
# gemm_mxfp4s kbench suite (loom-test cases on synthetic split planes).
def e4m3_round(x):
    """x (float) -> float64 values of the nearest finite e4m3fn numbers (round to nearest even, saturating at 448)."""
    x = np.asarray(x, np.float64); a = np.minimum(np.abs(x), 448.0)
    e = np.maximum(np.floor(np.log2(np.maximum(a, 2.0 ** -20))), -6)
    q = 2.0 ** (e - 3)
    return np.sign(x) * np.minimum(np.rint(a / q) * q, 448.0)
def e4m3_bytes(v):
    """float64 values that are e4m3fn numbers -> their bytes (int8 view)."""
    v = np.asarray(v, np.float64); a = np.abs(v)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -20))).astype(np.int64)
    sub = a < 2.0 ** -6
    ef = np.where(sub, 0, e + 7); mant = np.where(sub, np.rint(a / 2.0 ** -9), np.rint((a / 2.0 ** e - 1) * 8)).astype(np.int64)
    b = np.where(a == 0, 0, (ef << 3) | mant) | np.where(np.signbit(v), 0x80, 0)   # a negative value that rounds to zero is -0 (0x80), as the hardware conversion keeps it
    return b.astype(np.uint8).view(np.int8)
from gen_mxfp4s import f8_enabled as _f8_on  # noqa: E402
if os.environ.get("GEMM_TESTS", "1") == "1" and _f8_on():   # choice prefill.gemm.mxfp4s_f8: the fp8 twins of the row-scale producers (ktest_select skips them when the build has none)
    # the fp8 GEMM on the model's own split-plane weights (real nibbles and scales; the kbench suite gemm_mxfp4s tests it on synthetic planes): the exactly
    # dequantized weights times the e4m3 activations it is given, one case per (K, plain / SwiGLU pair)
    _f8s_pick = {}
    for li in range(cfg["layers"]):
        for nm_ in ("ffn_gate", "ffn_down", "attn_qkv", "attn_gate", "ssm_out", "attn_q"):
            name = f"blk.{li}.{nm_}.weight"
            if name in T and T[name].tensor_type.name.lower() in SPLIT:
                sw_ = nm_ == "ffn_gate" and f"blk.{li}.ffn_up.weight" in T and T[f"blk.{li}.ffn_up.weight"].tensor_type.name.lower() in SPLIT
                _f8s_pick.setdefault((int(T[name].shape[0]), sw_), (name, sw_))
    for name, swiglu in _f8s_pick.values():
        W = deq(name); n, K = W.shape
        if K % 128:
            continue
        n_use = min(n, 1024 + n % 128) // (64 if swiglu else 128) * (64 if swiglu else 128)
        sel = lambda nm: (raw(nm).reshape(n, -1)[:n_use].reshape(-1), raw_scale(nm).reshape(n, -1)[:n_use].reshape(-1))
        Wr, Ws_ = sel(name); Wd = W[:n_use].astype(np.float64)
        if swiglu:
            up = name.replace("ffn_gate", "ffn_up"); U = deq(up)[:n_use].astype(np.float64); Ur, Us_ = sel(up)
        rows = 512
        xf = e4m3_round(np.clip(rng.standard_normal((rows, K)) * 30.0, -440, 440))
        inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
        sc = np.stack([np.ones(rows, np.float32), inv * np.float32(2.0 ** -8)], 1)
        g = (xf @ Wd.T) * inv[:, None].astype(np.float64)
        yv = ffn_act(g) * ((xf @ U.T) * inv[:, None].astype(np.float64)) if swiglu else g
        tag = f"gm8s_{'sw' if swiglu else 'st'}_{K}_{n_use}"
        save(tag + "_x", e4m3_bytes(xf)); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32)); save(tag + "_w", Wr); save(tag + "_ws", Ws_)
        wdecl = f'  %w = check.file.read.npy path("{tag}_w.npy") : {ty(Wr)}\n  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(Ws_)}\n'
        wargs, wtys = "%w, %ws", f"{ty(Wr)}, {ty(Ws_)}"
        if swiglu:
            save(tag + "_u", Ur); save(tag + "_us", Us_)
            wdecl += f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(Ur)}\n  %us = check.file.read.npy path("{tag}_us.npy") : {ty(Us_)}\n'
            wargs += ", %u, %us"; wtys += f", {ty(Ur)}, {ty(Us_)}"
        tol = 1.0e-3 * float(np.abs(yv).std() + 1e-6)
        cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n_use}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xi8>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n_use}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n_use}xf32>
  kernel.launch @g_gemm_mxfp4s_{'swiglu' if swiglu else 'store'}_f8_m256_rdna4[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xi8>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n_use}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n_use}xf32>
  check.return
}}
""")
    # the paired skinny fp8 GEMM of the GDN alpha / beta projections (choice prefill.gdn.ab_f8): one launch, both weights, the first GDN layer's planes
    from gen_mxfp4s import ab_f8_enabled as _abf8_on
    _gl = (cfg.get("recurrent_layers") or [None])[0]
    if _abf8_on() and _gl is not None and f"blk.{_gl}.ssm_alpha.weight" in T and T[f"blk.{_gl}.ssm_alpha.weight"].tensor_type.name.lower() in SPLIT:
        na, nb = f"blk.{_gl}.ssm_alpha.weight", f"blk.{_gl}.ssm_beta.weight"
        Wa, Wb = deq(na).astype(np.float64), deq(nb).astype(np.float64); n, K = Wa.shape
        rows = 96
        _r = np.random.default_rng(96)   # its own generator: the later cases keep their data
        xf = e4m3_round(np.clip(_r.standard_normal((rows, K)) * 30.0, -440, 440))
        inv = _r.uniform(0.25, 2.0, rows).astype(np.float32)
        sc = np.stack([np.ones(rows, np.float32), inv * np.float32(2.0 ** -8)], 1)
        ya = (xf @ Wa.T) * inv[:, None].astype(np.float64); yb = (xf @ Wb.T) * inv[:, None].astype(np.float64)
        tag = "gm8s_ab"
        for nm_, a_ in (("x", e4m3_bytes(xf)), ("s", sc), ("ya", ya.astype(np.float32)), ("yb", yb.astype(np.float32)), ("wa", raw(na)), ("was", raw_scale(na)),
                        ("wb", raw(nb)), ("wbs", raw_scale(nb))):
            save(f"{tag}_{nm_}", a_)
        tys = {k_: ty(v_) for k_, v_ in (("wa", raw(na)), ("was", raw_scale(na)), ("wb", raw(nb)), ("wbs", raw_scale(nb)))}
        tol = 1.0e-3 * float(max(np.abs(ya).std(), np.abs(yb).std()) + 1e-6)
        cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xi8>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
  %wa = check.file.read.npy path("{tag}_wa.npy") : {tys['wa']}
  %was = check.file.read.npy path("{tag}_was.npy") : {tys['was']}
  %wb = check.file.read.npy path("{tag}_wb.npy") : {tys['wb']}
  %wbs = check.file.read.npy path("{tag}_wbs.npy") : {tys['wbs']}
  %ea = check.file.read.npy path("{tag}_ya.npy") : tensor<{rows}x{n}xf32>
  %eb = check.file.read.npy path("{tag}_yb.npy") : tensor<{rows}x{n}xf32>
  %ya = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  %yb = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  kernel.launch @g_ab_gemm_mxfp4s_store_pair_f8_m256_rdna4[%rows, %n](%rows, %k, %n, %x, %s, %wa, %was, %wb, %wbs, %ya, %yb) : [index, index](index, index, index, tensor<{rows}x{K}xi8>, tensor<{rows}x2xf32>, {tys['wa']}, {tys['was']}, {tys['wb']}, {tys['wbs']}, tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>)
  check.expect.close actual(%ya) expected(%ea) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n}xf32>
  check.expect.close actual(%yb) expected(%eb) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n}xf32>
  check.return
}}
""")
    # the row-scale producer's fp8 twin (the live-row-skip variant the prefill launches): row 1 is a padding row
    rs_k = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
    f8_x = (rng.standard_normal((3, rs_k)) * np.array([[1e-3], [1.0], [3e5]])).astype(np.float32)
    f8_info = np.zeros((3, 4), np.int32); f8_info[:, 2] = np.array([1, 0, 1])
    f8_live = f8_info[:, 2] != 0
    f8_mx = np.abs(f8_x).max(1); f8_e = np.frexp(f8_mx)[1] - 1                       # exponent of the row max
    f8_sc = np.where(f8_live, 2.0 ** (7 - f8_e), 0.0); f8_iv = np.where(f8_live, 2.0 ** (f8_e - 7 - 8.0), 0.0)
    f8_s = np.stack([f8_sc, f8_iv], 1).astype(np.float32)
    f16_e = np.clip(f8_e - 13, 0, 100)
    f16_s = np.stack([2.0 ** -f16_e, 2.0 ** f16_e], 1).astype(np.float32) * f8_live[:, None]
    f8_q = np.where(f8_live[:, None], e4m3_bytes(e4m3_round(f8_x * f8_sc[:, None])), 0).astype(np.int8)
    for n_, a_ in (("rs8_x", f8_x), ("rs8_info", f8_info), ("rs8_s", f8_s), ("rs8_q", f8_q), ("rs8_s16", f16_s),
                   ("rs8_h", np.where(f8_live[:, None], f8_x * f16_s[:, :1], 0).astype(np.float16))):
        save(n_, a_)
    cases.append(f"""check.case public @row_scale_f16_live_lv_f8 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %info = check.file.read.npy path("rs8_info.npy") : tensor<3x4xi32>
  %x = check.file.read.npy path("rs8_x.npy") : tensor<3x{rs_k}xf32>
  %es8 = check.file.read.npy path("rs8_s.npy") : tensor<3x2xf32>
  %eq8 = check.file.read.npy path("rs8_q.npy") : tensor<3x{rs_k}xi8>
  %es16 = check.file.read.npy path("rs8_s16.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs8_h.npy") : tensor<3x{rs_k}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %w16 = check.literal value(1) : index
  %q8 = check.generate.fill value(0) : tensor<3x{rs_k}xi8>
  kernel.launch @g_row_scale_f16_live_lv_f8_rdna4[%rows](%rows, %info, %k, %x, %s, %h, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k}xf16>, tensor<3x{rs_k}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%s) expected(%es16) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<3x{rs_k}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.equal actual(%q8) expected(%eq8) : tensor<3x{rs_k}xi8>
  check.return
}}
""")
    cases.append(f"""check.case public @row_scale_f16_live_lv_f8_nof16 {{
  %rows = check.literal value(3) : index
  %k = check.literal value({rs_k}) : index
  %info = check.file.read.npy path("rs8_info.npy") : tensor<3x4xi32>
  %x = check.file.read.npy path("rs8_x.npy") : tensor<3x{rs_k}xf32>
  %es8 = check.file.read.npy path("rs8_s.npy") : tensor<3x2xf32>
  %eq8 = check.file.read.npy path("rs8_q.npy") : tensor<3x{rs_k}xi8>
  %es16 = check.file.read.npy path("rs8_s16.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("rs8_h.npy") : tensor<3x{rs_k}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %w16 = check.literal value(0) : index
  %q8 = check.generate.fill value(0) : tensor<3x{rs_k}xi8>
  kernel.launch @g_row_scale_f16_live_lv_f8_rdna4[%rows](%rows, %info, %k, %x, %s, %h, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, index, tensor<3x{rs_k}xf32>, tensor<3x2xf32>, tensor<3x{rs_k}xf16>, tensor<3x{rs_k}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%s) expected(%es16) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  %hz = check.generate.fill value(0.0) : tensor<3x{rs_k}xf16>
  check.expect.equal actual(%h) expected(%hz) : tensor<3x{rs_k}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.equal actual(%q8) expected(%eq8) : tensor<3x{rs_k}xi8>
  check.return
}}
""")
    # g_post_add_norm_rs_live_lv's fp8 twin on the arrays of its f16 test above (pa_*): the fp8 row and its scales
    pa8_live = pa_live != 0
    pa8_e = np.frexp(np.abs(pa_h).max(1))[1] - 1
    pa8_sc = np.where(pa8_live, 2.0 ** (7 - pa8_e), 0.0); pa8_iv = np.where(pa8_live, 2.0 ** (pa8_e - 7 - 8.0), 0.0)
    pa8_q = np.where(pa8_live[:, None], e4m3_bytes(e4m3_round(pa_h * pa8_sc[:, None])), 0).astype(np.int8)
    save("pa8_s", np.stack([pa8_sc, pa8_iv], 1).astype(np.float32)); save("pa8_q", pa8_q)
    cases.append(f"""check.case public @post_add_norm_rs_live_lv_f8 {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %es8 = check.file.read.npy path("pa8_s.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16_live_lv.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %q8 = check.generate.fill value(0) : tensor<3x{H}xi8>
  %w16 = check.literal value(1) : index
  kernel.launch @g_post_add_norm_rs_live_lv_f8_rdna4[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>, tensor<3x{H}xi8>, tensor<3x2xf32>, index)
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.return
}}
""")
    cases.append(f"""check.case public @post_add_norm_rs_live_lv_f8_nof16 {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pa_info.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn.npy") : tensor<{H}xf32>
  %es8 = check.file.read.npy path("pa8_s.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16_live_lv.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  %s8 = check.generate.fill value(7.0) : tensor<3x2xf32>
  %q8 = check.generate.fill value(0) : tensor<3x{H}xi8>
  %w16 = check.literal value(0) : index
  kernel.launch @g_post_add_norm_rs_live_lv_f8_rdna4[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16, %q8, %s8, %w16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>, tensor<3x{H}xi8>, tensor<3x2xf32>, index)
  %h16z = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  check.expect.equal actual(%h16) expected(%h16z) : tensor<3x{H}xf16>
  check.expect.close actual(%s8) expected(%es8) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.return
}}
""")
# 3c. a verify span at long context: ATTN_MT tokens of one row at consecutive positions past ATTN_MT_FROM take the
# multi-token split-K path (one K/V load per key for the span); K/V written straight into the arena (identity pages).
# The model's attention scale and sinks are in the reference; a sliding layer (window W) gets its own case.
def attention_span_case(tag, sliding, p0=None, t=None):
    W = cfg.get("sliding_window") or 0
    t = t or attn_rules.ATTN_MT
    p0 = p0 or max(attn_rules.ATTN_MT_FROM + 76, W + 100 if sliding else 0)
    ctx = (p0 + t + 15) // 16 * 16 + 64
    scale = cfg["attn_scale"] if cfg.get("attn_scale") is not None else 1 / np.sqrt(D)
    sinks = deq(f"blk.{A0}.attn_sinks.weight").astype(np.float32) if cfg.get("attn_sinks") else None
    kvk = (0.5 * rng.standard_normal((ctx, KVH, D))).astype(np.float16); kvv = rng.standard_normal((ctx, KVH, D)).astype(np.float16)
    kvv[p0 + 1:] *= 64   # keys after a token's own position: a causal leak (one span member's range for another) dominates
    q = rng.standard_normal((t, QH, D)).astype(np.float32); gate = rng.standard_normal((t, QH, D)).astype(np.float32)
    att = np.zeros((t, QH, D))
    for i in range(t):
        p = p0 + i; lo = p - (W - 1) if sliding else 0
        for hh in range(QH):
            kv = hh // (QH // KVH)
            sc = kvk[lo:p + 1, kv].astype(np.float64) @ q[i, hh] * scale
            mx = sc.max() if sinks is None else max(sc.max(), sinks[hh])
            pr = np.exp(sc - mx); den = pr.sum() + (0.0 if sinks is None else np.exp(sinks[hh] - mx))
            att[i, hh] = pr @ kvv[lo:p + 1, kv].astype(np.float64) / den
    if gate_kind and sinks is None:
        att = att * gate_mul(gate)   # the combine kernel multiplies the gate buffer as stored
    blocks = ctx // 16
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    info = np.zeros((t, 4), np.int32); info[:, 1] = p0 + np.arange(t); info[:, 2] = 1
    for n, a in [("q", q.reshape(t, -1)), ("g", gate.reshape(t, -1)), ("info", info), ("orig", orig),
                 ("sinks", sinks if sinks is not None else np.zeros(QH, np.float32)),
                 ("arena", np.concatenate([kvk.reshape(-1), kvv.reshape(-1)])), ("o", att.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{n}", a)
    S = 64
    gv, gt = ("%sinks", f"tensor<{QH}xf32>") if sinks is not None else ("%g" if gate_kind else "%q", f"tensor<{t}x{QD}xf32>")
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({int(sliding)}) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({ctx}) : index
  %q = check.file.read.npy path("{tag}_q.npy") : tensor<{t}x{QD}xf32>
  %g = check.file.read.npy path("{tag}_g.npy") : tensor<{t}x{QD}xf32>
  %sinks = check.file.read.npy path("{tag}_sinks.npy") : tensor<{QH}xf32>
  %info = check.file.read.npy path("{tag}_info.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("{tag}_orig.npy") : tensor<{10 + blocks}xi32>
  %arena = check.file.read.npy path("{tag}_arena.npy") : tensor<{2 * ctx * KVH * D}xf16>
  %eo = check.file.read.npy path("{tag}_o.npy") : tensor<{t}x{QD}xf32>
  %pacc = check.generate.fill value(0.0) : tensor<{t * QH * S * D}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{t * QH * S * 2}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{10 + blocks}xi32>, tensor<{2 * ctx * KVH * D}xf16>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>)
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, {gv}, %o) : [index](index, i32, tensor<{t}x4xi32>, tensor<{t * QH * S * D}xf32>, tensor<{t * QH * S * 2}xf32>, {gt}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
""")


if _gqa:   # a run of 6 tokens that crosses ATTN_GQA_FROM (the first token's visible keys are below it): per-head body, then the K/V-once body
    attention_span_case("attention_gqa", False, attn_rules.ATTN_GQA_FROM - 2, 6)
if attn_rules.multi_token(attn_rules.UNROLL, KVH):   # the condition gen_llm.py emits the multi-token path on
    attention_span_case("attention_span", False)
    if cfg.get("sliding_layers") and cfg.get("sliding_window"):
        attention_span_case("attention_span_sliding", True)

# 3a''. DFlash proposals' head (draft/prep_weights.py, PROPOSE_HEAD=q4_0): g_prep_<fmt>_q4_0 converts the head at load,
# then the int8 head runs over the Q4_0 copy. Logits vs numpy on llama.cpp's quantize_row_q4_0 of the same values (a
# code at a rounding boundary may differ: tolerance), and the 4/8/16-span variants bit-identical to 1 span.
HEAD_FMT = T[head_name].tensor_type.name.lower()
if (HEAD_Q8 and HEAD_FMT in ("q8_0", "bf16", "f16") and H % 32 == 0 and (cfg.get("drafter") or {}).get("gguf")
        and os.environ.get("PROPOSE_HEAD", "q4_0") == "q4_0"):
    blk = Wh.astype(np.float32).reshape(-1, 32)
    m = blk[np.arange(len(blk)), np.abs(blk).argmax(1)]
    d4 = m / np.float32(-8)
    id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
    c4 = np.minimum(np.float32(15), np.floor(blk * id4[:, None] + np.float32(8.5)))
    W4 = ((c4 - 8) * d4.astype(np.float16).astype(np.float32)[:, None]).reshape(Wh.shape)
    del blk, c4
    S, nb = 8, Wh.size // 32
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    hp = rng.standard_normal((S, H)).astype(np.float32)
    lp = (q8_ref(hp) @ W4.T).astype(np.float32)   # S x V
    del W4
    CHP = CH * 128
    lpad = np.full((S, CHP), -3.0e38, np.float32); lpad[:, :cfg["vocab"]] = lp
    save("ph_meta", hm); save("ph_h", hp); save("ph_l", lpad.reshape(-1))
    mt, ht, w4t = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>", f"tensor<{nb * 18}xi8>"
    # a code at a rounding boundary (the GPU's reciprocal / fma vs numpy) moves a logit by ~d x |activation|; a
    # layout or nibble-order error moves it by the logit's own scale
    tol = 3.0e-2 * float(np.abs(lp).max())
    def phl(k, tag):
        return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CH * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CHP}xf32>\n"
                f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, %w4, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {w4t}, tensor<{S * CH * 2}xi32>, tensor<{S * CHP}xf32>)\n")
    pv = [("g_head_mv_t4_q8_p40", "4"), ("g_head_mv_t8_q8_p40", "8"), ("g_head_mv_t16_q8_p40", "16")]
    cases.append(f"""check.case public @propose_head_q4 {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %meta = check.file.read.npy path("ph_meta.npy") : {mt}
  %h = check.file.read.npy path("ph_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %le = check.file.read.npy path("ph_l.npy") : tensor<{S * CHP}xf32>
  %w4 = check.generate.fill value(0) : {w4t}
  kernel.launch @g_prep_{HEAD_FMT}_q4_0[%b](%b, %o, %w4, %w) : [index](index, i64, {w4t}, {hwt})
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + phl("g_head_mv_q8_p40", "1") + "".join(phl(k, tag) for k, tag in pv) + f"""  check.expect.close actual(%l1) expected(%le) atol({tol:.3e}) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>
""" + "".join(f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>\n"
              f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CH * 2}xi32>\n" for _, tag in pv) + "  check.return\n}\n")
# 3a'''. MTP proposals over a reduced draft vocabulary (draft/prep_weights.py, PROPOSE_HEAD_ROWS=N): g_prep_q6_k_q4_0 converts rows
# [0, N) + the added-token rows of the Q6_K head to Q4_0 (llama.cpp dequantize_row_q6_K numerics, then quantize_row_q4_0), the int8
# head runs over the copy (logits vs numpy), and g_head_select_p maps a winning row back to its token id (synthetic partials: a head
# row, a tail row, an end-of-turn token). The split / shift the generator baked into g_head_select_p are read from the package's llm.loom.
def _phead_params():
    import re
    t = _pkg_llm_text()
    i = t.find("@g_head_select_p(") if t else -1
    m = re.search(r"%split = scalar\.constant (\d+) : i32\n\s*%shift = scalar\.constant (\d+) : i32", t[i:]) if i >= 0 else None
    return (int(m.group(1)), int(m.group(2)), "@g_prep_q6_k_q6_k(" in t) if m else None


# a Q6_K head (GGUF) or a BF16 head (safetensors, prep_weights "bf16r"); the package's llm.loom says whether the copy exists
_PH = _phead_params() if ((HEAD_Q8 and HEAD_FMT == "q6_k" and H % 256 == 0 or ACT_Q8 and HEAD_FMT == "bf16" and H % 32 == 0)
                          and (cfg.get("mtp") or cfg.get("drafter"))) else None
PSRC = "bf16r" if HEAD_FMT == "bf16" else "q6_k"
if _PH:
    split_rows, shift, SAME = _PH                        # SAME: the copy keeps the Q6_K rows (PROPOSE_HEAD=q6_k), else Q4_0
    PSUF = "_pq6" if SAME else "_p40"
    base_tok = split_rows + shift                     # first added-token id; the copy holds rows [0, split_rows) + [base_tok, V)
    V_ = cfg["vocab"]; rows_p = split_rows + V_ - base_tok; CHp = (rows_p + 127) // 128
    sel = np.concatenate([np.arange(split_rows), np.arange(base_tok, V_)])
    Wp = Wh[sel].astype(np.float32)
    if SAME:
        W4, nb = Wp, rows_p * H // 256
    else:
        blk = Wp.reshape(-1, 32)
        m = blk[np.arange(len(blk)), np.abs(blk).argmax(1)]
        d4 = m / np.float32(-8)
        id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
        c4 = np.minimum(np.float32(15), np.floor(blk * id4[:, None] + np.float32(8.5)))
        W4 = ((c4 - 8) * d4.astype(np.float16).astype(np.float32)[:, None]).reshape(Wp.shape)
        del blk, c4, Wp
        nb = rows_p * H // 32
    S = 8
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    hp = rng.standard_normal((S, H)).astype(np.float32)
    lp = (q8_ref(hp) @ W4.T).astype(np.float32)
    del W4
    CHP = CHp * 128
    lpad = np.full((S, CHP), -3.0e38, np.float32); lpad[:, :rows_p] = lp
    save("pr_meta", hm); save("pr_h", hp); save("pr_l", lpad.reshape(-1))
    unit = 256 if SAME else 32
    mt, ht, w4t = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>", f"tensor<{nb * (210 if SAME else 18)}xi8>"
    tol = (2.0e-3 if SAME else 3.0e-2) * float(np.abs(lp).max())
    skip_blocks = base_tok * H * 2 if PSRC == "bf16r" else (base_tok - split_rows) * H // unit   # bf16r: the tail range's byte origin in the one buffer
    def prl(k, tag):
        return (f"  %p{tag} = check.generate.fill value(0) : tensor<{S * CHp * 2}xi32>\n  %l{tag} = check.generate.fill value(0.0) : tensor<{S * CHP}xf32>\n"
                f"  kernel.launch @{k}[%spans](%spans, %t, %meta, %hq, %w4, %p{tag}, %l{tag}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {w4t}, tensor<{S * CHp * 2}xi32>, tensor<{S * CHP}xf32>)\n")
    pv = [(f"g_head_mv_t4_q8{PSUF}", "4"), (f"g_head_mv_t8_q8{PSUF}", "8"), (f"g_head_mv_t16_q8{PSUF}", "16")]
    cases.append(f"""check.case public @propose_head_rows {{
  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %sp = check.literal value({split_rows * H // unit}) : i64
  %sk = check.literal value({skip_blocks}) : i64
  %meta = check.file.read.npy path("pr_meta.npy") : {mt}
  %h = check.file.read.npy path("pr_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %le = check.file.read.npy path("pr_l.npy") : tensor<{S * CHP}xf32>
  %w4 = check.generate.fill value(0) : {w4t}
  kernel.launch @g_prep_{PSRC}_{"q6_k" if SAME else "q4_0"}[%b](%b, %o, %sp, %sk, %w4, %w) : [index](index, i64, i64, i64, {w4t}, {hwt})
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
""" + prl(f"g_head_mv_q8{PSUF}", "1") + "".join(prl(k, tag) for k, tag in pv) + f"""  check.expect.close actual(%l1) expected(%le) atol({tol:.3e}) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>
""" + "".join(f"  check.expect.close actual(%l{tag}) expected(%l1) atol(0.0) rtol(0.0) nan(different) : tensor<{S * CHP}xf32>\n"
              f"  check.expect.equal actual(%p{tag}) expected(%p1) : tensor<{S * CHp * 2}xi32>\n" for _, tag in pv) + "  check.return\n}\n")
    # g_head_select_p: span j's best row sits in chunk j (value 1 + j); span 0: a head row, span 1: a tail row, span 2: an end-of-turn
    # token (-> the metadata's eos), span 3: the last row. Rows -> token ids: row < split is the id, from there + shift.
    eos_ids = list(cfg.get("extra_eos_ids", []))
    rowsel = [7, split_rows + 3, (split_rows + eos_ids[0] - base_tok) if eos_ids and eos_ids[0] >= base_tok else 11, rows_p - 1]
    eosv = cfg["eos_id"]
    want = [r if r < split_rows else r + shift for r in rowsel]
    want = [eosv if w in eos_ids else w for w in want]
    SS = len(rowsel)
    part = np.zeros((SS, CHp, 2), np.int32)
    part[:, :, 0] = np.float32(-1.0e30).view(np.int32)
    for j, r in enumerate(rowsel):
        part[j, r // 128, 0] = np.float32(1.0 + j).view(np.int32); part[j, r // 128, 1] = r
    sm = np.zeros(4 + 9 * SS, np.int32); sm[0] = SS; sm[1] = eosv
    for j in range(SS):
        sm[4 + 9 * j + 6] = 1
    save("ps_meta", sm); save("ps_part", part.reshape(-1)); save("ps_out", np.array(want, np.int32))
    cases.append(f"""check.case public @propose_head_select {{
  %spans = check.literal value({SS}) : index
  %meta = check.file.read.npy path("ps_meta.npy") : tensor<{sm.size}xi32>
  %part = check.file.read.npy path("ps_part.npy") : tensor<{part.size}xi32>
  %want = check.file.read.npy path("ps_out.npy") : tensor<{SS}xi32>
  %logits = check.generate.fill value(0.0) : tensor<{SS * CHP}xf32>
  %got = check.generate.fill value(0) : tensor<{SS}xi32>
  kernel.launch @g_head_select_p[%spans](%spans, %meta, %part, %logits, %got) : [index](index, tensor<{sm.size}xi32>, tensor<{part.size}xi32>, tensor<{SS * CHP}xf32>, tensor<{SS}xi32>)
  check.expect.equal actual(%got) expected(%want) : tensor<{SS}xi32>
  check.return
}}
""")
# 3a-p. Heads read as several load-time prepared tensors (gen_llm HEAD_PIECES: decode.head.verify, draft.propose.head_pieces): each piece
# is prepared from its own source rows of the BF16 head (g_prep_bf16r_<fmt> at the piece's offsets, the ranges its policy entry stages) and
# its _pc<LC> kernels write the whole head's chunks: logits and partials bit-identical to the whole copy's kernel (1 and 4 spans).
for _pfx, _rows, _P, _n, _fmt, _suf, _root in HEAD_PIECE_SETS:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import prep_weights as _pw
    V_ = cfg["vocab"]
    _N, _base = (_PH[0], _PH[0] + _PH[1]) if (_root == "%w_phead" and _PH) else (V_, V_)
    _ents, _sizes = _pw.piece_entries(_fmt, "k", _N, _base, V_, H, _P, "p")
    assert len(_sizes) == _n and sum(_sizes) == _rows, (_sizes, _rows)
    _, _, _bw, (_l1, _spw, _, _o2w, _l2w) = _pw.subset_entry("bf16r", _fmt, _N, _base, V_, H)
    _bpb = _pw.DST[_fmt]
    CHq = (_rows + 127) // 128
    S = 8
    hm = np.zeros(4 + 9 * S, np.int32); hm[0] = S
    for j in range(S):
        hm[4 + 9 * j + 0] = 1; hm[4 + 9 * j + 4] = j; hm[4 + 9 * j + 6] = 1
    _tag = "v" if _root == "%weights" else "p"
    save(f"hp{_tag}_meta", hm); save(f"hp{_tag}_h", rng.standard_normal((S, H)).astype(np.float32))
    mt, ht = f"tensor<{hm.size}xi32>", f"tensor<{S}x{H}xf32>"
    wt = lambda b: f"tensor<{b * _bpb}xi8>"
    pt, lt = f"tensor<{S * CHq * 2}xi32>", f"tensor<{S * CHq * 128}xf32>"
    body = (f"""  %spans = check.literal value({S}) : index
  %t = check.literal value({S}) : index
  %meta = check.file.read.npy path("hp{_tag}_meta.npy") : {mt}
  %h = check.file.read.npy path("hp{_tag}_h.npy") : {ht}
  %w = check.file.read.npy path("hd_w.npy") : {hwt}
  %hk = check.literal value({H}) : index
  %hq = check.generate.fill value(0) : tensor<{S}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %hk](%t, %hk, %h, %hq) : [index, index](index, index, {ht}, tensor<{S}x{2 * H}xi8>)
  %bw = check.literal value({_bw}) : index
  %ow = check.literal value(0) : i64
  %sw = check.literal value({_spw}) : i64
  %tw = check.literal value({_o2w}) : i64
  %ww = check.generate.fill value(0) : {wt(_bw)}
  kernel.launch @g_prep_bf16r_{_fmt}[%bw](%bw, %ow, %sw, %tw, %ww, %w) : [index](index, i64, i64, i64, {wt(_bw)}, {hwt})
""")
    c0 = 0
    for k in range(len(_sizes)):
        _s, _d, _b, (_ln1, _sp, _z, _o2, _ln2, _o1, _) = _ents[f"p{k}"]
        body += (f"  %b{k} = check.literal value({_b}) : index\n  %o{k} = check.literal value({_o1}) : i64\n  %s{k} = check.literal value({_sp}) : i64\n"
                 f"  %t{k} = check.literal value({_o2}) : i64\n  %c{k} = check.literal value({c0}) : index\n  %w{k} = check.generate.fill value(0) : {wt(_b)}\n"
                 f"  kernel.launch @g_prep_bf16r_{_fmt}[%b{k}](%b{k}, %o{k}, %s{k}, %t{k}, %w{k}, %w) : [index](index, i64, i64, i64, {wt(_b)}, {hwt})\n")
        c0 += _sizes[k] // 128
    for tg, nm in (("1", f"g_head_mv_q8{_suf}"), ("4", f"g_head_mv_t4_q8{_suf}")):
        body += (f"  %pw{tg} = check.generate.fill value(0) : {pt}\n  %lw{tg} = check.generate.fill value(0.0) : {lt}\n"
                 f"  kernel.launch @{nm}[%spans](%spans, %t, %meta, %hq, %ww, %pw{tg}, %lw{tg}) : [index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {wt(_bw)}, {pt}, {lt})\n"
                 f"  %pp{tg} = check.generate.fill value(0) : {pt}\n  %lp{tg} = check.generate.fill value(0.0) : {lt}\n")
        for k, n in enumerate(_sizes):
            body += (f"  kernel.launch @{nm}_pc{(n + 127) // 128}[%spans](%spans, %t, %meta, %hq, %w{k}, %pp{tg}, %lp{tg}, %c{k}) : "
                     f"[index](index, index, {mt}, tensor<{S}x{2 * H}xi8>, {wt(n * H // 32)}, {pt}, {lt}, index)\n")
        body += (f"  check.expect.close actual(%lp{tg}) expected(%lw{tg}) atol(0.0) rtol(0.0) nan(different) : {lt}\n"
                 f"  check.expect.equal actual(%pp{tg}) expected(%pw{tg}) : {pt}\n")
    cases.append(f"check.case public @head_pieces_{_tag} {{\n" + body + "  check.return\n}\n")
# Drafter matrices without an int8 path (a vendor BF16/F16 DFlash drafter used as-is, cfg["drafter"]["gguf"]):
# the f32-activation matvecs (1 and 4 tokens; gate/up pair) and the GEMMs (64-, 128- and 256-row tiles) the drafter's
# propose / warm programs launch, one tensor per (format, K), vs float64 numpy on the dequantized weights. Rows per
# workgroup as gen_llm.py picks them: mv_rows.pick_r / iq_r for outputs of the trunk's hidden width (gen_dflash's %nH:
# fc, attn_output, ffn_down), 16 for the drafter's own widths (%nDQ/%nDKV/%nDF are not in gen_llm's NVAL).
PREP = os.environ.get("DRAFTER_PREP", "1") != "0"   # gen_dflash.py: BF16/F16 drafter matrices become Q8_0 at load


def prep_cases(nm, up, fmt, K, n, W, U, tag0, seen_mv):
    """Load-time drafter preparation (draft/prep_weights.py): g_prep_<fmt>_q8_0 converts the file's BF16/F16
    bytes to Q8_0, then the drafter's int8 matvecs (1/4/8/16 tokens; gate/up as one swiglu launch) run on it.
    Reference: llama.cpp's Q8_0 rounding of the weights (q8_ref per row) times q8_ref(x). The 4/8/16-token variants
    must equal the 1-token kernel bit for bit (zero tolerance)."""
    if (fmt, K, bool(up)) in seen_mv or K // 32 > 1024:
        return
    seen_mv.add((fmt, K, bool(up)))
    B = n * K // 32
    Wq = q8_ref(W.astype(np.float32)).astype(np.float64); Uq = q8_ref(U.astype(np.float32)).astype(np.float64) if up else None
    names = [("w", nm)] + ([("u", up)] if up else [])
    decl, preps, wq_args, wq_tys = "", "", [], []
    for v, name in names:
        rw = np.asarray(DT[name].data).view(np.int8).reshape(-1)
        save(f"{tag0}_p{v}", rw)
        decl += (f'  %{v} = check.file.read.npy path("{tag0}_p{v}.npy") : tensor<{rw.size}xi8>\n'
                 f"  %{v}q = check.generate.fill value(0) : tensor<{B * 34}xi8>\n")
        preps += (f"  kernel.launch @g_prep_{fmt}_q8_0[%b](%b, %o, %{v}q, %{v}) : [index](index, i64, tensor<{B * 34}xi8>, "
                  f"tensor<{rw.size}xi8>)\n")
        wq_args.append(f"%{v}q"); wq_tys.append(f"tensor<{B * 34}xi8>")
    sw = "_swiglu" if up else ""
    sig = lambda tg: (f"[index, index](index, index, i32, tensor<{tg}x{2 * K}xi8>, {', '.join(wq_tys)}, tensor<{tg}x{n}xf32>)")
    nr = n if n == H else None   # the drafter's own widths take R = 16 (not in gen_llm's NVAL)
    R1 = iq_r(nr, K, 1, bool(up))
    k1 = f"g_mv_q8_0_k{K}{sw}_q8" + (f"_r{R1}" if R1 != 16 else "")
    for tg in (1, 4, 8, 16):
        xs = rng.standard_normal((tg, K)).astype(np.float32); xr = q8_ref(xs).astype(np.float64)
        y = ffn_act(xr @ Wq.T) * (xr @ Uq.T) if up else xr @ Wq.T
        tag = f"{tag0}_prep_t{tg}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
        Rt = iq_r(nr, K, tg, bool(up))
        kt = f"g_mv_q8_0_k{K}{sw}" + (f"_t{tg}" if tg > 1 else "") + "_q8" + (f"_r{Rt}" if Rt != 16 else "")
        same = (f"""  %y1 = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{k1}[%n, %t](%n, %t, %acc, %xq, {", ".join(wq_args)}, %y1) : {sig(tg)}
  check.expect.close actual(%y) expected(%y1) atol(0.0) rtol(0.0) nan(different) : tensor<{tg}x{n}xf32>
""" if tg > 1 else "")
        tol = 2.0e-3 * max(1.0, float(np.abs(y).std()))
        cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %b = check.literal value({B}) : index
  %o = check.literal value(0) : i64
  %acc = check.literal value(0) : i32
{decl}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %xq = check.generate.fill value(0) : tensor<{tg}x{2 * K}xi8>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
{preps}  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, tensor<{tg}x{2 * K}xi8>)
  kernel.launch @{kt}[%n, %t](%n, %t, %acc, %xq, {", ".join(wq_args)}, %y) : {sig(tg)}
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
{same}  check.return
}}
""")


def drafter_cases():
    dg = (cfg.get("drafter") or {}).get("gguf")
    if not dg or not os.path.exists(dg) or os.environ.get("DRAFTER_TESTS", "1") != "1":
        return
    global DT
    DT = {t_.name: t_ for t_ in GGUFReader(dg).tensors}
    fmt_of = lambda nm: DT[nm].tensor_type.name.lower()
    if not any(n_.startswith("blk.0.") and fmt_of(n_) not in IQ_FMTS | {"f32"} for n_ in DT):
        return
    draw = lambda nm: np.asarray(DT[nm].data).view(np.int8).reshape(-1)
    ddeq = lambda nm: dequantize(np.asarray(DT[nm].data), DT[nm].tensor_type).reshape(int(DT[nm].shape[1]), int(DT[nm].shape[0]))
    names = ["fc.weight"] + [f"blk.0.{s}.weight" for s in ("attn_q", "attn_k", "attn_output", "ffn_gate", "ffn_down")]
    seen_mv, seen_gm = set(), set()
    for nm in names:
        if nm not in DT or len(DT[nm].shape) != 2:
            continue
        fmt = fmt_of(nm)
        if fmt in IQ_FMTS | {"f32"}:
            continue
        K, n = int(DT[nm].shape[0]), int(DT[nm].shape[1])
        up = nm.replace("ffn_gate", "ffn_up")
        sw = nm != up and up in DT and fmt_of(up) == fmt
        W = ddeq(nm).astype(np.float64); U = ddeq(up).astype(np.float64) if sw else None
        tag0 = "dr_" + nm.replace(".weight", "").replace(".", "_")
        if PREP and fmt in ("bf16", "f16") and K % 32 == 0:
            prep_cases(nm, up if sw else None, fmt, K, n, W, U, tag0, seen_mv)
            continue
        save(tag0 + "_w", draw(nm)); wt = ty(draw(nm))
        wdecl = f'  %w = check.file.read.npy path("{tag0}_w.npy") : {wt}\n'; wargs, wtys = "%w", wt
        if sw:
            save(tag0 + "_u", draw(up)); wdecl += f'  %u = check.file.read.npy path("{tag0}_u.npy") : {ty(draw(up))}\n'
            wargs += ", %u"; wtys += ", " + ty(draw(up))
        if K // 32 <= 1024 and (fmt, K, sw) not in seen_mv:   # wider K runs mv_wide (not covered here)
            seen_mv.add((fmt, K, sw))
            for tg in (1, 4):
                xs = rng.standard_normal((tg, K)).astype(np.float32)
                y = ffn_act(xs @ W.T) * (xs @ U.T) if sw else xs @ W.T
                tag = f"{tag0}_t{tg}"; save(tag + "_x", xs); save(tag + "_y", y.astype(np.float32))
                _R = pick_r(n, K, tg) if n == H else 16
                kern = f"g_mv_{fmt}_k{K}" + ("_swiglu" if sw else "") + ("_t4" if tg == 4 else "") + (f"_r{_R}" if _R != 16 else "")
                cases.append(f"""check.case public @mv_{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value(0) : i32
{wdecl}  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{tg}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, {wargs}, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, {wtys}, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")
        if (fmt, sw) in seen_gm or os.environ.get("GEMM_TESTS", "1") != "1":
            continue
        seen_gm.add((fmt, sw))
        base_k = f"g_gemm_{fmt}_{'swiglu' if sw else 'store'}"
        for rows, kern in ((128, base_k), (256, base_k + "_m128"), (512, base_k + "_m256")):
            x16 = rng.standard_normal((rows, K)).astype(np.float16)
            inv = rng.uniform(0.25, 2.0, rows).astype(np.float32)
            sc = np.stack([np.ones(rows, np.float32), inv], 1)
            g = (x16.astype(np.float64) @ W.T) * inv[:, None]
            yv = ffn_act(g) * ((x16.astype(np.float64) @ U.T) * inv[:, None]) if sw else g
            tag = f"{tag0}_gm{rows}"
            save(tag + "_x", x16); save(tag + "_s", sc); save(tag + "_y", yv.astype(np.float32))
            tol = 3.0e-2 * float(np.abs(yv).std() + 1e-6)
            cases.append(f"""check.case public @{tag} {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{tag}_s.npy") : tensor<{rows}x2xf32>
{wdecl}  %e = check.file.read.npy path("{tag}_y.npy") : tensor<{rows}x{n}xf32>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  kernel.launch @{kern}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3e}) rtol(1.0e-2) nan(different) : tensor<{rows}x{n}xf32>
  check.return
}}
""")
drafter_cases()


def mtp_block_cases():
    """MTP_BLOCK_PREP=q8_0 (safetensors, draft/prep_weights.py): the NextN block's BF16 matrices are converted at load (g_prep_bf16_q8_0)
    and the proposals run the int8 matvecs on the copy: prep_cases() on the block's matrices whose output is the hidden width
    (eh_proj, attn_output, ffn_down: the widths gen_llm picks rows-per-workgroup for), reference = llama.cpp's Q8_0 rounding."""
    t = _pkg_llm_text()
    if not t or "@g_prep_bf16_q8_0(" not in t or not cfg.get("mtp") or (cfg.get("source") or {}).get("kind") != "safetensors":
        return
    global DT
    DT = T
    M = cfg["mtp"]["layers"][0]
    seen_mv = set()
    for sfx in ("nextn.eh_proj", "attn_output", "ffn_down"):
        nm = f"blk.{M}.{sfx}.weight"
        if nm not in T or T[nm].tensor_type.name.lower() != "bf16":
            continue
        K, n = int(T[nm].shape[0]), int(T[nm].shape[1])
        if K % 32 == 0 and n == H:
            prep_cases(nm, None, "bf16", K, n, deq(nm).astype(np.float64), None, "mb_" + sfx.replace(".", "_"), seen_mv)


mtp_block_cases()


def dflash_attention_case():
    """DFlash v1 draft attention, split-K (draft/gen_dflash.py: g_dfl_ctx_split + g_dfl_attention): three spans of
    three rows (context 701, 5 and 0 keys; 11, 16 and 4 block tokens, so 8-token chunks end mid-span) and a dead
    token, on permuted pages. Every block token attends its row's context [0, P) and the whole block. Context
    positions at or past P hold large values: a key read past the span's own context dominates the output."""
    dg = (cfg.get("drafter") or {}).get("gguf")
    if (cfg.get("drafter") or {}).get("kind") != "dflash" or not dg or not os.path.exists(dg):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import gen_dflash
    F = gen_dflash.config(dg)
    if not gen_dflash.split_enabled(F):
        return
    QH, KVH, D, S = F["heads"], F["kv_heads"], F["head_dim"], gen_dflash.DFL_SPLITS
    spans = [(701, 11), (5, 16), (0, 4)]   # (context P, block length)
    t = sum(n for _, n in spans) + 1
    nb = 48; pool = 16 * nb * len(spans); layer = min(1, F["layers"] - 1)
    perm = rng.permutation(nb * len(spans)).astype(np.int32)
    cache = rng.standard_normal((2 * layer + 2, pool, KVH, D)).astype(np.float16)
    q = rng.standard_normal((t, QH, D)).astype(np.float32)
    bk = rng.standard_normal((t, KVH, D)).astype(np.float32); bv = rng.standard_normal((t, KVH, D)).astype(np.float32)
    meta = np.zeros(4 + 9 * len(spans), np.int32); info = np.zeros((t, 4), np.int32)
    orig = np.zeros(10 * len(spans) + nb * len(spans), np.int32)
    o = np.zeros((t, QH, D))
    cur = 0
    for r, (P, n) in enumerate(spans):
        meta[4 + 9 * r:4 + 9 * r + 5] = [n, P, 0, 0, cur]
        info[cur:cur + n] = [[r, P + j, 1, r] for j in range(n)]
        orig[10 * r + 8] = 4 * (10 * len(spans) + nb * r)   # the row's page map (byte offset into origins)
        orig[10 * len(spans) + nb * r:10 * len(spans) + nb * (r + 1)] = perm[nb * r:nb * (r + 1)]
        slots = (perm[nb * r:nb * (r + 1), None] * 16 + np.arange(16)).reshape(-1)   # the row's positions -> pool slots
        cache[2 * layer + 1, slots[P:]] *= 64
        kc = cache[2 * layer, slots[:P]].astype(np.float64); vc = cache[2 * layer + 1, slots[:P]].astype(np.float64)
        for j in range(cur, cur + n):
            for h in range(QH):
                kv = h // (QH // KVH)
                keys = np.concatenate([kc[:, kv], bk[cur:cur + n, kv]]); vals = np.concatenate([vc[:, kv], bv[cur:cur + n, kv]])
                sc = keys @ q[j, h] * D ** -0.5; pr = np.exp(sc - sc.max())
                o[j, h] = pr @ vals / pr.sum()
        cur += n
    info[cur] = [0, 0, 0, 0]   # a dead token: no output
    tag = "dfl_attention"
    for nm, a in [("meta", meta), ("info", info), ("orig", orig), ("q", q.reshape(t, -1)), ("bk", bk.reshape(t, -1)),
                  ("bv", bv.reshape(t, -1)), ("cache", cache.reshape(-1)), ("o", o.reshape(t, -1).astype(np.float32))]:
        save(f"{tag}_{nm}", a)
    QD, KD = QH * D, KVH * D
    T = lambda n: f"tensor<{t}x{n}xf32>"
    tys = {"meta": ty(meta), "info": ty(info), "orig": ty(orig), "q": T(QD), "bk": T(KD), "bv": T(KD), "cache": f"tensor<{cache.size}xf16>"}
    PT, MT = f"tensor<{t * QH * S * D}xf32>", f"tensor<{t * QH * S * 2}xf32>"
    cases.append(f"""check.case public @{tag} {{
  %t = check.literal value({t}) : index
  %spans = check.literal value({len(spans)}) : index
  %layer = check.literal value({layer}) : index
  %ctx = check.literal value({16 * nb}) : index
  %pool = check.literal value({pool}) : index
""" + "".join(f'  %{nm} = check.file.read.npy path("{tag}_{nm}.npy") : {tt}\n' for nm, tt in tys.items()) + f"""  %eo = check.file.read.npy path("{tag}_o.npy") : {T(QD)}
  %pacc = check.generate.fill value(0.0) : {PT}
  %pml = check.generate.fill value(0.0) : {MT}
  %o = check.generate.fill value(0.0) : {T(QD)}
  kernel.launch @g_dfl_ctx_split[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %orig, %cache, %pacc, %pml) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {tys["orig"]}, {tys["cache"]}, {PT}, {MT})
  kernel.launch @g_dfl_attention[%t](%t, %spans, %layer, %ctx, %pool, %meta, %info, %q, %bk, %bv, %orig, %cache, %o, %pacc, %pml) : [index](index, index, index, index, index, {tys["meta"]}, {tys["info"]}, {T(QD)}, {T(KD)}, {T(KD)}, {tys["orig"]}, {tys["cache"]}, {T(QD)}, {PT}, {MT})
  check.expect.close actual(%o) expected(%eo) atol(2.0e-3) rtol(3.0e-3) nan(different) : {T(QD)}
  check.return
}}
""")


dflash_attention_case()
# Prefill flash attention (gen_flash2.py / gen_flash2s.py): 64 uniform tokens at the end of a 1024-key context,
# paged arena filled directly (identity page map), layer 0, causal; q scaled so attention is sharp (a kernel that
# drops part of the score sum fails). Reference in float64 from f16 Q/K/V, times sigmoid(gate) when gated.
WIN = cfg.get("sliding_window") or 0


def flash_cases(kern, D, KVH, width, scale, WIN, tag=""):
    """Cases for flash kernel KERN (head_dim D, KVH KV heads; WIDTH K or V values per arena position, more than
    KVH * D when a wider layer kind sets the stride; TAG names its files and cases)."""
    def flash_ref(q, kk, vv, pos, win=0):   # float64 reference: query p sees keys j <= p (and j > p - win)
        o = np.zeros(q.shape); j_ = np.arange(len(kk))[None, :]; p_ = np.asarray(pos)[:, None]
        hidden = (j_ > p_) | (j_ <= p_ - win) if win else j_ > p_
        for hh in range(QH):
            kv = hh // (QH // KVH); sc = q[:, hh] @ kk[:, kv].astype(np.float64).T * scale
            sc[hidden] = -1e30
            pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True); o[:, hh] = pr @ vv[:, kv].astype(np.float64)
        return o
    gated = (lambda o, g: o * gate_mul(g)) if cfg.get("attn_gate") else (lambda o, g: o)

    def flash_case(name, sfx, t, pool, norig):
        sfx += tag
        AT = f"tensor<{2 * pool * width}xf16>"
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("f_q{sfx}.npy") : tensor<{t}x{QD}xf32>
  %g = check.file.read.npy path("f_g{sfx}.npy") : tensor<{t}x{QD}xf32>
  %info = check.file.read.npy path("f_info{sfx}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("f_orig{sfx}.npy") : tensor<{norig}xi32>
  %arena = check.file.read.npy path("f_arena{sfx}.npy") : {AT}
  %e = check.file.read.npy path("f_o{sfx}.npy") : tensor<{t}x{QD}xf32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
{list_launch("%t", t, "%info")}  kernel.launch @{kern}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles, %orig, %arena, %o) : [index](index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{norig}xi32>, {AT}, tensor<{t}x{QD}xf32>)
  check.expect.close actual(%o) expected(%e) atol(4.0e-3) rtol(4.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
"""
    t, ctx = 64, 1024
    P0 = ctx - t; blocks = ctx // 16; pool = ctx
    kk = rng.standard_normal((ctx, KVH, D)).astype(np.float16); vv = rng.standard_normal((ctx, KVH, D)).astype(np.float16)
    arena = np.zeros((2, pool, width), np.float16); arena[0, :, :KVH * D], arena[1, :, :KVH * D] = kk.reshape(ctx, -1), vv.reshape(ctx, -1)
    qq = (rng.standard_normal((t, QH, D)) * 2.5).astype(np.float32); gg = rng.standard_normal((t, QH, D)).astype(np.float32)
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    info = np.zeros((t, 4), np.int32); info[:, 1] = P0 + np.arange(t); info[:, 2] = 1
    qd = qq.astype(np.float16).astype(np.float64)
    o = gated(flash_ref(qd, kk, vv, info[:, 1]), gg)
    QD = QH * D
    ow = None
    if WIN:   # sliding layers: key j visible from position p when p - WIN < j <= p (llama.cpp LLAMA_SWA_TYPE_STANDARD)
        ow = gated(flash_ref(qd, kk, vv, info[:, 1], WIN), gg)
        save("f_ow" + tag, ow.reshape(t, QD).astype(np.float32))
    for n, a in [("f_arena", arena.reshape(-1)), ("f_q", qq.reshape(t, QD)), ("f_g", gg.reshape(t, QD)), ("f_orig", orig),
                 ("f_info", info), ("f_o", o.reshape(t, QD).astype(np.float32))]:
        save(n + tag, a)
    # Two rows in one prefill: row 1 at tokens 0-39 (positions 984-1023), row 0 (the keys above) at tokens 40-111
    # (positions 952-1023). flash2 must compute the tiles at positions 992 and 1008 of row 1 (tokens 8-39) and
    # 960-1008 of row 0 (tokens 48-111), whichever tiles share its workgroups (gen_flash2.py TS), and leave the
    # heads (tokens 0-7, 40-47: the listed fallback's) untouched.
    tm = 112; k2 = rng.standard_normal((2, ctx, KVH, D)).astype(np.float16)
    arena_m = np.zeros((2, 2 * pool, width), np.float16); arena_m[:, :pool] = arena; arena_m[:, pool:, :KVH * D] = k2.reshape(2, ctx, -1)
    orig_m = np.zeros(20 + 2 * blocks, np.int32); orig_m[8] = 80; orig_m[18] = 80 + 4 * blocks
    orig_m[20:] = np.arange(2 * blocks)
    row = (np.arange(tm) < 40).astype(np.int32)
    pos = np.where(row == 1, ctx - 40, ctx - tm) + np.arange(tm)
    info_m = np.zeros((tm, 4), np.int32); info_m[:, 0] = row; info_m[:, 1] = pos; info_m[:, 2] = 1
    qm = (rng.standard_normal((tm, QH, D)) * 2.5).astype(np.float32); gm = rng.standard_normal((tm, QH, D)).astype(np.float32)
    qmd = qm.astype(np.float16).astype(np.float64); om = np.zeros((tm, QH, D))
    for r, kr, vr in ((0, kk, vv), (1, k2[0], k2[1])):
        sel = row == r; om[sel] = gated(flash_ref(qmd[sel], kr, vr, pos[sel]), gm[sel])
    om[~covered_tokens(info_m)] = 0
    for n, a in [("f_arena_m", arena_m.reshape(-1)), ("f_q_m", qm.reshape(tm, QD)), ("f_g_m", gm.reshape(tm, QD)),
                 ("f_orig_m", orig_m), ("f_info_m", info_m), ("f_o_m", om.reshape(tm, QD).astype(np.float32))]:
        save(n + tag, a)
    cases.append(flash_case(f"flash_prefill_rows{tag}", "_m", tm, 2 * pool, len(orig_m)))
    cases.append(flash_case(f"flash_prefill{tag}", "", t, pool, len(orig)))
    if ow is not None:
        cases.append(cases[-1].replace(f"@flash_prefill{tag} {{", f"@flash_prefill_window{tag} {{").replace("%sliding = check.literal value(0)", "%sliding = check.literal value(1)")
                     .replace(f'path("f_o{tag}.npy")', f'path("f_ow{tag}.npy")'))


DEEP_CASES = []
if os.environ.get("FLASH_TESTS", "1") == "1" and not cfg.get("attn_sinks") and (not WIN or not cfg.get("head_dim_swa")):
    flash_cases("g_attention_flash2", D, KVH, KVH * D, D ** -0.5, WIN)
    DEEP = flash2_deep_from(cfg)
    # Epochs of several rows at chosen positions, over 3 rows' aliased 1024-key arenas (page b of a row maps to its
    # arena page b % 64, so key j of a row is that row's key j % 1024 and a position p sees key k (p - k) // 1024 + 1
    # times): the reference of a flash2 / listed fallback result at deep positions without a deep arena.
    SENT = 7.0
    ctx_a = 2 * 1024 + (max(DEEP, 1024) // 1024) * 1024; blk_a = ctx_a // 16; pool_a = 3 * 1024
    arena_a = rng.standard_normal((2, pool_a, KVH, D)).astype(np.float16)
    orig_a = np.zeros(30 + 3 * blk_a, np.int32)
    for r in range(3):
        orig_a[10 * r + 8] = 4 * (30 + r * blk_a)
        orig_a[30 + r * blk_a:30 + (r + 1) * blk_a] = r * 64 + np.arange(blk_a) % 64
    save("f_arena_a", arena_a.reshape(-1)); save("f_orig_a", orig_a)

    def epoch_info(spans):
        """info rows of an epoch: SPANS = [(row, first position, tokens)]; a row of None is dead padding."""
        rows = []
        for r, p, n in spans:
            rows += [(0, 0, 0)] * n if r is None else [(r, p + i, 1) for i in range(n)]
        pad = -len(rows) % 16
        return np.array(rows + [(0, 0, 0)] * pad, np.int32).reshape(-1, 3)

    def aliased_ref(q, info, win=0):
        """float64 attention (before the gate) of every live token of INFO (q: [t, QH, D]) over the aliased arenas."""
        o = np.zeros(q.shape)
        for i in np.flatnonzero(info[:, 2]):
            r, p = info[i, 0], info[i, 1]
            kk, vv = arena_a[0, r * 1024:(r + 1) * 1024], arena_a[1, r * 1024:(r + 1) * 1024]
            k_ = np.arange(1024)
            mult = (p - k_) // 1024 + 1                       # copies of key k at positions <= p
            if win: mult = np.maximum(0, (p - k_) // 1024 + 1) - np.maximum(0, (p - win - k_) // 1024 + 1)
            for hh in range(QH):
                kv = hh // (QH // KVH); sc = kk[:, kv].astype(np.float64) @ q[i, hh] * scale_a
                w = np.exp(sc - sc.max()) * mult
                o[i, hh] = (w / w.sum()) @ vv[:, kv].astype(np.float64)
        return o
    scale_a = D ** -0.5
    AA = f"tensor<{2 * pool_a * KVH * D}xf16>"; OA = f"tensor<{len(orig_a)}xi32>"

    def epoch_case(name, info3, q, g, expect, sliding=0, kerns=("g_attention_flash2",)):
        """A prefill epoch: the work lists, the flash kernels KERNS, and the output compared with EXPECT (flash-only
        rows: the sentinel / zero where the fallback's tokens are left alone)."""
        t = len(info3); QD = QH * D
        info = np.zeros((t, 4), np.int32); info[:, :3] = info3
        save(f"fa_info_{name}", info); save(f"fa_q_{name}", q.reshape(t, QD)); save(f"fa_g_{name}", g.reshape(t, QD))
        save(f"fa_e_{name}", expect.reshape(t, QD).astype(np.float32))
        OT = f"tensor<{t}x{QD}xf32>"
        launch = "".join(f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %g, %info, %tiles, %orig, %arena, %o) : [index](index, "
                         f"index, i32, index, index, {OT}, {OT}, tensor<{t}x4xi32>, tensor<{t}xi32>, {OA}, {AA}, {OT})\n" for k in kerns)
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %q = check.file.read.npy path("fa_q_{name}.npy") : {OT}
  %g = check.file.read.npy path("fa_g_{name}.npy") : {OT}
  %info = check.file.read.npy path("fa_info_{name}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
  %e = check.file.read.npy path("fa_e_{name}.npy") : {OT}
  %o = check.generate.fill value({SENT}) : {OT}
{list_launch("%t", t, "%info")}{launch}  check.expect.close actual(%o) expected(%e) atol(4.0e-3) rtol(4.0e-3) nan(different) : {OT}
  check.return
}}
"""
    if DEEP:   # depth dispatch (gen_flash2.py): which kernel computes which tile, and that the pair is exact
        # Three rows in one prefill, positions chosen so the 16-token tiles (position // 16 = tile number T) are:
        # row 1: an 8-token head, tiles D0 .. D0 + 3 (two deep pairs, D0 = DEEP / 16 + 64), a 5-token tail;
        # row 2: a 3-token head, T0 - 2 .. T0 + 2 (T0 = DEEP / 16: the pair below it is one-tile, T0 / T0 + 1 deep,
        #   T0 + 2 alone with a 5-token tail);
        # row 0: tiles T0 + 65 (alone: its partner T0 + 64 is not in the span), T0 + 66, T0 + 67 (deep);
        # plus dead padding. The deep and one-tile kernels each write only their own pairs.
        T0 = DEEP // 16; assert T0 % 2 == 0
        spans = [(1, 16 * (T0 + 64) - 8, 8 + 64 + 5), (2, 16 * (T0 - 2) - 3, 3 + 80 + 5), (0, 16 * (T0 + 65), 48), (None, 0, 11)]
        info_d = epoch_info(spans)
        qd_ = (rng.standard_normal((len(info_d), QH, D)) * 2.5).astype(np.float32); gd_ = rng.standard_normal(qd_.shape).astype(np.float32)
        o_d = aliased_ref(qd_.astype(np.float16).astype(np.float64), info_d)
        if cfg.get("attn_gate"):
            o_d = o_d * gate_mul(gd_)
        starts = set(tile_starts(info_d)); deep_tok = np.zeros(len(info_d), bool); one_tok = np.zeros(len(info_d), bool)
        for s in starts:
            p = info_d[s, 1]; odd = (p // 16) % 2; partner = s - 16 if odd else s + 16
            pair = partner in starts and info_d[partner, 0] == info_d[s, 0] and info_d[partner, 1] == p + (-16 if odd else 16)
            (deep_tok if pair and p - 16 * odd >= DEEP else one_tok)[s:s + 16] = True
        assert deep_tok.sum() == 16 * 4 + 16 * 2 + 16 * 2 and one_tok.sum() == 16 * 3 + 16 * 1, (deep_tok.sum(), one_tok.sum())
        for name, kerns, mask in (("both", ("g_attention_flash2", "g_attention_flash2_deep"), deep_tok | one_tok),
                                  ("one", ("g_attention_flash2",), one_tok), ("deep", ("g_attention_flash2_deep",), deep_tok)):
            DEEP_CASES.append(epoch_case(f"flash_prefill_deep_{name}", info_d, qd_, gd_, np.where(mask[:, None, None], o_d, SENT), 0, kerns))

    # Batch invariance: one span (X, row 0) attended alone and packed at other offsets of an epoch between other rows'
    # spans must give bit-identical outputs through the prefill path's choice of kernel per token (work lists, then
    # flash2 over the split-K result of every token, as the listed fallback leaves the tokens flash2 does not take;
    # loom-test cannot dispatch the listed kernels from a tensor count). X's positions start at 5 mod 16, and at the
    # deep boundary when there is one.
    COPY_ROWS = """
// Test helper: dst[r] = src[skip + r] for r < rows (F32 rows of `width`).
kernel.def export("test_copy_rows") @test_copy_rows(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %skip_arg: index, %src_rows_arg: index, %src: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 1, 1048576)] : index
  %src_rows = index.assume %src_rows_arg [range(%src_rows_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %src_view = buffer.view %src[%zero] : buffer -> view<[%src_rows]x[%width]xf32>
  %dst_view = buffer.view %dst[%zero] : buffer -> view<[%rows]x[%width]xf32>
  %skip = index.assume %skip_arg [range(%skip_arg, 0, 8191)] : index
  %src_row_value = index.add %skip, %row : index
  %src_row = index.assume %src_row_value [range(%src_row_value, 0, 8191), lt(%src_row_value, %src_rows)] : index
  scf.for %c = [%lane to %width step %c256] {
    %col = index.assume %c [lt(%c, %width)] : index
    %v = view.load %src_view[%src_row, %col] : view<[%src_rows]x[%width]xf32> -> f32
    view.store %v, %dst_view[%row, %col] : f32, view<[%rows]x[%width]xf32>
  }
  kernel.return
}
"""

    def invariance_case(sliding, start=5):   # start: X's first position mod 16, or 'zero' (a prompt's own start)
        n, QD = 100, QH * D
        p0 = 0 if start == 'zero' else (DEEP - 64 if DEEP else 896) + start
        x_q = (rng.standard_normal((n, QH, D)) * 2.5).astype(np.float32); x_g = rng.standard_normal((n, QH, D)).astype(np.float32)
        packings = [(0, 0), (7, 14), (19, 1), (80, 0), (37, 21)]   # tokens of other rows before / after X
        text, ref, t_0 = "", None, None
        for k, (a, b) in enumerate(packings):
            info3 = epoch_info([(1, 333, a), (0, p0, n), (2, 5 + 16 * a, b)]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = (rng.standard_normal((t, QH, D)) * 2.5).astype(np.float32); g = rng.standard_normal((t, QH, D)).astype(np.float32)
            q[a:a + n], g[a:a + n] = x_q, x_g
            if k == 0:
                ref = aliased_ref(q.astype(np.float16).astype(np.float64), info, WIN if sliding else 0)[:n]
                ref = ref * gate_mul(x_g) if cfg.get("attn_gate") else ref
                save(f"fi_ref{sliding}_{start}", ref.reshape(n, QD).astype(np.float32))
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fi_{nm}{sliding}_{start}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; XT = f"tensor<{n}x{QD}xf32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %skip{k} = check.literal value({a}) : index
  %q{k} = check.file.read.npy path("fi_q{sliding}_{start}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fi_g{sliding}_{start}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fi_info{sliding}_{start}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  %x{k} = check.generate.fill value(0.0) : {XT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
  kernel.launch @test_copy_rows[%nx](%nx, %wd, %skip{k}, %t{k}, %o{k}, %x{k}) : [index](index, index, index, index, {OT}, {XT})
"""
            if k:
                text += f"  check.expect.close actual(%x{k}) expected(%x0) atol(0.0) rtol(0.0) nan(different) : {XT}\n"
        XT = f"tensor<{n}x{QD}xf32>"
        check = f"  %ref = check.file.read.npy path(\"fi_ref{sliding}_{start}.npy\") : {XT}\n  check.expect.close actual(%x0) expected(%ref) atol(4.0e-3) rtol(4.0e-3) nan(different) : {XT}\n" if not sliding else ""
        return f"""check.case public @flash_batch_invariant{'_window' if sliding else ''}_s{start} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %nx = check.literal value({n}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}{check}  check.return
}}
"""
    def order_case(sliding):
        """Three prompts of unequal length, each from position 0 (rows 0-2), packed in every order: each prompt's output
        must be the same in all six epochs (the situation of concurrent requests in one prefill epoch)."""
        lens, QD = (156, 190, 287), QH * D
        qs = [(rng.standard_normal((n, QH, D)) * 2.5).astype(np.float32) for n in lens]
        gs = [rng.standard_normal((n, QH, D)).astype(np.float32) for n in lens]
        import itertools
        text = ""
        for k, order in enumerate(itertools.permutations(range(3))):
            info3 = epoch_info([(i, 0, lens[i]) for i in order]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = (rng.standard_normal((t, QH, D)) * 2.5).astype(np.float32); g = rng.standard_normal((t, QH, D)).astype(np.float32)
            at, off = {}, 0
            for i in order:
                at[i] = off; q[off:off + lens[i]], g[off:off + lens[i]] = qs[i], gs[i]; off += lens[i]
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fo_{nm}{sliding}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %q{k} = check.file.read.npy path("fo_q{sliding}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fo_g{sliding}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fo_info{sliding}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
"""
            for i in range(3):
                XT = f"tensor<{lens[i]}x{QD}xf32>"
                text += f"""  %skip{k}_{i} = check.literal value({at[i]}) : index
  %x{k}_{i} = check.generate.fill value(0.0) : {XT}
  kernel.launch @test_copy_rows[%nx{i}](%nx{i}, %wd, %skip{k}_{i}, %t{k}, %o{k}, %x{k}_{i}) : [index](index, index, index, index, {OT}, {XT})
"""
                if k:
                    text += f"  check.expect.close actual(%x{k}_{i}) expected(%x0_{i}) atol(0.0) rtol(0.0) nan(different) : {XT}\n"
        return f"""check.case public @flash_batch_invariant_order{'_window' if sliding else ''} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %nx0 = check.literal value({lens[0]}) : index
  %nx1 = check.literal value({lens[1]}) : index
  %nx2 = check.literal value({lens[2]}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}  check.return
}}
"""
    cases.append(COPY_ROWS)
    # Which runs reach the flash kernels: a 100-token run at an unaligned position (partial head and tail blocks), a 9-token
    # run (the shortest that qualifies) and an 8-token one (a verify span at most: stays on the split-K fallback), over
    # padding. The flash and partial kernels fill exactly the tokens of runs of 9 or more.
    info_r = epoch_info([(1, 301, 100), (2, 77, 8), (0, 1013, 9), (2, 400, 8), (None, 0, 11)])
    q_r = (rng.standard_normal((len(info_r), QH, D)) * 2.5).astype(np.float32); g_r = rng.standard_normal(q_r.shape).astype(np.float32)
    o_r = aliased_ref(q_r.astype(np.float16).astype(np.float64), info_r)
    if cfg.get("attn_gate"):
        o_r = o_r * gate_mul(g_r)
    info_r4 = np.zeros((len(info_r), 4), np.int32); info_r4[:, :3] = info_r
    cases.append(epoch_case("flash_prefill_runs", info_r, q_r, g_r, np.where(flash_covered(info_r4)[:, None, None], o_r, SENT), 0,
                            ("g_attention_flash2", "g_attention_flash2_partial")))
    def cut_case(sliding, cut):
        """One prompt (row 1, positions 0..n-1) attended in one epoch, and as two epochs cut at position CUT (the scheduler cuts
        a prefill wherever its budget ends): every token's result is bit-identical. A cut leaves partial 16-token tiles,
        which the partial kernel computes with the bits of the whole tile (a run of 9 or more tokens is cut-invariant)."""
        n, QD = 100, QH * D
        x_q = (rng.standard_normal((n, QH, D)) * 2.5).astype(np.float32); x_g = rng.standard_normal((n, QH, D)).astype(np.float32)
        text = ""
        for k, (lo, hi) in enumerate(((0, n), (0, cut), (cut, n))):
            info3 = epoch_info([(1, lo, hi - lo)]); t = len(info3)
            info = np.zeros((t, 4), np.int32); info[:, :3] = info3
            q = np.zeros((t, QH, D), np.float32); g = np.zeros((t, QH, D), np.float32)
            q[:hi - lo], g[:hi - lo] = x_q[lo:hi], x_g[lo:hi]
            for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
                save(f"fc_{nm}{sliding}_{cut}_{k}", arr)
            OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"
            text += f"""  %t{k} = check.literal value({t}) : index
  %q{k} = check.file.read.npy path("fc_q{sliding}_{cut}_{k}.npy") : {OT}
  %g{k} = check.file.read.npy path("fc_g{sliding}_{cut}_{k}.npy") : {OT}
  %info{k} = check.file.read.npy path("fc_info{sliding}_{cut}_{k}.npy") : {IT}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  kernel.launch @g_attention_split[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t{k}](%t{k}, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch(f"%t{k}", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t{k}](%t{k}, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
"""
        for nm, k, skip, rows in (("a", 1, 0, cut), ("b", 2, 0, n - cut)):   # the cut epochs' rows against the one epoch's
            XT = f"tensor<{rows}x{QD}xf32>"; OT0 = f"tensor<{len(epoch_info([(1, 0, n)]))}x{QD}xf32>"
            OTk = f"tensor<{len(epoch_info([(1, 0, cut if k == 1 else n - cut)]))}x{QD}xf32>"
            text += f"""  %nx{nm} = check.literal value({rows}) : index
  %skip0{nm} = check.literal value({0 if nm == 'a' else cut}) : index
  %skipk{nm} = check.literal value(0) : index
  %xf{nm} = check.generate.fill value(0.0) : {XT}
  %xc{nm} = check.generate.fill value(1.0) : {XT}
  kernel.launch @test_copy_rows[%nx{nm}](%nx{nm}, %wd, %skip0{nm}, %t0, %o0, %xf{nm}) : [index](index, index, index, index, {OT0}, {XT})
  kernel.launch @test_copy_rows[%nx{nm}](%nx{nm}, %wd, %skipk{nm}, %t{k}, %o{k}, %xc{nm}) : [index](index, index, index, index, {OTk}, {XT})
  check.expect.close actual(%xc{nm}) expected(%xf{nm}) atol(0.0) rtol(0.0) nan(different) : {XT}
"""
        return f"""check.case public @flash_cut_invariant{'_window' if sliding else ''}_c{cut} {{
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
  %arena = check.file.read.npy path("f_arena_a.npy") : {AA}
{text}  check.return
}}
"""
    def masked_case(p0, n, tag, compare=None, diff_from=None):
        """One run (row 1, positions p0..p0+n-1) attended over two arenas that differ only in row 1's keys and values past its
        last position (finite values): the outputs are bit-identical, so what a partial tile reads past the run (stale memory,
        or the real keys of a later token that a whole tile of the uncut run reads) never reaches the result."""
        QD = QH * D
        last = 1024 + (diff_from if diff_from is not None else p0 + n)   # row 1's first arena slot that differs
        ab = arena_a.copy(); ab[:, last:2 * 1024] = (rng.standard_normal(ab[:, last:2 * 1024].shape) * 3).astype(np.float16)
        save(f"f_arena_m{tag}", ab.reshape(-1))
        info3 = epoch_info([(1, p0, n)]); t = len(info3)
        cmp_n = compare or n   # rows compared: the first CMP_N tokens
        info = np.zeros((t, 4), np.int32); info[:, :3] = info3
        q = np.zeros((t, QH, D), np.float32); g = np.zeros((t, QH, D), np.float32)
        q[:n] = (rng.standard_normal((n, QH, D)) * 2.5).astype(np.float32); g[:n] = rng.standard_normal((n, QH, D)).astype(np.float32)
        for nm, arr in (("info", info), ("q", q.reshape(t, QD)), ("g", g.reshape(t, QD))):
            save(f"fm_{nm}_{tag}", arr)
        OT = f"tensor<{t}x{QD}xf32>"; IT = f"tensor<{t}x4xi32>"; PT = f"tensor<{t * QH * 64 * D}xf32>"; MT = f"tensor<{t * QH * 64 * 2}xf32>"; XT = f"tensor<{cmp_n}x{QD}xf32>"
        text = ""
        for k in (0, 1):
            text += f"""  %q{k} = check.file.read.npy path("fm_q_{tag}.npy") : {OT}
  %g{k} = check.file.read.npy path("fm_g_{tag}.npy") : {OT}
  %info{k} = check.file.read.npy path("fm_info_{tag}.npy") : {IT}
  %arena{k} = check.file.read.npy path("{'f_arena_a' if k == 0 else 'f_arena_m' + tag}.npy") : {AA}
  %o{k} = check.generate.fill value(0.0) : {OT}
  %pacc{k} = check.generate.fill value(0.0) : {PT}
  %pml{k} = check.generate.fill value(0.0) : {MT}
  %x{k} = check.generate.fill value({k}.0) : {XT}
  kernel.launch @g_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q{k}, %info{k}, %orig, %arena{k}, %pacc{k}, %pml{k}) : [index](index, index, i32, index, index, {OT}, {IT}, {OA}, {AA}, {PT}, {MT})
  kernel.launch @g_attention_combine[%t](%t, %sliding, %info{k}, %pacc{k}, %pml{k}, %g{k}, %o{k}) : [index](index, i32, {IT}, {PT}, {MT}, {OT}, {OT})
{list_launch("%t", t, f"%info{k}", k)}  kernel.launch @g_attention_flash2[%t](%t, %layer, %sliding, %ctx, %pool, %q{k}, %g{k}, %info{k}, %tiles{k}, %orig, %arena{k}, %o{k}) : [index](index, index, i32, index, index, {OT}, {OT}, {IT}, tensor<{t}xi32>, {OA}, {AA}, {OT})
  kernel.launch @test_copy_rows[%nx](%nx, %wd, %skip, %t, %o{k}, %x{k}) : [index](index, index, index, index, {OT}, {XT})
"""
        return f"""check.case public @flash_masked_keys_{tag} {{
  %t = check.literal value({t}) : index
  %nx = check.literal value({cmp_n}) : index
  %skip = check.literal value(0) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({ctx_a}) : index
  %pool = check.literal value({pool_a}) : index
  %wd = check.literal value({QD}) : index
  %orig = check.file.read.npy path("f_orig_a.npy") : {OA}
{text}  check.expect.close actual(%x1) expected(%x0) atol(0.0) rtol(0.0) nan(different) : {XT}
  check.return
}}
"""
    cases += [masked_case(301, 100, "p301"), masked_case(0, 53, "p0"), masked_case(40, 47, "p40"),
              # inside a whole tile: token 304 (the tile's first) must not see the V of tokens 305-335
              masked_case(304, 32, "whole", compare=1, diff_from=305)]
    cases += [cut_case(s, c) for s in ((0, 1) if WIN else (0,)) for c in (53, 48, 75)]   # cuts inside a tile / on a tile boundary / in a later tile
    # Keys past a run's last position are not written yet: stale memory, possibly NaN. A partial tail tile must not let them
    # reach the output (0 * NaN): the run (row 1, positions 301-400) ends one token into a block, over an arena whose row-1
    # keys and values past position 400 are NaN.
    arena_nan = arena_a.copy(); arena_nan[:, 1024 + 401:2 * 1024] = np.nan
    save("f_arena_nan", arena_nan.reshape(-1))
    info_n = epoch_info([(1, 301, 100), (None, 0, 12)])
    q_n = (rng.standard_normal((len(info_n), QH, D)) * 2.5).astype(np.float32); g_n = rng.standard_normal(q_n.shape).astype(np.float32)
    o_n = aliased_ref(q_n.astype(np.float16).astype(np.float64), info_n)
    if cfg.get("attn_gate"):
        o_n = o_n * gate_mul(g_n)
    cases.append(epoch_case("flash_prefill_stale", info_n, q_n, g_n, np.where((np.arange(len(info_n)) < 100)[:, None, None], o_n, SENT), 0,
                            ("g_attention_flash2", "g_attention_flash2_partial")).replace("f_arena_a.npy", "f_arena_nan.npy"))
    cases += [invariance_case(s, st) for s in ((0, 1) if WIN else (0,)) for st in (5, 0, 'zero')]
    cases += [order_case(s) for s in ((0, 1) if WIN else (0,))]

# 6. MoE (gen_moe.py) on real tensors, one layer per expert-down format: the decode chain (router -> top-k ->
# gate/up -> down -> combine, plus the prefill router with padding tokens) and the prefill chain (prefill router ->
# bucket by expert -> grouped WMMA gate/up GEMM -> tile row scale -> grouped down GEMM -> combine of the sorted rows),
# both with the shared experts' output already in y (scaled by the Qwen shared-expert gate when the model has one).
if cfg.get("moe") and os.environ.get("MOE_TESTS", "1") == "1":
    M = cfg["moe"]; E_, KU, FE = M["experts"], M["used"], M["ffn"]; R = int(os.environ["MOE_R"]) if os.environ.get("MOE_R") else 8   # gen_llm._moe_rows_per_workgroup's rule:
    while not os.environ.get("MOE_R") and R > 2 and KU * FE // R < 3000 and FE % (R // 2) == 0 and H % (R // 2) == 0:
        R //= 2
    SHG, ACC = bool(M.get("shared_gate")), bool(M.get("shared_ffn"))
    # Gemma 4: gate and up fused in one tensor (each expert's gate rows, then its up rows), GEGLU, and a per-expert
    # output scale folded into the combine weights (g_moe_wscale, gemma4 example)
    FUSED, DSC = bool(M.get("gate_up_fused")), bool(M.get("down_scale"))
    GN, UN = ("ffn_gate_up_exps.weight",) * 2 if FUSED else ("ffn_gate_exps.weight", "ffn_up_exps.weight")
    def deq3(name):
        tt = T[name]; return dequantize(np.asarray(tt.data), tt.tensor_type).reshape(E_, int(tt.shape[1]), int(tt.shape[0]))
    def f32w(name):   # f32 or bf16 tensor -> (f32 values, the raw array the kernel reads)
        tt = T[name]; bf = tt.tensor_type.name == "BF16"
        v = (np.asarray(tt.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32) if bf else np.asarray(tt.data, np.float32)
        return v.reshape(-1), (np.asarray(tt.data).view(np.int8).reshape(-1) if bf else v.reshape(-1).astype(np.float32))
    def route_ref(hx, Wr, bias):
        logit = hx.astype(np.float64) @ Wr.T.astype(np.float64)
        if M["gating"] == 3:   # SOFTMAX_WEIGHT: the router bias is part of the logits; weights = softmax over the k picked
            logit = logit + bias; prob = logit
        elif M["gating"] == 2:
            prob = 1 / (1 + np.exp(-logit))
        else:
            ex = np.exp(logit - logit.max(-1, keepdims=True)); prob = ex / ex.sum(-1, keepdims=True)
        sel = prob + (bias if M["gating"] != 3 else 0)
        ids = np.argsort(-sel, -1, kind="stable")[:, :KU].astype(np.int32)
        wts = np.take_along_axis(prob, ids, -1)
        if M["gating"] == 3:
            wts = np.exp(wts - wts.max(-1, keepdims=True)); wts = wts / wts.sum(-1, keepdims=True)
        if M["norm_weights"]:
            wts = wts / np.maximum(wts.sum(-1, keepdims=True), 6.103515625e-05)
        wts = wts * M.get("scale", 1.0)
        ss = np.sort(sel, -1)[:, ::-1]
        rel = (ss[:, KU - 1] - ss[:, KU]) / np.maximum(np.abs(ss[:, KU - 1]), 1e-30)   # k-th vs (k+1)-th, relative
        return ids, wts, rel
    def clear_tokens(t):
        """t random rows whose k-th and (k+1)-th scores differ by > 0.2 %: f32 kernels pick the same experts as the
        f64 reference (softmax over 256 experts leaves near-ties in many random rows)."""
        hx = rng.standard_normal((40 * t, H)).astype(np.float32)
        _, _, rel = route_ref(hx, Wr, bias)
        keep = np.flatnonzero(rel > 2e-3)[:t]
        assert len(keep) == t, f"only {len(keep)} of {40 * t} random rows have a clear top-{KU}"
        return hx[keep]
    EB = bool(M.get("expert_bias")); OAI = M.get("act") == "swiglu_oai"
    def f16_rows(x):   # g_row_scale_f16: each row scaled by a power of two into F16 range, rounded to F16, scaled back
        e = np.clip(np.frexp(np.abs(x).max(-1, keepdims=True))[1] - 1 - 13, 0, 100).astype(np.float64)
        return (x * 2.0 ** -e).astype(np.float16).astype(np.float64) * 2.0 ** e
    def experts_ref(hx, ids, wts, Wg, Wu, Wd, bg=None, bu=None, bd=None, f16=False, q8=False):
        """f16: the prefill GEMMs' activation precision (hidden rows and expert activations rounded to F16 by the row
        scale kernels), so the reference differs from the kernels only by summation order, not by the rounding the
        design chooses (a cancelling sum of large expert outputs otherwise shows that rounding as an error)."""
        y = np.zeros((len(hx), H))
        if f16: hx = f16_rows(hx.astype(np.float64))
        if q8: hx = q8_ref(hx.astype(np.float32)).astype(np.float64)   # int8 expert matvecs (gen_llm MOE_Q8): h and the gate/up output are Q8_1-rounded
        for i in range(len(hx)):
            for k in range(KU):
                e = ids[i, k]; g = Wg[e] @ hx[i]; u = Wu[e] @ hx[i]
                if EB: g, u = g + bg[e], u + bu[e]
                if OAI:   # ggml_swiglu_oai: x = min(g, limit), y = clamp(u, -limit, limit), x sigmoid(alpha x) (y + 1)
                    lim, al = M.get("swiglu_limit", 7.0), M.get("swiglu_alpha", 1.702)
                    xg = np.minimum(g, lim); a = xg / (1 + np.exp(-al * xg)) * (np.clip(u, -lim, lim) + 1)
                else:
                    a = ffn_act(g) * u
                if f16: a = f16_rows(a)
                if q8: a = q8_ref(a.astype(np.float32)[None])[0].astype(np.float64)
                y[i] += wts[i, k] * (Wd[e] @ a + (bd[e] if EB else 0))
        return y
    done = set()
    for li in range(M["leading_dense"], cfg["layers"]):
        b = f"blk.{li}."; fd = T[b + "ffn_down_exps.weight"].tensor_type.name.lower(); fg = T[b + GN].tensor_type.name.lower()
        fu = T[b + UN].tensor_type.name.lower(); gun = (fg if fg == fu else f"{fg}_{fu}") + ("_fused" if FUSED else "")   # gate+up formats (gen_moe)
        if (fd, gun) in done: continue
        done.add((fd, gun))
        MQ = (ACT_Q8 and os.environ.get("MOE_Q8", "1") == "1" and fg == fu and fg in IQ_FMTS and fd in IQ_FMTS
              and H // 32 <= 1024 and FE // 32 <= 1024 and not EB)   # gen_llm.moe_iq
        # gen_llm.moe_iq also needs the router input as the experts' input (gemma4's experts read %h2): the package says which it built
        MQ = MQ and (_pkg_llm_text() is None or f'"g_moe_gu_{gun}_q8_k{H}_' in _pkg_llm_text())
        Wr, wr_raw = f32w(b + "ffn_gate_inp.weight"); Wr = Wr.reshape(E_, H)
        bias = (np.asarray(T[b + "exp_probs_b.bias"].data, np.float32) if M["probs_bias"] else
                np.asarray(T[b + "ffn_gate_inp.bias"].data, np.float32) if M.get("router_bias") else np.zeros(E_, np.float32))
        ebias = {p: np.asarray(T[f"{b}ffn_{p}_exps.bias"].data, np.float32).reshape(E_, -1) for p in ("gate", "up", "down")} if EB else {}
        Wg, Wu, Wd = deq3(b + GN), deq3(b + UN), deq3(b + "ffn_down_exps.weight")
        if FUSED:
            Wg, Wu = Wg[:, :FE], Wu[:, FE:]
        dsc = np.asarray(T[b + "ffn_down_exps.scale"].data, np.float32).reshape(-1) if DSC else np.ones(E_, np.float32)
        if SHG:
            Wsg, wsg_raw = f32w(b + "ffn_gate_inp_shexp.weight"); sty = T[b + "ffn_gate_inp_shexp.weight"].tensor_type.name.lower()
        tag = f"m{li}"
        for n, a in ([(tag + "_wr", wr_raw), (tag + "_b", bias), (tag + "_wg", raw(b + GN)),
                      (tag + "_wu", raw(b + UN)), (tag + "_wd", raw(b + "ffn_down_exps.weight"))] + ([(tag + "_wsg", wsg_raw)] if SHG else [])
                     + ([(tag + "_dsc", dsc)] if DSC else []) + [(f"{tag}_b{p[0]}", v.reshape(-1)) for p, v in ebias.items()]):
            save(n, a)
        routed_scale = {}   # sfx -> mean |expected y| of the chain
        def chain(t, sfx):
            """Inputs + reference of a t-token chain: h, y0 (shared output in y), ids/wts, the expected y."""
            hx = clear_tokens(t)
            ids, wts, rel = route_ref(hx, Wr, bias)
            # The prefill chain starts from y = 0 (the decode chain and the combine test cover the shared-expert sum): the routed
            # experts' output alone is then the whole expected y, and the check below is relative to its size. With the
            # shared output in y (0.1 per element) the tolerance was 100x the routed output's mean (3e-5 on Flint):
            # a chain that dropped every expert row passed.
            y0 = (rng.standard_normal((t, H)) * 0.1).astype(np.float32) if ACC and sfx != "_p" else np.zeros((t, H), np.float32)
            sgv = 1 / (1 + np.exp(-(hx.astype(np.float64) @ Wsg.astype(np.float64)))) if SHG else np.ones(t)
            wts_s = wts * dsc[ids]   # the combine weights after g_moe_wscale (DSC)
            yref = sgv[:, None] * y0 + experts_ref(hx, ids, wts_s, Wg, Wu, Wd, ebias.get("gate"), ebias.get("up"), ebias.get("down"), f16=sfx == "_p", q8=MQ and sfx == "")
            for n, a in [("_h", hx), ("_y0", y0), ("_ids", ids), ("_wts", wts.astype(np.float32)), ("_y", yref.astype(np.float32)),
                         ("_sg", sgv.astype(np.float32))] + ([("_wts_s", wts_s.astype(np.float32))] if DSC else []):
                save(tag + sfx + n, a)
            routed_scale[sfx] = float(np.abs(yref).mean())
            print(f"moe test layer {li}{sfx}: t={t} ids[0] {ids[0].tolist()} min relative score gap k/k+1 {rel.min():.3g}")
            return ids, wts
        wr_t, wsg_t = ty(wr_raw), (ty(wsg_raw) if SHG else "")
        gt, dt_ = ty(raw(b + GN)), ty(raw(b + "ffn_down_exps.weight"))
        ut = ty(raw(b + UN))
        EW = "%ewts_s" if DSC else "%ewts"   # the routed weights after wsc
        # DSC: g_moe_wscale scales the routed weights by the experts' down scales before the experts run
        wsc = lambda t: f"""  kernel.launch @g_moe_wscale[%t](%t, %ids, %wts, %dsc) : [index](index, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{E_}xf32>)
""" if DSC else ""
        def gudn(t):
            """The decode expert matvecs of the chain: f32 activations, or (MQ) g_quant_q8 then the int8 kernels."""
            if not MQ:
                return f"""  kernel.launch @g_moe_gu_{gun}_k{H}_r{R}[%nFE, %ta](%nFE, %ta, %ids, %h, %wg, %wu{GUB}, %act) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t}x{H}xf32>, {gt}, {ut}{GUBT}, tensor<{t * KU}x{FE}xf32>)
  kernel.launch @g_moe_dn_{fd}_k{FE}_r{R}[%nH, %ta](%nH, %ta, %ids, %act, %wd{DNB}, %ys) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t * KU}x{FE}xf32>, {dt_}{DNBT}, tensor<{t * KU}x{H}xf32>)
"""
            return f"""  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %hq) : [index, index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x{2 * H}xi8>)
  kernel.launch @g_moe_gu_{gun}_q8_k{H}_r{R}[%nFE, %ta](%nFE, %ta, %ids, %hq, %wg, %wu, %act) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t}x{2 * H}xi8>, {gt}, {ut}, tensor<{t * KU}x{FE}xf32>)
  %actq = check.generate.fill value(0) : tensor<{t * KU}x{2 * FE}xi8>
  kernel.launch @g_quant_q8[%ta, %nFE](%ta, %nFE, %act, %actq) : [index, index](index, index, tensor<{t * KU}x{FE}xf32>, tensor<{t * KU}x{2 * FE}xi8>)
  kernel.launch @g_moe_dn_{fd}_q8_k{FE}_r{R}[%nH, %ta](%nH, %ta, %ids, %actq, %wd, %ys) : [index, index](index, index, tensor<{t}x{KU}xi32>, tensor<{t * KU}x{2 * FE}xi8>, {dt_}, tensor<{t * KU}x{H}xf32>)
"""
        def common(t, sfx):
            return f"""  %t = check.literal value({t}) : index
  %ta = check.literal value({t * KU}) : index
  %nFE = check.literal value({FE}) : index
  %nH = check.literal value({H}) : index
  %h = check.file.read.npy path("{tag}{sfx}_h.npy") : tensor<{t}x{H}xf32>
  %wr = check.file.read.npy path("{tag}_wr.npy") : {wr_t}
  %b = check.file.read.npy path("{tag}_b.npy") : tensor<{E_}xf32>
  %eids = check.file.read.npy path("{tag}{sfx}_ids.npy") : tensor<{t}x{KU}xi32>
  %ewts = check.file.read.npy path("{tag}{sfx}_wts.npy") : tensor<{t}x{KU}xf32>
""" + (f"""  %ewts_s = check.file.read.npy path("{tag}{sfx}_wts_s.npy") : tensor<{t}x{KU}xf32>
  %dsc = check.file.read.npy path("{tag}_dsc.npy") : tensor<{E_}xf32>
""" if DSC else "") + f"""  %wg = check.file.read.npy path("{tag}_wg.npy") : {gt}
  %wu = check.file.read.npy path("{tag}_wu.npy") : {ut}
  %wd = check.file.read.npy path("{tag}_wd.npy") : {dt_}
  %ey = check.file.read.npy path("{tag}{sfx}_y.npy") : tensor<{t}x{H}xf32>
  %y = check.file.read.npy path("{tag}{sfx}_y0.npy") : tensor<{t}x{H}xf32>
  %ids = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
""" + "".join(f"""  %b{p} = check.file.read.npy path("{tag}_b{p}.npy") : tensor<{E_ * (H if p == "d" else FE)}xf32>
""" for p in ("g", "u", "d") if EB) + (f"""  %wsg = check.file.read.npy path("{tag}_wsg.npy") : {wsg_t}
  %esg = check.file.read.npy path("{tag}{sfx}_sg.npy") : tensor<{t}xf32>
  %sg = check.generate.fill value(0.0) : tensor<{t}xf32>
  kernel.launch @g_moe_shared_gate_{sty}[%t](%t, %h, %wsg, %sg) : [index](index, tensor<{t}x{H}xf32>, {wsg_t}, tensor<{t}xf32>)
  check.expect.close actual(%sg) expected(%esg) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}xf32>
""" if SHG else "")
        SGA, SGT = ("%sg, ", f"tensor<{t}xf32>, ") if SHG else ("", "")
        GUB, GUBT = (", %bg, %bu", f", tensor<{E_ * FE}xf32>, tensor<{E_ * FE}xf32>") if EB else ("", "")
        DNB, DNBT = (", %bd", f", tensor<{E_ * H}xf32>") if EB else ("", "")
        # decode chain: 6 tokens (> the prefill router's tokens per workgroup: a full group plus a partial one)
        t = 6; ids, wts = chain(t, "")
        SGT = f"tensor<{t}xf32>, " if SHG else ""
        info_l = np.zeros((t, 4), np.int32); info_l[:, 2] = 1; info_l[2, 2] = 0; info_l[4:, 2] = 0
        save(tag + "_info", info_l); save(tag + "_ids_l", np.where(np.arange(t)[:, None] >= 4, 0, ids).astype(np.int32))
        save(tag + "_wts_l", np.where(np.arange(t)[:, None] >= 4, 0, wts).astype(np.float32))
        cases.append(f"""check.case public @moe_chain_{li} {{
{common(t, "")}  %act = check.generate.fill value(0.0) : tensor<{t * KU}x{FE}xf32>
  %ys = check.generate.fill value(0.0) : tensor<{t * KU}x{H}xf32>
  kernel.launch @g_moe_route[%t](%t, %h, %wr, %b, %ids, %wts) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>)
  %ids_tr = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts_tr = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
  kernel.launch @g_moe_route_tr[%t](%t, %h, %wr, %b, %ids_tr, %wts_tr) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>)
  %info_l = check.file.read.npy path("{tag}_info.npy") : tensor<{t}x4xi32>
  %eids_l = check.file.read.npy path("{tag}_ids_l.npy") : tensor<{t}x{KU}xi32>
  %ewts_l = check.file.read.npy path("{tag}_wts_l.npy") : tensor<{t}x{KU}xf32>
  %ids_l = check.generate.fill value(0) : tensor<{t}x{KU}xi32>
  %wts_l = check.generate.fill value(0.0) : tensor<{t}x{KU}xf32>
  kernel.launch @g_moe_route_tr_live[%t](%t, %h, %wr, %b, %ids_l, %wts_l, %info_l) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{t}x4xi32>)
  check.expect.equal actual(%ids_l) expected(%eids_l) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts_l) expected(%ewts_l) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
{wsc(t)}{gudn(t)}
  kernel.launch @g_moe_combine[%t](%t, %ys, %wts, {SGA}%y) : [index](index, tensor<{t * KU}x{H}xf32>, tensor<{t}x{KU}xf32>, {SGT}tensor<{t}x{H}xf32>)
  check.expect.equal actual(%ids) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.equal actual(%ids_tr) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts_tr) expected(%ewts) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%wts) expected({EW}) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%y) expected(%ey) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
        # prefill chain: 70 live tokens (two 64-row GEMM tiles' worth of rows per busy expert, partial tiles)
        t = 70; chain(t, "_p")
        SGT = f"tensor<{t}xf32>, " if SHG else ""
        ta = t * KU; mt = ta // 64 + E_; mr = mt * 64
        save(tag + "_p_info", np.tile(np.array([0, 0, 1, 0], np.int32), (t, 1)))
        cases.append(f"""check.case public @moe_prefill_{li} {{
{common(t, "_p")}  %info = check.file.read.npy path("{tag}_p_info.npy") : tensor<{t}x4xi32>
  %max_tiles = check.literal value({mt}) : index
  %max_rows = check.literal value({mr}) : index
  %s_h = check.generate.fill value(0.0) : tensor<{t}x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<{t}x{H}xf16>
  %tile_info = check.generate.fill value(0) : tensor<{mt}x2xi32>
  %rowmap = check.generate.fill value(0) : tensor<{mr}xi32>
  %pos = check.generate.fill value(0) : tensor<{ta}xi32>
  %act_sorted = check.generate.fill value(0.0) : tensor<{mr}x{FE}xf32>
  %s_rows = check.generate.fill value(0.0) : tensor<{mr}x2xf32>
  %act16 = check.generate.fill value(0.0) : tensor<{mr}x{FE}xf16>
  %ys_sorted = check.generate.fill value(0.0) : tensor<{mr}x{H}xf32>
  kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, tensor<{t}x{H}xf32>, tensor<{t}x2xf32>, tensor<{t}x{H}xf16>)
  kernel.launch @g_moe_route_tr_live[%t](%t, %h, %wr, %b, %ids, %wts, %info) : [index](index, tensor<{t}x{H}xf32>, {wr_t}, tensor<{E_}xf32>, tensor<{t}x{KU}xi32>, tensor<{t}x{KU}xf32>, tensor<{t}x4xi32>)
{wsc(t)}  kernel.launch @g_moe_bucket[%t](%t, %max_tiles, %info, %ids, %tile_info, %rowmap, %pos) : [index](index, index, tensor<{t}x4xi32>, tensor<{t}x{KU}xi32>, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{ta}xi32>)
  kernel.launch @g_moe_ggu_{gun}_k{H}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, %tile_info, %rowmap, %h16, %s_h, %wg, %wu{GUB}, %act_sorted) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{t}x{H}xf16>, tensor<{t}x2xf32>, {gt}, {ut}{GUBT}, tensor<{mr}x{FE}xf32>)
  kernel.launch @g_row_scale_f16_tiles[%max_rows](%max_rows, %nFE, %act_sorted, %s_rows, %act16, %tile_info) : [index](index, index, tensor<{mr}x{FE}xf32>, tensor<{mr}x2xf32>, tensor<{mr}x{FE}xf16>, tensor<{mt}x2xi32>)
  kernel.launch @g_moe_gdn_{fd}_k{FE}[%max_rows, %nH](%max_rows, %nFE, %nH, %max_rows, %tile_info, %rowmap, %act16, %s_rows, %wd{DNB}, %ys_sorted) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{mr}x{FE}xf16>, tensor<{mr}x2xf32>, {dt_}{DNBT}, tensor<{mr}x{H}xf32>)
  kernel.launch @g_moe_combine_sorted[%t](%t, %max_rows, %ys_sorted, %pos, %wts, {SGA}%y) : [index](index, index, tensor<{mr}x{H}xf32>, tensor<{ta}xi32>, tensor<{t}x{KU}xf32>, {SGT}tensor<{t}x{H}xf32>)
  check.expect.equal actual(%ids) expected(%eids) : tensor<{t}x{KU}xi32>
  check.expect.close actual(%wts) expected({EW}) atol(1.0e-5) rtol(1.0e-4) nan(different) : tensor<{t}x{KU}xf32>
  check.expect.close actual(%y) expected(%ey) atol({0.05 * routed_scale["_p"]:.3g}) rtol(5.0e-2) nan(different) : tensor<{t}x{H}xf32>
  check.return
}}
""")
    # g_row_scale_f16_tiles: g_row_scale_f16 over bucketed expert rows; rows of an unused tile (expert -1) untouched
    rt_x = (rng.standard_normal((128, FE)) * np.where(np.arange(128) % 3 == 0, 1e3, 1e-2)[:, None]).astype(np.float32)
    rt_e = np.clip(np.frexp(np.abs(rt_x).max(1))[1] - 1 - 13, 0, 100)
    rt_s = np.stack([2.0 ** -rt_e, 2.0 ** rt_e], 1).astype(np.float32); rt_s[64:] = 0
    rt_h = (rt_x * rt_s[:, :1]).astype(np.float16)
    save("rt_x", rt_x); save("rt_s", rt_s); save("rt_h", rt_h); save("rt_ti", np.array([[3, 64], [-1, 0]], np.int32))
    cases.append(f"""check.case public @row_scale_f16_tiles {{
  %rows = check.literal value(128) : index
  %k = check.literal value({FE}) : index
  %x = check.file.read.npy path("rt_x.npy") : tensor<128x{FE}xf32>
  %ti = check.file.read.npy path("rt_ti.npy") : tensor<2x2xi32>
  %es = check.file.read.npy path("rt_s.npy") : tensor<128x2xf32>
  %eh = check.file.read.npy path("rt_h.npy") : tensor<128x{FE}xf16>
  %s = check.generate.fill value(0.0) : tensor<128x2xf32>
  %h = check.generate.fill value(0.0) : tensor<128x{FE}xf16>
  kernel.launch @g_row_scale_f16_tiles[%rows](%rows, %k, %x, %s, %h, %ti) : [index](index, index, tensor<128x{FE}xf32>, tensor<128x2xf32>, tensor<128x{FE}xf16>, tensor<2x2xi32>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<128x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<128x{FE}xf16>
  check.return
}}
""")
    # g_moe_combine_sorted alone: padding tokens (every pos -1) and single dead assignments read no expert row
    t, cr = 37, 512
    c_pos = rng.permutation(cr)[:t * KU].astype(np.int32).reshape(t, KU); c_pos[[0, 9]] = -1; c_pos[12, KU - 1] = -1
    c_w, c_sg = rng.random((t, KU)).astype(np.float32), rng.random(t).astype(np.float32)
    c_ys, c_y0 = rng.standard_normal((cr, H)).astype(np.float32), rng.standard_normal((t, H)).astype(np.float32)
    c_e = (c_w[..., None] * np.where(c_pos[..., None] >= 0, c_ys[np.maximum(c_pos, 0)], 0.0)).sum(1)
    c_e += ((c_sg[:, None] if SHG else 1) * c_y0) if ACC else 0
    for n, a in (("pos", c_pos.reshape(-1)), ("w", c_w), ("sg", c_sg), ("ys", c_ys), ("y0", c_y0), ("e", c_e.astype(np.float32))):
        save("cs_" + n, a)
    YT = f"tensor<{t}x{H}xf32>"
    cases.append(f"""check.case public @moe_combine_sorted {{
  %t = check.literal value({t}) : index
  %rows = check.literal value({cr}) : index
  %pos = check.file.read.npy path("cs_pos.npy") : tensor<{t * KU}xi32>
  %wts = check.file.read.npy path("cs_w.npy") : tensor<{t}x{KU}xf32>
  %sg = check.file.read.npy path("cs_sg.npy") : tensor<{t}xf32>
  %ys = check.file.read.npy path("cs_ys.npy") : tensor<{cr}x{H}xf32>
  %e = check.file.read.npy path("cs_e.npy") : {YT}
  %y = {f'check.file.read.npy path("cs_y0.npy") : {YT}' if ACC else f"check.generate.fill value(3.0) : {YT}"}
  kernel.launch @g_moe_combine_sorted[%t](%t, %rows, %ys, %pos, %wts, {"%sg, " if SHG else ""}%y) : [index](index, index, tensor<{cr}x{H}xf32>, tensor<{t * KU}xi32>, tensor<{t}x{KU}xf32>, {f"tensor<{t}xf32>, " if SHG else ""}{YT})
  check.expect.close actual(%y) expected(%e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {YT}
  check.return
}}
""")
import re
def add_partial(c):   # gen_llm.py launches the partial tiles' kernel after every flash launch (the flash_prefill* cases pick their kernels)
    if re.match(r"\s*check\.case public @flash_prefill", c):
        return c
    return re.sub(r"^( *)kernel\.launch @g_attention_flash2\[(.*)$", r"\g<0>\n\1kernel.launch @g_attention_flash2_partial[\2", c, flags=re.M)
cases = [add_partial(c) for c in cases]
# 7. The grouped MoE GEMMs alone (g_moe_ggu_* gate/up with a gathered A, g_moe_gdn_* down on sorted rows), launched with a
# hand-made tile table: a full 64-row tile, a partial one, an unused tile (expert -1) and a 5-row tile, three experts, on the
# real expert tensors. Needed where a kit has no prefill router in its tests (lfm2moe) and cheap everywhere else; plain
# experts only (the fused / bias / swiglu_oai variants are covered by the chain's moe_prefill case). Tolerance: the Q4_K
# dequant runs in F16 (code * scale + min, cancelling), so silu(g) * u of a 20x input is good to a few percent of the mean |act|
# (identical on gfx11 and gfx12, DevLab runs 43522159314 / 43525204171); a wrong fragment layout is off by 100 %.
if cfg.get("moe") and os.environ.get("MOE_TESTS", "1") == "1" and os.environ.get("MOE_GEMM_TESTS", "1") == "1" \
        and not cfg["moe"].get("gate_up_fused") and not cfg["moe"].get("expert_bias") and cfg["moe"].get("act") != "swiglu_oai":
    M7 = cfg["moe"]; E7, KU7, FE7 = M7["experts"], M7["used"], M7["ffn"]
    def exp_deq(name, e):
        tt = T[name]; return dequantize(np.asarray(tt.data)[e], tt.tensor_type).reshape(int(tt.shape[1]), int(tt.shape[0])).astype(np.float64)
    seen7 = set()
    for li in range(M7["leading_dense"], cfg["layers"]):
        b = f"blk.{li}."; fd = T[b + "ffn_down_exps.weight"].tensor_type.name.lower()
        fg = T[b + "ffn_gate_exps.weight"].tensor_type.name.lower(); fu = T[b + "ffn_up_exps.weight"].tensor_type.name.lower()
        gun = fg if fg == fu else f"{fg}_{fu}"
        if (fd, gun) in seen7: continue
        seen7.add((fd, gun))
        tg = f"mg{li}"
        ex = [0, E7 // 2, E7 - 1]; mt = 4; mr = mt * 64; t7 = 40; ta7 = t7 * KU7
        counts = [64, 37, 0, 5]; tile_exp = [ex[0], ex[1], -1, ex[2]]
        tile_info = np.array([[e, c] for e, c in zip(tile_exp, counts)], np.int32)
        rowmap = np.full(mr, -1, np.int32)
        for ti, c in enumerate(counts):
            rowmap[ti * 64:ti * 64 + c] = rng.integers(0, ta7, c)
        live = rowmap >= 0
        tile_of = np.repeat(np.arange(mt), 64)
        # gate/up: x16 rows (token), scale pairs [2^-e, 2^e] per token; out[r] = act(Wg x) * (Wu x), x rounded to F16
        xs = (rng.standard_normal((t7, H)) * rng.choice([0.05, 1.0, 20.0], (t7, 1))).astype(np.float32)
        ee = np.clip(np.frexp(np.abs(xs).max(-1))[1] - 1 - 13, 0, 100).astype(np.float64)
        sc = np.stack([2.0 ** -ee, 2.0 ** ee], 1).astype(np.float32); x16 = (xs * sc[:, :1]).astype(np.float16)
        wgs = {e: exp_deq(b + "ffn_gate_exps.weight", e) for e in ex}; wus = {e: exp_deq(b + "ffn_up_exps.weight", e) for e in ex}
        wds = {e: exp_deq(b + "ffn_down_exps.weight", e) for e in ex}
        act_ref = np.zeros((mr, FE7)); ys_ref = np.zeros((mr, H))
        act_in = np.zeros((mr, FE7), np.float32)
        for r in np.flatnonzero(live):
            e = tile_exp[tile_of[r]]; tok = rowmap[r] // KU7
            xr = x16[tok].astype(np.float64)
            si = float(sc[tok, 1]); act_ref[r] = ffn_act((wgs[e] @ xr) * si) * ((wus[e] @ xr) * si)   # both GEMM outputs times the row's inverse scale
            act_in[r] = rng.standard_normal(FE7) * rng.choice([0.05, 1.0, 20.0])
        er = np.clip(np.frexp(np.abs(act_in).max(-1))[1] - 1 - 13, 0, 100).astype(np.float64)
        sr = np.stack([2.0 ** -er, 2.0 ** er], 1).astype(np.float32); sr[~live] = 0
        a16 = (act_in * sr[:, :1]).astype(np.float16)
        for r in np.flatnonzero(live):
            e = tile_exp[tile_of[r]]
            ys_ref[r] = (wds[e] @ a16[r].astype(np.float64)) * sr[r, 1].astype(np.float64)
        for n, a in [("_ti", tile_info), ("_rm", rowmap), ("_x", x16), ("_s", sc), ("_act", act_ref.astype(np.float32)), ("_a16", a16),
                     ("_sr", sr), ("_ys", ys_ref.astype(np.float32))]:
            save(tg + n, a)
        for n, a in [("_wg", raw(b + "ffn_gate_exps.weight")), ("_wu", raw(b + "ffn_up_exps.weight")), ("_wd", raw(b + "ffn_down_exps.weight"))]:
            save(tg + n, a)
        gt7, ut7, dt7 = ty(raw(b + "ffn_gate_exps.weight")), ty(raw(b + "ffn_up_exps.weight")), ty(raw(b + "ffn_down_exps.weight"))
        cases.append(f"""check.case public @moe_gemm_{li} {{
  %max_rows = check.literal value({mr}) : index
  %nFE = check.literal value({FE7}) : index
  %nH = check.literal value({H}) : index
  %t = check.literal value({t7}) : index
  %ti = check.file.read.npy path("{tg}_ti.npy") : tensor<{mt}x2xi32>
  %rm = check.file.read.npy path("{tg}_rm.npy") : tensor<{mr}xi32>
  %x = check.file.read.npy path("{tg}_x.npy") : tensor<{t7}x{H}xf16>
  %s = check.file.read.npy path("{tg}_s.npy") : tensor<{t7}x2xf32>
  %wg = check.file.read.npy path("{tg}_wg.npy") : {gt7}
  %wu = check.file.read.npy path("{tg}_wu.npy") : {ut7}
  %wd = check.file.read.npy path("{tg}_wd.npy") : {dt7}
  %eact = check.file.read.npy path("{tg}_act.npy") : tensor<{mr}x{FE7}xf32>
  %a16 = check.file.read.npy path("{tg}_a16.npy") : tensor<{mr}x{FE7}xf16>
  %sr = check.file.read.npy path("{tg}_sr.npy") : tensor<{mr}x2xf32>
  %eys = check.file.read.npy path("{tg}_ys.npy") : tensor<{mr}x{H}xf32>
  %act = check.generate.fill value(0.0) : tensor<{mr}x{FE7}xf32>
  %ys = check.generate.fill value(0.0) : tensor<{mr}x{H}xf32>
  kernel.launch @g_moe_ggu_{gun}_k{H}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, %ti, %rm, %x, %s, %wg, %wu, %act) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{t7}x{H}xf16>, tensor<{t7}x2xf32>, {gt7}, {ut7}, tensor<{mr}x{FE7}xf32>)
  kernel.launch @g_moe_gdn_{fd}_k{FE7}[%max_rows, %nH](%max_rows, %nFE, %nH, %max_rows, %ti, %rm, %a16, %sr, %wd, %ys) : [index, index](index, index, index, index, tensor<{mt}x2xi32>, tensor<{mr}xi32>, tensor<{mr}x{FE7}xf16>, tensor<{mr}x2xf32>, {dt7}, tensor<{mr}x{H}xf32>)
  check.expect.close actual(%act) expected(%eact) atol({0.15 * float(np.abs(act_ref).mean()):.3g}) rtol(5.0e-2) nan(different) : tensor<{mr}x{FE7}xf32>
  check.expect.close actual(%ys) expected(%eys) atol({0.05 * float(np.abs(ys_ref).mean()):.3g}) rtol(5.0e-2) nan(different) : tensor<{mr}x{H}xf32>
  check.return
}}
""")
        print(f"moe_gemm layer {li}: {gun}/{fd}, mean |act| {np.abs(act_ref).mean():.3g}, mean |ys| {np.abs(ys_ref).mean():.3g}")
# decode.verify.fuse (gen_pstep.py): every g_pmv_* kernel of this build on synthetic split planes (MXFP4 nibbles "pairs" order + E8M0
# scales), float64 references over llama.cpp's q8_1 activations of the kernel's own producer (f32 rows, silu(f) * u, rmsnorm(x) * w).
# The persistent ones get rows for at least two row groups per workgroup; the accumulate store adds into a random y.
_FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def _pmv_planes(n, K):
    nib = rng.integers(0, 256, (n, K // 2), dtype=np.uint8); e = rng.integers(118, 125, (n, K // 32), dtype=np.uint8)
    v = np.empty((n, K), np.float32); v[:, 0::2] = _FP4[nib & 15]; v[:, 1::2] = _FP4[nib >> 4]
    return nib.view(np.int8).reshape(-1), e.view(np.int8).reshape(-1), v * np.repeat(np.exp2(e.astype(np.float32) - 127), 32, 1)
_nq_mv = re.search(r'^kernel\.def export\("(g_mv_mxfp4s_k%d_t4_q8_r\d+)"\)' % H, _pkg_llm_text() or "", re.M)
if "export(\"g_post_add_norm_q8\")" in (_pkg_llm_text() or "") and _nq_mv:   # norm_q8: x += y, h = rmsnorm(x) * w, h's int8 rows read back through a matvec
    tag, t = "g_post_add_norm_q8", 4
    x0 = rng.standard_normal((t, H)).astype(np.float32); y0 = rng.standard_normal((t, H)).astype(np.float32); nw = rng.uniform(0.5, 1.5, H).astype(np.float32)
    xs_ = (x0 + y0).astype(np.float32); hh = norm(xs_.astype(np.float64), nw.astype(np.float64)).astype(np.float32)
    wq, ws, wv = _pmv_planes(64, H)
    ref = q8_ref(hh).astype(np.float64) @ wv.T.astype(np.float64)
    for n_, a_ in (("x", x0), ("y", y0), ("nw", nw), ("w", wq), ("ws", ws), ("xe", xs_), ("he", hh), ("e", ref.astype(np.float32))):
        save(f"{tag}_{n_}", a_)
    cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %nd = check.literal value(64) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x0)}
  %y = check.file.read.npy path("{tag}_y.npy") : {ty(y0)}
  %nw = check.file.read.npy path("{tag}_nw.npy") : {ty(nw)}
  %w = check.file.read.npy path("{tag}_w.npy") : {ty(wq)}
  %ws = check.file.read.npy path("{tag}_ws.npy") : {ty(ws)}
  %xe = check.file.read.npy path("{tag}_xe.npy") : {ty(x0)}
  %he = check.file.read.npy path("{tag}_he.npy") : {ty(x0)}
  %e = check.file.read.npy path("{tag}_e.npy") : tensor<{t}x64xf32>
  %h = check.generate.fill value(0.0) : {ty(x0)}
  %hq = check.generate.fill value(0) : tensor<{t}x{2 * H}xi8>
  %o = check.generate.fill value(0.0) : tensor<{t}x64xf32>
  kernel.launch @g_post_add_norm_q8[%t](%t, %y, %nw, %x, %nw, %h, %hq) : [index](index, {ty(y0)}, {ty(nw)}, {ty(x0)}, {ty(nw)}, {ty(x0)}, tensor<{t}x{2 * H}xi8>)
  kernel.launch @{_nq_mv.group(1)}[%nd, %t](%nd, %t, %acc, %hq, %w, %ws, %o) : [index, index](index, index, i32, tensor<{t}x{2 * H}xi8>, {ty(wq)}, {ty(ws)}, tensor<{t}x64xf32>)
  check.expect.close actual(%x) expected(%xe) atol(1.0e-6) rtol(1.0e-6) nan(different) : {ty(x0)}
  check.expect.close actual(%h) expected(%he) atol(1.0e-5) rtol(1.0e-5) nan(different) : {ty(x0)}
  check.expect.close actual(%o) expected(%e) atol({2e-3 * float(np.abs(ref).mean()):.3g}) rtol(2.0e-3) nan(different) : tensor<{t}x64xf32>
  check.return
}}
""")
for _pk in sorted(set(re.findall(r'^kernel\.def export\("(g_pmv_mxfp4s_[^"]+)"\)', _pkg_llm_text() or "", re.M))):
    _sw = re.match(r"g_pmv_mxfp4s_k(\d+)_t4_swq_r32$", _pk)
    _dn = _sw and re.search(r'^kernel\.def export\("(g_mv_mxfp4s_k%d_t4_q8_r(\d+))"\)' % cfg["ffn"], _pkg_llm_text(), re.M)
    if _sw and _dn:   # gate + up + silu + q8 (swiglu_q8) of the full FFN width, read back through the package's down matvec (64 rows)
        K, FF, t, tag = int(_sw.group(1)), cfg["ffn"], 4, _pk
        x = rng.standard_normal((t, K)).astype(np.float32)
        gq, gs, gv = _pmv_planes(FF, K); uq, us, uv = _pmv_planes(FF, K); dq, ds, dv = _pmv_planes(64, FF)
        xq = q8_ref(x).astype(np.float64); g = xq @ gv.T.astype(np.float64); u = xq @ uv.T.astype(np.float64)
        a = (g / (1 + np.exp(-g)) * u).astype(np.float32)
        ref = q8_ref(a).astype(np.float64) @ dv.T.astype(np.float64)
        for n_, a_ in (("x", x), ("g", gq), ("gs", gs), ("u", uq), ("us", us), ("d", dq), ("ds", ds), ("e", ref.astype(np.float32))):
            save(f"{tag}_{n_}", a_)
        tol = 5e-3 * float(np.abs(ref).mean())
        cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %k = check.literal value({K}) : index
  %nf = check.literal value({FF}) : index
  %nd = check.literal value(64) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x)}
  %g = check.file.read.npy path("{tag}_g.npy") : {ty(gq)}
  %gs = check.file.read.npy path("{tag}_gs.npy") : {ty(gs)}
  %u = check.file.read.npy path("{tag}_u.npy") : {ty(uq)}
  %us = check.file.read.npy path("{tag}_us.npy") : {ty(us)}
  %d = check.file.read.npy path("{tag}_d.npy") : {ty(dq)}
  %ds = check.file.read.npy path("{tag}_ds.npy") : {ty(ds)}
  %e = check.file.read.npy path("{tag}_e.npy") : tensor<{t}x64xf32>
  %xq = check.generate.fill value(0) : tensor<{t}x{2 * K}xi8>
  %fq = check.generate.fill value(0) : tensor<{t}x{2 * FF}xi8>
  %y = check.generate.fill value(0.0) : tensor<{t}x64xf32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, {ty(x)}, tensor<{t}x{2 * K}xi8>)
  kernel.launch @{_pk}[%nf, %t](%nf, %t, %acc, %xq, %g, %gs, %u, %us, %fq) : [index, index](index, index, i32, tensor<{t}x{2 * K}xi8>, {ty(gq)}, {ty(gs)}, {ty(uq)}, {ty(us)}, tensor<{t}x{2 * FF}xi8>)
  kernel.launch @{_dn.group(1)}[%nd, %t](%nd, %t, %acc, %fq, %d, %ds, %y) : [index, index](index, index, i32, tensor<{t}x{2 * FF}xi8>, {ty(dq)}, {ty(ds)}, tensor<{t}x64xf32>)
  check.expect.close actual(%y) expected(%e) atol({tol:.3g}) rtol(5.0e-3) nan(different) : tensor<{t}x64xf32>
  check.return
}}
""")
        continue
    _m = re.match(r"g_pmv_mxfp4s_k(\d+)_t4_(f32|silu|norm|q8)_r(\d+)(?:_m(\d+))?(_h)?(?:_p(\d+))?$", _pk)
    if not _m or _m.group(2) == "q8":
        continue
    K, mode, R, mats, hout, G = int(_m.group(1)), _m.group(2), int(_m.group(3)), int(_m.group(4) or 1), bool(_m.group(5)), int(_m.group(6) or 0)
    tag, t = _pk, 4
    x = rng.standard_normal((t, K)).astype(np.float32)
    if mode == "silu":
        u = rng.standard_normal((t, K)).astype(np.float32)
        a = (x.astype(np.float64) / (1 + np.exp(-x.astype(np.float64))) * u).astype(np.float32)
    elif mode == "norm":
        nw = rng.uniform(0.5, 1.5, K).astype(np.float32)
        hh = norm(x.astype(np.float64), nw.astype(np.float64)).astype(np.float32); a = hh
    else:
        a = x
    aq = q8_ref(a).astype(np.float64)
    decl, args, tys, outs, chk = [], [], [], [], []
    nrow = [R * (G + 3 if G else 37) // (1 if i == 0 else 2) // R * R for i in range(mats)]   # the first matrix spans past G row groups
    for i, n in enumerate(nrow):
        s_ = "" if i == 0 else str(i + 1)
        wq, ws, wv = _pmv_planes(n, K)
        y0 = rng.standard_normal((t, n)).astype(np.float32) if i == 0 else np.zeros((t, n), np.float32)
        ref = y0.astype(np.float64) + aq @ wv.T.astype(np.float64)
        save(f"{tag}_w{s_}", wq); save(f"{tag}_ws{s_}", ws); save(f"{tag}_y0{s_}", y0); save(f"{tag}_e{s_}", ref.astype(np.float32))
        decl.append(f'  %n{s_} = check.literal value({n}) : index\n  %w{s_} = check.file.read.npy path("{tag}_w{s_}.npy") : {ty(wq)}\n'
                    f'  %ws{s_} = check.file.read.npy path("{tag}_ws{s_}.npy") : {ty(ws)}\n  %y{s_} = check.file.read.npy path("{tag}_y0{s_}.npy") : tensor<{t}x{n}xf32>\n'
                    f'  %e{s_} = check.file.read.npy path("{tag}_e{s_}.npy") : tensor<{t}x{n}xf32>\n')
        args.append(f"%w{s_}, %ws{s_}"); tys.append(f"{ty(wq)}, {ty(ws)}"); outs.append((f"%y{s_}", f"tensor<{t}x{n}xf32>"))
        tol = 2e-3 * float(np.abs(ref).mean())
        chk.append(f"  check.expect.close actual(%y{s_}) expected(%e{s_}) atol({tol:.3g}) rtol(2.0e-3) nan(different) : tensor<{t}x{n}xf32>\n")
    save(f"{tag}_x", x)
    xin = [("%x", ty(x))]
    if mode == "silu":
        save(f"{tag}_u", u); decl.append(f'  %u = check.file.read.npy path("{tag}_u.npy") : {ty(u)}\n'); xin.append(("%u", ty(u)))
    if mode == "norm":
        save(f"{tag}_nw", nw); decl.append(f'  %nw = check.file.read.npy path("{tag}_nw.npy") : {ty(nw)}\n'); xin.append(("%nw", ty(nw)))
    if hout:
        save(f"{tag}_he", hh); decl.append(f'  %he = check.file.read.npy path("{tag}_he.npy") : {ty(hh)}\n  %h = check.generate.fill value(0.0) : {ty(hh)}\n')
        outs.append(("%h", ty(hh))); chk.append(f"  check.expect.close actual(%h) expected(%he) atol(1.0e-5) rtol(1.0e-5) nan(different) : {ty(hh)}\n")
    ns = ", ".join(f"%n{'' if i == 0 else i + 1}" for i in range(mats))
    idx = ", ".join(["index"] * (mats + 1))
    cases.append(f"""check.case public @pmv_{tag} {{
  %t = check.literal value({t}) : index
  %acc = check.literal value(1) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : {ty(x)}
{"".join(decl)}  kernel.launch @{_pk}[{ns}, %t]({ns}, %t, %acc, {", ".join(v for v, _ in xin)}, {", ".join(args)}, {", ".join(v for v, _ in outs)}) : [{idx}]({idx}, i32, {", ".join(tt for _, tt in xin)}, {", ".join(tys)}, {", ".join(tt for _, tt in outs)})
{"".join(chk)}  check.return
}}
""")
# 8. Coverage: every matvec the package launches gets a case, not only the variant of the first tensor of each (format, K) above.
# The launched kernels come from the package's llm.loom (commands, templates, funcs); a g_mv_* kernel no case launches yet gets
# one on a tensor of its format and K (trunk or MTP block) whose output width the generator's rows-per-workgroup rule maps to
# the kernel's _r suffix (gen_llm.mv_name / mv_rows), against numpy (f32 activations, or llama.cpp's Q8_1 rounding for _q8).
MV_NAME = re.compile(r"^g_mv_(?P<fmt>[a-z0-9]+(?:_[a-z0-9]+)??)_k(?P<K>\d+)(?P<kind>_swiglu|_pair)?(?:_t(?P<tg>\d+))?(?P<q8>_q8)?(?:_r(?P<R>\d+))?$")


def pkg_launched():
    """The kernels the package's programs launch (a K / K_rdna4 pair once, as K), or an empty set without a package."""
    t = _pkg_llm_text()
    if not t:
        return set()
    names = set()
    for d in re.split(r"(?m)^(?=\S+\.(?:def|decl) )", t):
        if d.startswith(("command.def", "template.def", "func.def")):
            names |= set(re.findall(r"kernel\.launch @([\w.]+)", d))
    return {k[:-6] if k.endswith("_rdna4") and k[:-6] in names else k for k in names}


def cases_launched():
    """The kernels launched by cases whose every kernel the package defines (ktest_select skips the others)."""
    t = _pkg_llm_text() or ""
    defined = set(re.findall(r'^kernel\.def\b[^\n]*?\s@([\w.]+)\(', t, re.M)) | set(re.findall(r'^kernel\.def\b[^\n]*?\bexport\("([^"]+)"\)', t, re.M))
    defined |= set(re.findall(r'^kernel\.def\b[^\n]*?\s@([\w.]+)\(', "\n".join(cases), re.M))   # test helper kernels (kt_ copies)
    got = set()
    for c in cases:
        used = set(re.findall(r"kernel\.launch @([\w.]+)", c))
        if not t or used <= defined:
            got |= {k[3:] if k.startswith("kt_") else k for k in used}   # a kt_ copy's case tests the kernel it copies
    return got


_COVER_SRC = []


def cover_sources():
    """(tensor source, layers) the coverage matvecs look in: the model (trunk + MTP block), then a drafter GGUF of the package (DFlash,
    the Gemma 4 assistant: cfg drafter / draft / assistant "gguf", as given or next to the config) with every layer."""
    if not _COVER_SRC:
        _COVER_SRC.append(({"T": T, "raw": raw, "deq": deq, "split": split_w}, KT_LAYERS))
        for key in ("drafter", "draft", "assistant"):
            g = (cfg.get(key) or {}).get("gguf") if isinstance(cfg.get(key), dict) else None
            if not g:
                continue
            g = g if os.path.exists(g) else os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), g)
            if not os.path.exists(g):
                continue
            DTT = {t_.name: t_ for t_ in GGUFReader(g).tensors}
            _COVER_SRC.append(({"T": DTT, "raw": lambda nm, D=DTT: np.asarray(D[nm].data).view(np.int8).reshape(-1),
                                "deq": lambda nm, D=DTT: dequantize(np.asarray(D[nm].data), D[nm].tensor_type).reshape(int(D[nm].shape[1]), int(D[nm].shape[0])),
                                "split": lambda nm, tag, key="w": ("", "", "")},
                               sorted({int(n_.split(".")[1]) for n_ in DTT if n_.startswith("blk.")})))
            break
    return _COVER_SRC


def mv_cover_case(kern, m, crng):
    """A case for matvec KERN (MV_NAME match M) on a model tensor whose shape the rows rule maps to it, or None."""
    fmt, K, kind, q8 = m["fmt"], int(m["K"]), m["kind"] or "", bool(m["q8"])
    tg = int(m["tg"] or 1)
    R = int(m["R"] or 16)
    sw = {"": 0, "_swiglu": 1, "_pair": 2}[kind]

    def rule(n):
        return iq_r(n, K, tg, sw) if q8 else pick_r(n, K, tg)
    pairs = {"_swiglu": (("ffn_gate", "ffn_up"),), "_pair": (("attn_q", "attn_gate"), ("attn_k", "attn_v"))}
    pick = fallback = None
    for src, layers in cover_sources():
        TT = src["T"]
        cands = []
        for li in layers:
            pre = f"blk.{li}."
            if sw:
                for a_, b_ in pairs[kind]:
                    an, bn = pre + a_ + ".weight", pre + b_ + ".weight"
                    if an in TT and bn in TT and TT[an].tensor_type == TT[bn].tensor_type and tuple(TT[an].shape) == tuple(TT[bn].shape):
                        cands.append((an, bn))
            else:
                cands += [(nm, None) for nm in TT if nm.startswith(pre) and nm.endswith(".weight")]
        if not sw:
            cands += [(nm, None) for nm in TT if nm.endswith(".weight") and not nm.startswith("blk.")]
        for an, bn in cands:
            t_ = TT[an]
            if t_.tensor_type.name.lower() != fmt or len(t_.shape) != 2 or int(t_.shape[0]) != K:
                continue
            n = int(t_.shape[1])
            if rule(n) == R:
                pick = (src, an, bn, n)
                break
            fallback = fallback or (src, an, bn, n)
        if pick:
            break
    pick = pick or fallback   # a launch whose width is symbolic (gen_llm NVAL, e.g. the GDN heads) keeps the default rows
    if pick is None:
        return None
    src, an, bn, n = pick
    sraw, sdeq, ssplit = src["raw"], src["deq"], src["split"]
    tag = f"cov_{kern}"
    xs = crng.standard_normal((tg, K)).astype(np.float32)
    xa = q8_ref(xs).astype(np.float64) if q8 else xs.astype(np.float64)
    Wa = sdeq(an).astype(np.float64)
    save(tag + "_x", xs); save(tag + "_wa", sraw(an))
    wt = ty(sraw(an)); sd, sa, st = ssplit(an, tag, "wa")
    decl = f'  %wa = check.file.read.npy path("{tag}_wa.npy") : {wt}\n' + sd
    wargs, wtys = "%wa" + sa, wt + st
    if sw == 1:
        Wb = sdeq(bn).astype(np.float64)
        ys = [ffn_act(xa @ Wa.T) * (xa @ Wb.T)]
    elif sw == 2:
        Wb = sdeq(bn).astype(np.float64)
        ys = [xa @ Wa.T, xa @ Wb.T]
    else:
        ys = [xa @ Wa.T]
    if sw:
        save(tag + "_wb", sraw(bn)); bt = ty(sraw(bn)); sd2, sa2, st2 = ssplit(bn, tag, "wb")
        decl += f'  %wb = check.file.read.npy path("{tag}_wb.npy") : {bt}\n' + sd2
        wargs += ", %wb" + sa2; wtys += ", " + bt + st2
    yt = f"tensor<{tg}x{n}xf32>"
    outs = []
    for i, y in enumerate(ys):
        save(f"{tag}_e{i}", y.astype(np.float32))
        decl += f'  %e{i} = check.file.read.npy path("{tag}_e{i}.npy") : {yt}\n  %y{i} = check.generate.fill value(0.0) : {yt}\n'
        outs.append(f"%y{i}")
    xt = f"tensor<{tg}x{2 * K}xi8>" if q8 else f"tensor<{tg}x{K}xf32>"
    quant = (f"  %xq = check.generate.fill value(0) : {xt}\n"
             f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{tg}x{K}xf32>, {xt})\n") if q8 else ""
    xv = "%xq" if q8 else "%x"
    tol = "atol(3.0e-3) rtol(3.0e-3)" if sw == 1 else "atol(2.0e-3) rtol(2.0e-3)"
    checks = "".join(f"  check.expect.close actual(%y{i}) expected(%e{i}) {tol} nan(different) : {yt}\n" for i in range(len(ys)))
    return f"""check.case public @{tag} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %k = check.literal value({K}) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("{tag}_x.npy") : tensor<{tg}x{K}xf32>
{decl}{quant}  kernel.launch @{kern}[%n, %t](%n, %t, %acc, {xv}, {wargs}, {", ".join(outs)}) : [index, index](index, index, i32, {xt}, {wtys}, {", ".join([yt] * len(ys))})
{checks}  check.return
}}
"""


if True:   # coverage: a case for every kernel the package launches
    _crng = np.random.default_rng(11)
    for _k in sorted(pkg_launched() - cases_launched()):
        _m = MV_NAME.match(_k)
        if not _m or (_m["q8"] and _m["fmt"] not in IQ_FMTS):
            continue
        _c = mv_cover_case(_k, _m, _crng)
        if _c:
            cases.append(_c)
        else:
            print(f"coverage: no {_m['fmt']} tensor with K={_m['K']} maps to {_k}")
    import ktest_spec  # noqa: E402  speculative-decoding bookkeeping (token info, spec rows / acceptance, the MTP drafter's kernels)
    cases += ktest_spec.cases(_pkg_llm_text(), save, np.random.default_rng(13), KS, _PKG_PROPOSAL_COUNTS)
    _todo = pkg_launched() - cases_launched()
    _brng = np.random.default_rng(17)
    import ktest_more  # noqa: E402  norms, MoE router / combine / inputs, the Gemma 4 assistant's kernels, read off the package's kernels
    cases += ktest_more.cases(_pkg_llm_text(), save, np.random.default_rng(19), KS)
    if "g_row_scale_f16_live" in _todo or "g_row_scale_f16_live_lv" in _todo:
        # g_row_scale_f16_live: g_row_scale_f16 (the GEMM A operand) whose padding rows (info word 2 = 0) get scale 0 and a zero f16 row
        _rk = cfg["ffn"] if isinstance(cfg.get("ffn"), int) else H
        _rx = (_brng.standard_normal((4, _rk)) * np.array([[1e-3], [1.0], [3e5], [2.0]])).astype(np.float32)
        for _sfx, _live in (("", np.array([1, 0, 1, 1], np.int32)), ("_all", np.ones(4, np.int32))):   # _all: the K_lv clone's reference
            _ri = np.zeros((4, 4), np.int32); _ri[:, 2] = _live
            _re = np.clip(np.frexp(np.abs(_rx).max(1))[1] - 1 - 13, 0, 100)
            _rs = (np.stack([2.0 ** -_re, 2.0 ** _re], 1) * _live[:, None]).astype(np.float32)
            for _n, _a in [("rsl_x", _rx), (f"rsl_i{_sfx}", _ri), (f"rsl_s{_sfx}", _rs), (f"rsl_h{_sfx}", (_rx * _rs[:, :1]).astype(np.float16))]:
                save(_n, _a)
            cases.append(f"""check.case public @row_scale_f16_live{_sfx} {{
  %rows = check.literal value(4) : index
  %k = check.literal value({_rk}) : index
  %info = check.file.read.npy path("rsl_i{_sfx}{KS}.npy") : tensor<4x4xi32>
  %x = check.file.read.npy path("rsl_x{KS}.npy") : tensor<4x{_rk}xf32>
  %es = check.file.read.npy path("rsl_s{_sfx}{KS}.npy") : tensor<4x2xf32>
  %eh = check.file.read.npy path("rsl_h{_sfx}{KS}.npy") : tensor<4x{_rk}xf16>
  %s = check.generate.fill value(0.0) : tensor<4x2xf32>
  %h = check.generate.fill value(0.0) : tensor<4x{_rk}xf16>
  kernel.launch @g_row_scale_f16_live[%rows](%rows, %info, %k, %x, %s, %h) : [index](index, tensor<4x4xi32>, index, tensor<4x{_rk}xf32>, tensor<4x2xf32>, tensor<4x{_rk}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<4x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(0.0) rtol(1.0e-3) nan(different) : tensor<4x{_rk}xf16>
  check.return
}}
""")
    for _k in sorted({k[:-3] if k.endswith("_lv") else k for k in _todo if re.fullmatch(r"g_silu_mul_rs_n\d+(_lv)?", k)}):
        # g_silu_mul_rs_nN (gen_llm SILU_MUL_RS): g_silu_mul + g_row_scale_f16_live in one kernel: f16 row + scale of silu(gate) * up
        _n = int(_k.rsplit("_n", 1)[1])
        _g = (2 * _brng.standard_normal((3, _n)) * np.array([[1e-3], [1.0], [3e4]])).astype(np.float32); _u = _brng.standard_normal((3, _n)).astype(np.float32)
        _o = (_g.astype(np.float64) / (1 + np.exp(-_g.astype(np.float64)))) * _u
        _e = np.clip(np.frexp(np.abs(_o).max(1))[1] - 1 - 13, 0, 100)
        _s = np.stack([2.0 ** -_e, 2.0 ** _e], 1).astype(np.float32)
        for _nm, _a in [("smr_g", _g), ("smr_u", _u), ("smr_s", _s), ("smr_h", (_o * _s[:, :1]).astype(np.float16))]:
            save(_nm, _a)
        cases.append(f"""check.case public @silu_mul_rs {{
  %t = check.literal value(3) : index
  %f = check.file.read.npy path("smr_g{KS}.npy") : tensor<3x{_n}xf32>
  %u = check.file.read.npy path("smr_u{KS}.npy") : tensor<3x{_n}xf32>
  %es = check.file.read.npy path("smr_s{KS}.npy") : tensor<3x2xf32>
  %eh = check.file.read.npy path("smr_h{KS}.npy") : tensor<3x{_n}xf16>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h = check.generate.fill value(0.0) : tensor<3x{_n}xf16>
  kernel.launch @{_k}[%t](%t, %f, %u, %s, %h) : [index](index, tensor<3x{_n}xf32>, tensor<3x{_n}xf32>, tensor<3x2xf32>, tensor<3x{_n}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(2.0e-3) nan(different) : tensor<3x{_n}xf16>
  check.return
}}
""")
    for _an in ("g_add_norm_rs_live_lv", "g_add_norm_rs_live_noh_lv"):
        # g_add_norm_rs_live[_noh]_lv (gen_llm RESID_EPI): the norm of a residual row the output GEMM already accumulated: reads x only (the y
        # operand is unused), leaves x as it is; h16 + scales (+ f32 h unless _noh) as g_post_add_norm_rs_live_lv; a padding row only gets scale 0
        if f'export("{_an}")' not in (_pkg_llm_text() or ""):
            continue
        _hck = "" if "_noh" in _an else f"  check.expect.close actual(%h) expected(%eh) atol(1.0e-2) rtol(1.0e-4) nan(different) : tensor<3x{H}xf32>\n"
        cases.append(f"""check.case public @{_an[2:]} {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pa_info{KS}.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_xe{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp{KS}.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn{KS}.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("pa_xe{KS}.npy") : tensor<3x{H}xf32>
  %eh = check.file.read.npy path("pa_he_lv{KS}.npy") : tensor<3x{H}xf32>
  %es = check.file.read.npy path("pa_s_live_lv{KS}.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pa_h16_live_lv{KS}.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(7.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  kernel.launch @{_an}[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>)
  check.expect.close actual(%x) expected(%ex) atol(0.0) rtol(0.0) nan(different) : tensor<3x{H}xf32>
{_hck}  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf16>
  check.return
}}
""")
    for _abk in [k for k in ("g_gemm_ab_f32w", "g_gemm_ab_q8_0w") if f'export("{k}")' in (_pkg_llm_text() or "")]:   # launched through a dual-target template (pkg_launched does not see those)
        # g_gemm_ab_f32w (gen_gdn_ab, GDN_AB_WMMA): the GDN alpha / beta projections of a GEMM epoch as one WMMA GEMM over the f16 norm row + its
        # row scales (%h16, %s_h), F32 weights rounded to F16 while staging; a dead row (scale 0) gives zeros. Real layer weights, 128 rows (2 tiles).
        from gen_gdn import gdn_geometry as _gg
        _HV = _gg(cfg)["HV"]; _li = cfg["recurrent_layers"][0]; _R = 128
        _wa, _wb = (deq(f"blk.{_li}.ssm_{n}.weight").astype(np.float32).reshape(_HV, H) for n in ("alpha", "beta"))
        _h = (_brng.standard_normal((_R, H)) * np.exp(_brng.uniform(-3, 3, (_R, 1)))).astype(np.float32)
        _e = np.clip(np.frexp(np.abs(_h).max(1))[1] - 1 - 13, 0, 100); _e[5] = 0
        _sc = np.stack([2.0 ** -_e, 2.0 ** _e], 1).astype(np.float32); _sc[5] = 0
        _h16 = (_h * _sc[:, :1]).astype(np.float16)
        _xr = _h16.astype(np.float64) * _sc[:, 1:]
        for _nm, _a in [("gab_h16", _h16), ("gab_s", _sc), ("gab_wa", raw(f"blk.{_li}.ssm_alpha.weight")), ("gab_wb", raw(f"blk.{_li}.ssm_beta.weight")),
                        ("gab_ea", (_xr @ _wa.astype(np.float16).astype(np.float64).T).astype(np.float32)),
                        ("gab_eb", (_xr @ _wb.astype(np.float16).astype(np.float64).T).astype(np.float32))]:
            save(_nm, _a)
        _wt = f"tensor<{_HV * H * 4}xi8>"
        _wt = f"tensor<{raw(f'blk.{_li}.ssm_alpha.weight').size}xi8>"   # the raw weight bytes (f32: HV*H*4, q8_0: 34 bytes per 32 values)
        # f32 WMMA accumulation over K=H terms: the error scales with sum |x w|, not with the result (an element near zero after
        # cancellation of terms summing to ~1e3 in absolute value misses atol 1e-4 by rounding alone): atol >= 5e-7 * max sum |x w|
        _abs = np.abs(_xr) @ np.abs(np.concatenate([_wa, _wb]).astype(np.float16).astype(np.float64)).T
        _atol = max(1.0e-4, 5.0e-7 * float(_abs.max()))
        cases.append(f"""check.case public @{_abk[2:]} {{
  %rows = check.literal value({_R}) : index
  %x = check.file.read.npy path("gab_h16{KS}.npy") : tensor<{_R}x{H}xf16>
  %s = check.file.read.npy path("gab_s{KS}.npy") : tensor<{_R}x2xf32>
  %wa = check.file.read.npy path("gab_wa{KS}.npy") : {_wt}
  %wb = check.file.read.npy path("gab_wb{KS}.npy") : {_wt}
  %ea = check.file.read.npy path("gab_ea{KS}.npy") : tensor<{_R}x{_HV}xf32>
  %eb = check.file.read.npy path("gab_eb{KS}.npy") : tensor<{_R}x{_HV}xf32>
  %ya = check.generate.fill value(7.0) : tensor<{_R}x{_HV}xf32>
  %yb = check.generate.fill value(7.0) : tensor<{_R}x{_HV}xf32>
  kernel.launch @{_abk}[%rows](%rows, %x, %s, %wa, %wb, %ya, %yb) : [index](index, tensor<{_R}x{H}xf16>, tensor<{_R}x2xf32>, {_wt}, {_wt}, tensor<{_R}x{_HV}xf32>, tensor<{_R}x{_HV}xf32>)
  check.expect.close actual(%ya) expected(%ea) atol({_atol:.3e}) rtol(1.0e-3) nan(different) : tensor<{_R}x{_HV}xf32>
  check.expect.close actual(%yb) expected(%eb) atol({_atol:.3e}) rtol(1.0e-3) nan(different) : tensor<{_R}x{_HV}xf32>
  check.return
}}
""")
    if "g_gdn_norm_gate_rs" in _todo or "g_gdn_norm_gate_rs_lv" in _todo:
        # g_gdn_norm_gate_rs (gen_llm GDN_NORM_RS): g_gdn_norm_gate + g_row_scale_f16_live: f16 row + scale of the gated RMSNorm output;
        # a padding row (info word 2 = 0) gets scale 0 and a zero f16 row
        from gen_gdn import gdn_geometry as _gg
        _G = _gg(cfg); _HV, _DV, _VD = _G["HV"], _G["DV"], _G["VD"]
        _li = cfg["recurrent_layers"][0]
        _nw = deq(f"blk.{_li}.ssm_norm.weight").astype(np.float32)
        _raw = (_brng.standard_normal((4, _VD)) * np.array([[1.0], [1.0], [3e3], [1e-2]])).astype(np.float32)
        _z = (2 * _brng.standard_normal((4, _VD))).astype(np.float32)
        _r3 = _raw.reshape(4, _HV, _DV).astype(np.float64); _z3 = _z.reshape(4, _HV, _DV).astype(np.float64)
        _o = (_r3 / np.sqrt((_r3 ** 2).mean(-1, keepdims=True) + eps) * _nw * (_z3 / (1 + np.exp(-_z3)))).reshape(4, _VD)
        _e = np.clip(np.frexp(np.abs(_o).max(1))[1] - 1 - 13, 0, 100)
        for _sfx, _live in (("", np.array([1, 0, 1, 1], np.int32)), ("_all", np.ones(4, np.int32))):
            _gi = np.zeros((4, 4), np.int32); _gi[:, 2] = _live
            _gs = (np.stack([2.0 ** -_e, 2.0 ** _e], 1) * _live[:, None]).astype(np.float32)
            for _nm, _a in [("gnr_raw", _raw), ("gnr_z", _z), ("gnr_w", _nw), (f"gnr_i{_sfx}", _gi), (f"gnr_s{_sfx}", _gs), (f"gnr_h{_sfx}", (_o * _gs[:, :1]).astype(np.float16))]:
                save(_nm, _a)
            cases.append(f"""check.case public @gdn_norm_gate_rs{_sfx} {{
  %t = check.literal value(4) : index
  %info = check.file.read.npy path("gnr_i{_sfx}{KS}.npy") : tensor<4x4xi32>
  %raw = check.file.read.npy path("gnr_raw{KS}.npy") : tensor<4x{_VD}xf32>
  %w = check.file.read.npy path("gnr_w{KS}.npy") : tensor<{_DV}xf32>
  %z = check.file.read.npy path("gnr_z{KS}.npy") : tensor<4x{_VD}xf32>
  %es = check.file.read.npy path("gnr_s{_sfx}{KS}.npy") : tensor<4x2xf32>
  %eh = check.file.read.npy path("gnr_h{_sfx}{KS}.npy") : tensor<4x{_VD}xf16>
  %s = check.generate.fill value(0.0) : tensor<4x2xf32>
  %h = check.generate.fill value(0.0) : tensor<4x{_VD}xf16>
  kernel.launch @g_gdn_norm_gate_rs[%t](%t, %info, %raw, %w, %z, %s, %h) : [index](index, tensor<4x4xi32>, tensor<4x{_VD}xf32>, tensor<{_DV}xf32>, tensor<4x{_VD}xf32>, tensor<4x2xf32>, tensor<4x{_VD}xf16>)
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<4x2xf32>
  check.expect.close actual(%h) expected(%eh) atol(1.0e-3) rtol(2.0e-3) nan(different) : tensor<4x{_VD}xf16>
  check.return
}}
""")
    if "g_post_add_norm_rs_live_noh" in _todo or "g_post_add_norm_rs_live_noh_lv" in _todo:
        # g_post_add_norm_rs_live_noh (gen_llm POST_NORM_NOH): g_post_add_norm_rs_live without the f32 h store; every row live (the K_lv clone's reference)
        _ni = np.zeros((3, 4), np.int32); _ni[:, 2] = 1
        _ns = np.stack([2.0 ** -pa_e, 2.0 ** pa_e], 1).astype(np.float32)
        for _nm, _a in [("pan_i", _ni), ("pan_s", _ns), ("pan_h16", (pa_h * _ns[:, :1]).astype(np.float16))]:
            save(_nm, _a)
        cases.append(f"""check.case public @post_add_norm_rs_live_noh {{
  %rows = check.literal value(3) : index
  %info = check.file.read.npy path("pan_i{KS}.npy") : tensor<3x4xi32>
  %y = check.file.read.npy path("pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("pa_x{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("pa_wp{KS}.npy") : tensor<{H}xf32>
  %wn = check.file.read.npy path("pa_wn{KS}.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("pa_xe{KS}.npy") : tensor<3x{H}xf32>
  %es = check.file.read.npy path("pan_s{KS}.npy") : tensor<3x2xf32>
  %eh16 = check.file.read.npy path("pan_h16{KS}.npy") : tensor<3x{H}xf16>
  %h = check.generate.fill value(0.0) : tensor<3x{H}xf32>
  %s = check.generate.fill value(0.0) : tensor<3x2xf32>
  %h16 = check.generate.fill value(0.0) : tensor<3x{H}xf16>
  kernel.launch @g_post_add_norm_rs_live_noh[%rows](%rows, %info, %y, %wp, %x, %wn, %h, %s, %h16) : [index](index, tensor<3x4xi32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x2xf32>, tensor<3x{H}xf16>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-5) rtol(1.0e-5) nan(different) : tensor<3x{H}xf32>
  check.expect.close actual(%s) expected(%es) atol(0.0) rtol(0.0) nan(different) : tensor<3x2xf32>
  check.expect.close actual(%h16) expected(%eh16) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf16>
  check.return
}}
""")
    import ktest_variants  # noqa: E402  K_lv variants from their direct kernels' cases; kt_ copies of kernels a case root cannot run
    _lib = _pkg_llm_text() or ""
    _todo = pkg_launched() - cases_launched()
    _helpers = ""
    if ("g_silu_mul" in _todo or "g_silu_mul_lv" in _todo) and _lib:
        # SwiGLU g_silu_mul (f = silu(f) * u in place) proves its vector bound only for the program's constant width: a kt_ copy with it
        _FW = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
        _copies = [ktest_variants.width_copy(_lib, k, _FW) for k in ("g_silu_mul", "g_silu_mul_lv") if k in _todo]
        if all(_copies) and "g_silu_mul" in _todo:
            _helpers = "".join(_copies)
            cases += _copies
            _f = (2 * _brng.standard_normal((3, _FW))).astype(np.float32); _u = _brng.standard_normal((3, _FW)).astype(np.float32)
            save("smc_f", _f); save("smc_u", _u); save("smc_y", (ffn_act(_f.astype(np.float64)) * _u).astype(np.float32))
            cases.append(f"""check.case public @silu_mul_const {{
  %t = check.literal value(3) : index
  %n = check.literal value({_FW}) : index
  %f = check.file.read.npy path("smc_f{KS}.npy") : tensor<3x{_FW}xf32>
  %u = check.file.read.npy path("smc_u{KS}.npy") : tensor<3x{_FW}xf32>
  %e = check.file.read.npy path("smc_y{KS}.npy") : tensor<3x{_FW}xf32>
  kernel.launch @kt_g_silu_mul[%t](%t, %n, %f, %u) : [index](index, index, tensor<3x{_FW}xf32>, tensor<3x{_FW}xf32>)
  check.expect.close actual(%f) expected(%e) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{_FW}xf32>
  check.return
}}
""")
    cases += ktest_variants.listed_cases(cases, _lib, pkg_launched() - cases_launched(), save, KS)
    cases += ktest_variants.clones(cases, _lib + _helpers, pkg_launched() - cases_launched(), save, KS, lambda f: np.load(os.path.join(out, f)))
    for _k in sorted(pkg_launched() - cases_launched()):
        print(f"coverage: no case launches {_k}")
if flash2_deep_from(cfg):   # gen_llm.py launches the deep pairs' kernel after every one-tile prefill flash launch
    cases = [re.sub(r"^( *)kernel\.launch @g_attention_flash2\[(.*)$", r"\g<0>\n\1kernel.launch @g_attention_flash2_deep[\2", c,
                    flags=re.M) for c in cases] + DEEP_CASES   # these launch the two kernels as they test them
# Layers with fewer query heads (cfg layer_heads) run gen_llm.py's _h<heads> attention kernels: this script's attention
# chain and flash cases at that head count, from a child run whose kernels, cases and files take the suffix.
if KS:
    cases = [re.sub(r"check\.case public @(\w+) \{", rf"check.case public @\1{KS} {{", re.sub(
        r"@(g_qk_rope_store|g_attention_split|g_attention_combine|g_gate_heads|g_attention_flash2(?:_deep|_partial)?)\[", rf"@\1{KS}[", c))
        .replace('.npy")', f'{KS}.npy")') for c in cases if re.match(r"\s*check\.case public @(attention_chain|attention_span|flash_prefill)", c)]
for h in sorted(set(cfg.get("layer_heads") or []) - {QH}):
    hc = os.path.join(out, f"cfg_h{h}.json"); json.dump(dict(cfg, heads=h, layer_heads=None), open(hc, "w"))
    import subprocess
    subprocess.run([sys.executable, os.path.abspath(__file__), hc, out], check=True,
                   env=dict(os.environ, KTEST_HEADS_SFX=f"_h{h}", GEMM_TESTS="0", DRAFTER_TESTS="0", MOE_TESTS="0"))
    cases.append(open(os.path.join(out, f"cases_h{h}.loom-test")).read())
    os.remove(hc); os.remove(os.path.join(out, f"cases_h{h}.loom-test"))
if NC:
    _vn = [0]
    def _with_vis(m):
        ind, kern, grid, args, gtypes, types = m.groups(); a = args.split(", "); ty = types.split(", ")
        if len(a) != 12:   # already has %vis (prefill_cont_case)
            return m.group(0)
        n = re.match(r"tensor<(\d+)x4xi32>", ty[7]).group(1); k = _vn[0]; _vn[0] += 1
        return (f"{ind}%vz_ids{k} = check.generate.fill value(0) : tensor<{n}xi32>\n{ind}%vz_meta{k} = check.generate.fill value(0) : tensor<4xi32>\n"
                f"{ind}%vz_vis{k} = check.generate.fill value(0) : tensor<{n}xi32>\n"
                f"{ind}kernel.launch @g_token_vis[{a[0]}]({a[0]}, %vz_ids{k}, %vz_meta{k}, {a[7]}, %vz_vis{k}) : [index](index, tensor<{n}xi32>, tensor<4xi32>, {ty[7]}, tensor<{n}xi32>)\n"
                f"{ind}kernel.launch @{kern}[{grid}]({args}, %vz_vis{k}) : [{gtypes}]({types}, tensor<{n}xi32>)")
    cases = [re.sub(r"^( *)kernel\.launch @(g_attention_flash2(?:_partial)?(?:_h\d+)?)\[(.*?)\]\((.*?)\) : \[(.*?)\]\((.*)\)$", _with_vis, c, flags=re.M) for c in cases]
# hrx-loom 0.1.0: float comparison is check.expect.approximate with the actual and expected types.
text = re.sub(r"check\.expect\.close (actual\(.*\)) : (.*)$", r"check.expect.approximate \1 : \2, \2", "\n".join(cases), flags=re.M)
open(os.path.join(out, f"cases{KS}.loom-test"), "w", newline="\n").write(text)
print("wrote", len(cases), "cases")
