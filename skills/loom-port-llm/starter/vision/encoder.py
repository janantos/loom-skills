"""Vision encoder plan for a GGUF mmproj: config from metadata + an ordered list of kernel launches.
Backends render the plan into a loom-test check.case (whole-encoder test) or a command program (serving)."""
import math, os
try:   # the GGUF projector reader; a safetensors checkpoint (config_st) needs neither gguf nor numpy
    import gguf
except ImportError:
    gguf = None
import gen_vision as G

FAMILIES = ("gemma4v", "qwen3vl_merger", "qwen2.5vl_merger", "muse-glimmer", "granite4_vision", "gemma3")
GEMMA3 = "gemma3"   # SigLIP at one fixed letterboxed size (no rotary), k x k average pool, RMSNorm, input projection
GRANITE = "granite4_vision"   # llava-next anyres tiles (overview + grid), SigLIP per tile, one WindowQFormer block per feature layer
QWEN_VL = ("qwen3vl_merger", "qwen2.5vl_merger")   # 2x2-block token order, vision M-RoPE, 2x2 merge MLP

def _kv(r, k, default=None):
    f = r.fields.get(k)
    if f is None: return default
    if f.types[0] == gguf.GGUFValueType.STRING: return bytes(f.parts[f.data[0]]).decode()
    v = [f.parts[i].tolist()[0] for i in f.data]
    return v[0] if len(v) == 1 else v

GGML_FMT = {"F16": "f16", "BF16": "bf16", "F32": "f32"}

def config(path):
    r = gguf.GGUFReader(path)
    fam = _kv(r, "clip.vision.projector_type") or _kv(r, "clip.projector_type")
    if fam not in FAMILIES:
        raise SystemExit(f"STOP: vision projector '{fam}' has no encoder plan yet (see the loom-kb vision node (`kb.py route --facets vision`))")
    tens = {t.name: dict(type=t.tensor_type.name, shape=[int(x) for x in t.shape], bytes=int(t.n_bytes)) for t in r.tensors
            if not t.name.startswith(("a.", "mm.a."))}
    E = _kv(r, "clip.vision.embedding_length"); NH = _kv(r, "clip.vision.attention.head_count")
    c = dict(family=fam, patch=_kv(r, "clip.vision.patch_size"), E=E, NH=NH, D=E // NH,
             ffn=_kv(r, "clip.vision.feed_forward_length"), layers=_kv(r, "clip.vision.block_count"),
             eps=_kv(r, "clip.vision.attention.layer_norm_epsilon", 1e-6), out=_kv(r, "clip.vision.projection_dim"),
             mean=_kv(r, "clip.vision.image_mean"), std=_kv(r, "clip.vision.image_std"), tensors=tens)
    c["merge"] = 3 if fam == "gemma4v" else 2
    c["merge"] = _kv(r, "clip.vision.spatial_merge_size", c["merge"]) if fam != "gemma4v" else _kv(r, "clip.vision.projector.scale_factor", 3)
    if fam == GEMMA3:   # llama.cpp mtmd-model.cpp: n_merge 4 unless the projector says otherwise (tinygemma3)
        c["merge"] = _kv(r, "clip.vision.projector.scale_factor", 4)
    c["fmt"] = GGML_FMT[tens["v.blk.0.ffn_up.weight"]["type"]]
    if "v.position_embd.weight" in tens:   # learned positions (Qwen2.5-VL has none: rotary only)
        c["pos_n"] = tens["v.position_embd.weight"]["shape"][1]
        if fam != "gemma4v": c["pos_n"] = int(round(math.sqrt(c["pos_n"])))
    if fam == GRANITE:
        return _granite_config(r, c, tens)
    if fam == GEMMA3:   # one image_size x image_size canvas; mm.input_projection stored [E, out] (llama.cpp transposes it)
        c.update(tile=_kv(r, "clip.vision.image_size"), out=tens["mm.input_projection.weight"]["shape"][0], deepstack=[],
                 act="silu" if _kv(r, "clip.use_silu") else "gelu_tanh")
        side = c["tile"] // c["patch"]
        if side * side != c.get("pos_n", 0) ** 2 or side % c["merge"] or tens["mm.input_projection.weight"]["shape"][1] != E:
            raise SystemExit(f"STOP: gemma3 projector layout not supported (image {c['tile']} / patch {c['patch']}, positions {c.get('pos_n')}^2, merge {c['merge']})")
        c["out_row"] = c["out"]
        return c
    c["out"] = tens["mm.input_projection.weight" if fam == "gemma4v" else "mm.2.weight"]["shape"][1]
    # Window attention: full attention in every wa_pattern-th layer, the others within window x window patches
    # (Muse-Glimmer: 4 and its position grid, plus the last layer; Qwen2.5-VL: n_wa_pattern and 112 pixels)
    if fam == "muse-glimmer":
        c["wa_pattern"], c["window"] = 4, c["pos_n"]
    elif _kv(r, "clip.vision.n_wa_pattern", 0):
        c["wa_pattern"] = _kv(r, "clip.vision.n_wa_pattern")
        c["window"] = 112 // c["patch"]   # llama.cpp: 112 pixels (attn_window_size unset for this family)
    c["act"] = "silu" if _kv(r, "clip.use_silu") else "gelu_tanh"   # ViT FFN (llama.cpp clip.use_silu / use_gelu)
    # DeepStack (Qwen3-VL): ViT layers whose merged output goes through its own merger (v.deepstack.N.*); each
    # output row is the main projection followed by one projection per such layer (llama.cpp concatenates them
    # along the feature dimension), and the text model adds slice k+1 to its hidden state after layer k.
    flags = _kv(r, "clip.vision.is_deepstack_layers")
    c["deepstack"] = [i for i, f in enumerate(flags if isinstance(flags, list) else [flags] if flags is not None else []) if f]
    missing = [i for i in c["deepstack"] if f"v.deepstack.{i}.fc2.weight" not in tens]
    if missing:
        raise SystemExit(f"STOP: deepstack layers {missing} have no v.deepstack.N.* tensors")
    c["out_row"] = c["out"] * (1 + len(c["deepstack"]))
    return c

def _granite_config(r, c, tens):
    """granite4_vision: tile size, anyres candidates, the WindowQFormer blocks (llama.cpp mtmd-model.cpp / granite4-vision.cpp)."""
    feat = _kv(r, "clip.vision.feature_layer"); offs = _kv(r, "clip.vision.projector.spatial_offsets")
    feat = feat if isinstance(feat, list) else [feat]; offs = offs if isinstance(offs, list) else [offs]
    pp = _kv(r, "clip.vision.image_grid_pinpoints")
    c.update(tile=_kv(r, "clip.vision.image_size"), pinpoints=[(pp[i], pp[i + 1]) for i in range(0, len(pp), 2)],
             feature_layers=feat, spatial_offsets=offs, qf_window=_kv(r, "clip.vision.projector.window_side"),
             qf_query=_kv(r, "clip.vision.projector.query_side"), qf_head=64, qf_eps=1e-12, deepstack=[], merge=2)
    side = c["tile"] // c["patch"]
    if len(feat) != len(offs) or c["qf_window"] != 2 * c["qf_query"] or side % c["qf_window"] or side * side != c["pos_n"] ** 2 \
            or any(f"v.proj_blk.{b}.linear.weight" not in tens for b in range(len(feat))) or max(feat) >= c["layers"]:
        raise SystemExit(f"STOP: granite4_vision projector layout not supported (feature layers {feat}, offsets {offs}, window "
                         f"{c['qf_window']} / query {c['qf_query']}, tile {c['tile']} / patch {c['patch']})")
    c["out"] = tens["v.proj_blk.0.linear.weight"]["shape"][1]
    c["out_row"] = c["out"] * len(feat)
    c["qf_ffn"] = tens["v.proj_blk.0.ffn_up.weight"]["shape"][1]
    c["act"] = "silu" if _kv(r, "clip.use_silu") else "gelu_tanh"   # the SigLIP FFN (llama.cpp clip.use_gelu: tanh GELU)
    c["out_side"] = side // c["qf_window"] * c["qf_query"]   # rows per tile: out_side^2
    return c

def granite_max_rows(c):
    """Largest row count of one image: the overview plus the biggest unpadded candidate grid with its newlines."""
    o = c["out_side"]
    return o * o + max((h // c["tile"]) * o * ((w // c["tile"]) * o + 1) for w, h in c["pinpoints"])

def config_st(vision):
    """The encoder config of a safetensors checkpoint's tower: cfg["vision"] as inspect_safetensors.py wrote it (st_source.py).
    The plan names tensors as the mmproj converter does; c["tensors"][name]["hf"] is the checkpoint key the program reads."""
    c = dict(vision["config"])
    c["family"] = vision["family"]
    c["tensors"] = {n: dict(t) for n, t in vision["tensors"].items()}
    c["hf"] = {n: t["hf"] for n, t in c["tensors"].items()}
    return c

def fmt_of(c, name):
    return GGML_FMT[c["tensors"][name]["type"]]

class Plan:
    """Ordered launches over named buffers. Buffers: dict name -> (rows_expr, width, dtype). Weights by tensor name."""
    def __init__(s, c):
        s.c = c; s.kernels = {}; s.ops = []
    def k(s, made):
        name, src = made; s.kernels[name] = src; return name
    def launch(s, kern, grid, args):
        s.ops.append((kern, grid, args))

def build(c):
    """Returns Plan. Runtime scalars: %T (tokens), %Tp (padded), %gw, %gh, %M (merged tokens), %Mp (padded),
    %n_pix (h*w*3). Buffers: pix u8 -> pixf, h, x, q, k, v, o, a, f, g, xs, x16, sc, m_in, m1, m2, out."""
    p = Plan(c); fam = c["family"]; E, NH, D, FF, P = c["E"], c["NH"], c["D"], c["ffn"], c["patch"]
    W = lambda n: ("W", n)          # weight reference
    B = lambda n: ("B", n)          # activation buffer
    S = lambda n: ("S", n)          # runtime scalar
    rs = p.k(G.row_scale()); scaled = {}
    def attn_full(D_, NH_, S_, oq, ok, ov, sc):   # full-image attention: the WMMA kernel (choice vision.attn.wmma)
        if os.environ.get("VISION_ATTN_WMMA", "0") == "1":
            return G.attention_seg_wmma(D_, NH_, S_, sc, 0, 0, OQ=oq, OK=ok, OV=ov)
        return G.attention(D_, NH_, S_, oq, ok, ov, sc)
    def lin(xbuf, K, N, wname, ybuf, rows, act="none", bias=None, clamp_pref=None):
        src = xbuf
        if clamp_pref and (clamp_pref + ".input_min") in c["tensors"]:
            cl = p.k(G.clamp()); p.launch(cl, [S(f"{rows}*{K}")], [S(f"{rows}*{K}"), B(xbuf), W(clamp_pref + ".input_min"), W(clamp_pref + ".input_max"), B("xs")]); src = "xs"
        # x16 / sc already hold this input when the last row scale was of (src, rows, K) and nothing since wrote src, x16 or sc
        # (the q / k / v projections of one normed input; choice vision.scale_reuse, VISION_SCALE_REUSE=1)
        key = (src, rows, K); last = scaled.get("key")
        reuse = last == key and os.environ.get("VISION_SCALE_REUSE", "0") == "1" and all(
            op[2][-1] not in (B(src), B("x16"), B("sc")) for op in p.ops[scaled["at"]:])
        if not reuse:
            p.launch(rs if K % 8 == 0 else p.k(G.row_scale(K)), [S(rows + "p")], [S(rows + "p"), S(str(K)), B(src), B("sc"), B("x16")])
            scaled.update(key=key, at=len(p.ops))
        gm = p.k(G.gemm(fmt_of(c, wname), K, N))
        p.launch(gm, [S(rows + "p"), S(str(N))], [S(rows + "p"), S(str(K)), S(str(N)), B("x16"), B("sc"), W(wname), B(ybuf)])
        if bias is not None and bias in c["tensors"]:
            ba = p.k(G.bias_act(N, act)); p.launch(ba, [S(rows)], [S(rows), B(ybuf), W(bias), B(ybuf)])
        elif act != "none":
            ew = p.k(G.ew(act)); p.launch(ew, [S(f"{rows}*{N}")], [S(f"{rows}*{N}"), B(ybuf), B(ybuf)])
        if clamp_pref and (clamp_pref + ".output_min") in c["tensors"]:
            cl = p.k(G.clamp()); p.launch(cl, [S(f"{rows}*{N}")], [S(f"{rows}*{N}"), B(ybuf), W(clamp_pref + ".output_min"), W(clamp_pref + ".output_max"), B(ybuf)])
    def norm(xbuf, ybuf, rows, width, mode, w=None, b=None, eps=None, tag=""):
        nk = p.k(G.norm(width, mode, c["eps"] if eps is None else eps, tag))
        p.launch(nk, [S(rows)], [S(rows), B(xbuf)] + ([W(w)] if w else []) + ([W(b)] if b else []) + [B(ybuf)])
    def place(xbuf, rows, k):   # [rows, out] -> slice k of the [rows, out_row] output
        pk_ = p.k(G.place_cols(c["out"], c["out_row"], k * c["out"])); p.launch(pk_, [S(rows)], [S(rows), B(xbuf), B("out")])
    def add(xbuf, ybuf, rows, width):
        ak = p.k(G.ew("add")); p.launch(ak, [S(f"{rows}*{width}")], [S(f"{rows}*{width}"), B(xbuf), B(ybuf), B(xbuf)])
    # --- pixels + patch embedding + positions ---
    order = "block2" if fam in QWEN_VL else "raster"
    def nmode(w):   # LayerNorm when the norm has a bias, else RMSNorm with weight (Qwen2.5-VL)
        return ("ln", w + ".weight", w + ".bias") if w + ".bias" in c["tensors"] else ("rmsw", w + ".weight", None)
    pk = p.k(G.pixels(c["mean"], c["std"], scale2=(fam == "gemma4v")))
    p.launch(pk, [S("n_pix")], [S("n_pix"), B("pix"), B("pixf")])
    hf3d = c.get("patch_layout") == "hf3d"   # the checkpoint's conv3d weight [E, 3, 2, P, P]: both temporal taps in one tensor
    dual = hf3d or "v.patch_embd.weight.1" in c["tensors"]; bias = "v.patch_embd.bias" in c["tensors"]
    pfmt = fmt_of(c, "v.patch_embd.weight"); KP = 3 * P * P
    if not dual and KP % 64 == 0 and E % 64 == 0 and pfmt in ("f16", "bf16", "f32") and os.environ.get("VISION_PATCH_GEMM", "0") == "1":
        # im2col into the f16 GEMM operand + the WMMA GEMM (the weight [E, 3, P, P] is the GEMM's [N, K] as stored)
        ik = p.k(G.patch_im2col(P, order)); p.launch(ik, [S("Tp")], [S("Tp"), S("T"), S("gw"), S("img_w"), B("pixf"), B("x16"), B("sc")])
        gm = p.k(G.gemm(pfmt, KP, E)); p.launch(gm, [S("Tp"), S(str(E))], [S("Tp"), S(str(KP)), S(str(E)), B("x16"), B("sc"), W("v.patch_embd.weight"), B("h")])
        if bias:
            ba = p.k(G.bias_act(E, "none")); p.launch(ba, [S("T")], [S("T"), B("h"), W("v.patch_embd.bias"), B("h")])
    else:
        pe = p.k(G.patch_embed(P, E, pfmt, order, dual, bias, layout="hf3d" if hf3d else "gguf"))
        p.launch(pe, [S("T")], [S("T"), S("gw"), S("img_w"), B("pixf"), W("v.patch_embd.weight")] + ([W("v.patch_embd.weight.1")] if dual and not hf3d else []) + ([W("v.patch_embd.bias")] if bias else []) + [B("h")])
    if fam == GRANITE:
        _granite(p, c, lin, norm, add)
        return p
    if fam == GEMMA3:   # the fixed grid: one learned position per patch, as stored
        pk2 = p.k(G.pos_tile(E, c["pos_n"] ** 2)); p.launch(pk2, [S("T")], [S("T"), W("v.position_embd.weight"), B("h")])
    elif fam == "gemma4v":
        pk2 = p.k(G.pos_xy(E, c["pos_n"])); p.launch(pk2, [S("T")], [S("T"), S("gw"), W("v.position_embd.weight"), B("h")])
    elif "v.position_embd.weight" in c["tensors"]:
        pk2 = p.k(G.pos_interp(E, c["pos_n"], order, align_corners=(fam in QWEN_VL)))
        p.launch(pk2, [S("T")], [S("T"), S("gw"), S("gh"), W("v.position_embd.weight"), B("h")])
    if "v.pre_ln.weight" in c["tensors"]:
        norm("h", "h", "T", E, "ln", "v.pre_ln.weight", "v.pre_ln.bias")
    scale = 1.0 if fam == "gemma4v" else D ** -0.5
    for i in range(c["layers"]):
        b = f"v.blk.{i}."
        if fam == "gemma4v":
            norm("h", "x", "T", E, "rmsw", b + "ln1.weight")
            for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
                lin("x", E, E, b + nm + ".weight", buf, "T", clamp_pref=b + nm)
            norm("q", "q", "T*NH", D, "rmsw", b + "attn_q_norm.weight"); norm("k", "k", "T*NH", D, "rmsw", b + "attn_k_norm.weight")
            norm("v", "v", "T*NH", D, "rms")
            for buf in ("q", "k"):
                rk = p.k(G.rope("gemma_halves", D, NH, E, 0, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B(buf)])
            ak = p.k(attn_full(D, NH, E, 0, 0, 0, scale)); p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
            lin("o", E, E, b + "attn_out.weight", "a", "T", clamp_pref=b + "attn_out")
            norm("a", "a", "T", E, "rmsw", b + "attn_post_norm.weight"); add("h", "a", "T", E)
            norm("h", "x", "T", E, "rmsw", b + "ln2.weight")
            lin("x", E, FF, b + "ffn_gate.weight", "g", "T", clamp_pref=b + "ffn_gate")
            lin("x", E, FF, b + "ffn_up.weight", "f", "T", clamp_pref=b + "ffn_up")
            gk = p.k(G.ew("gate_gelu_tanh")); p.launch(gk, [S(f"T*{FF}")], [S(f"T*{FF}"), B("g"), B("f"), B("f")])
            lin("f", FF, E, b + "ffn_down.weight", "a", "T", clamp_pref=b + "ffn_down")
            norm("a", "a", "T", E, "rmsw", b + "ffn_post_norm.weight"); add("h", "a", "T", E)
        else:
            norm("h", "x", "T", E, *nmode(b + "ln1"))
            if b + "attn_qkv.weight" in c["tensors"]:
                lin("x", E, 3 * E, b + "attn_qkv.weight", "q", "T", bias=b + "attn_qkv.bias")
                for off in (0, E):
                    rk = p.k(G.rope("qwen_vision", D, NH, 3 * E, off, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B("q")])
                ak = p.k(attn_full(D, NH, 3 * E, 0, E, 2 * E, scale)); p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("q"), B("q"), B("o")])
            else:
                for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
                    lin("x", E, E, b + nm + ".weight", buf, "T", bias=b + nm + ".bias")
                for buf in ("q", "k") if fam != GEMMA3 else ():   # SigLIP (gemma3): learned positions only
                    rk = p.k(G.rope("qwen_vision" if fam in QWEN_VL else "normal_halves", D, NH, E, 0, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B(buf)])
                glob = "window" not in c or (i + 1) % c["wa_pattern"] == 0 or (fam == "muse-glimmer" and i == c["layers"] - 1)
                ak = p.k(attn_full(D, NH, E, 0, 0, 0, scale) if glob else G.attention(D, NH, E, 0, 0, 0, scale, window=c["window"], order=order))
                p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
            lin("o", E, E, b + "attn_out.weight", "a", "T", bias=b + "attn_out.bias"); add("h", "a", "T", E)
            norm("h", "x", "T", E, *nmode(b + "ln2"))
            if b + "ffn_gate.weight" in c["tensors"]:   # gated FFN (Qwen2.5-VL: SiLU): act(gate) * up
                lin("x", E, FF, b + "ffn_gate.weight", "g", "T", bias=b + "ffn_gate.bias")
                lin("x", E, FF, b + "ffn_up.weight", "f", "T", bias=b + "ffn_up.bias")
                gk = p.k(G.ew("gate_" + c["act"])); p.launch(gk, [S(f"T*{FF}")], [S(f"T*{FF}"), B("g"), B("f"), B("f")])
            else:
                lin("x", E, FF, b + "ffn_up.weight", "f", "T", act="gelu_erf" if fam == "muse-glimmer" else c["act"], bias=b + "ffn_up.bias")
            lin("f", FF, E, b + "ffn_down.weight", "a", "T", bias=b + "ffn_down.bias"); add("h", "a", "T", E)
        if i in c["deepstack"]:   # this layer's merged output through its own merger, into output slice k + 1
            d = f"v.deepstack.{i}."; k = c["deepstack"].index(i) + 1; wm = E * c["merge"] ** 2
            norm("h", "x", "M", wm, "ln", d + "norm.weight", d + "norm.bias")
            lin("x", wm, c["tensors"][d + "fc1.weight"]["shape"][1], d + "fc1.weight", "m1", "M", act="gelu_tanh", bias=d + "fc1.bias")
            lin("m1", c["tensors"][d + "fc1.weight"]["shape"][1], c["out"], d + "fc2.weight", "dso", "M", bias=d + "fc2.bias")
            place("dso", "M", k)
    # --- merge + projector ---
    m = c["merge"]
    if fam == "gemma4v":
        pk3 = p.k(G.avgpool(E, m, math.sqrt(E))); p.launch(pk3, [S("M")], [S("M"), S("gw"), S("T"), B("h"), B("m_in")])
        if "v.std_bias" in c["tensors"]:
            raise SystemExit("STOP: gemma4v std_bias/std_scale not implemented yet")
        norm("m_in", "m_in", "M", E, "rms")
        lin("m_in", E, c["out"], "mm.input_projection.weight", "out", "M", clamp_pref="mm.input_projection")
    elif fam == GEMMA3:   # llama.cpp siglip.cpp: post_ln, k x k average pool (raster), RMSNorm * soft_emb_norm, projection
        norm("h", "x", "T", E, "ln", "v.post_ln.weight", "v.post_ln.bias")
        pk3 = p.k(G.avgpool(E, m, 1.0)); p.launch(pk3, [S("M")], [S("M"), S("gw"), S("T"), B("x"), B("m_in")])
        norm("m_in", "m_in", "M", E, "rmsw", "mm.soft_emb_norm.weight")
        mk = p.k(G.matmul_kn(E, c["out"], fmt_of(c, "mm.input_projection.weight")))
        p.launch(mk, [S("M")], [S("M"), B("m_in"), W("mm.input_projection.weight"), B("out")])
    elif fam in QWEN_VL:
        norm("h", "x", "T", E, *nmode("v.post_ln"))
        hid = c["tensors"]["mm.0.weight"]["shape"][1]
        lin("x", 4 * E, hid, "mm.0.weight", "m1", "M", act="gelu_tanh", bias="mm.0.bias")
        if c["deepstack"]:
            lin("m1", hid, c["out"], "mm.2.weight", "dso", "M", bias="mm.2.bias"); place("dso", "M", 0)
        else:
            lin("m1", hid, c["out"], "mm.2.weight", "out", "M", bias="mm.2.bias")
    else:
        norm("h", "x", "T", E, "ln", "v.post_ln.weight", "v.post_ln.bias")
        sk = p.k(G.shuffle(E, m)); p.launch(sk, [S("M")], [S("M"), S("gw"), S("T"), B("x"), B("m_in")])
        h1 = c["tensors"]["mm.0.weight"]["shape"][1]; h2 = c["tensors"]["mm.1.weight"]["shape"][1]
        lin("m_in", E * m * m, h1, "mm.0.weight", "m1", "M", act="gelu_erf")
        lin("m1", h1, h2, "mm.1.weight", "m2", "M", act="gelu_erf")
        lin("m2", h2, c["out"], "mm.2.weight", "out", "M")
    return p

def buffers(c, T, M):
    """Element counts (f32 unless noted) per buffer for T tokens / M merged tokens (rows padded)."""
    Tp = -(-T // 256) * 256; Mp = -(-M // 64) * 64
    return {n: (Tp if r == "Tp" else Mp) * w for n, (r, w, _) in buffer_exprs(c).items()}

def buffer_exprs(c):
    """name -> (rows variable 'Tp' | 'Mp', width in elements, bytes per element) for the command program."""
    E, FF = c["E"], c["ffn"]
    mats = ["mm.0.weight", "mm.1.weight"] + [f"v.deepstack.{i}.fc1.weight" for i in c.get("deepstack", [])]
    hid = max([c["tensors"][n]["shape"][1] for n in mats if n in c["tensors"]] + [1])
    wide = max(FF, 3 * E, E * c["merge"] ** 2, hid, c["out"])
    xw = 4 * E if c["family"] in QWEN_VL else E
    b = dict(h=("Tp", E, 4), x=("Tp", xw, 4), q=("Tp", 3 * E, 4), k=("Tp", E, 4), v=("Tp", E, 4), o=("Tp", E, 4), a=("Tp", E, 4),
             f=("Tp", FF, 4), g=("Tp", FF, 4), xs=("Tp", wide, 4), x16=("Tp", wide, 2), sc=("Tp", 2, 4),
             m_in=("Mp", E * c["merge"] ** 2, 4), m1=("Mp", hid, 4), m2=("Mp", hid, 4), out=("Mp", c.get("out_row", c["out"]), 4))
    if c.get("deepstack"):   # one projection's rows before they are placed in the wide output row
        b["dso"] = ("Mp", c["out"], 4)
    if c["family"] == GRANITE:   # the kept feature layers and the QFormer keys (T rows), the QFormer query side (M rows)
        for l in sorted({l for l in c["feature_layers"] if l != c["layers"] - 1}):
            b[f"l{l}"] = ("Tp", E, 4)
        b["ein"] = ("Tp", E, 4)
        for n in ("qi", "qn", "sq", "sk", "sv", "so", "sa", "ca", "fd"):
            b[n] = ("Mp", E, 4)
        b["fu"] = ("Mp", c["qf_ffn"], 4); b["dso"] = ("Mp", c["out"], 4)
        for n in ("m_in", "m1", "m2", "g"):
            del b[n]
    return b

def _granite(p, c, lin, norm, add):
    """granite4_vision after the patch embedding of the stacked tiles (T = tiles * side^2 tokens, M = tiles * out_side^2
    rows): per-tile positions, the SigLIP layers with per-tile attention (no rotary, no pre/post norm), the feature
    layers kept, one WindowQFormer block per (feature layer, spatial offset) into its slice of the tile rows, then the
    anyres assembly into the image's rows (R: overview, the unpadded grid rows, a newline row after each)."""
    E, NH, D, FF = c["E"], c["NH"], c["D"], c["ffn"]; side = c["tile"] // c["patch"]; n = side * side
    W = lambda x: ("W", x); B = lambda x: ("B", x); S = lambda x: ("S", x)
    pk = p.k(G.pos_tile(E, n)); p.launch(pk, [S("T")], [S("T"), W("v.position_embd.weight"), B("h")])
    last = c["layers"] - 1; keep = sorted({l for l in c["feature_layers"] if l != last})
    for i in range(c["layers"]):
        b = f"v.blk.{i}."
        norm("h", "x", "T", E, "ln", b + "ln1.weight", b + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            lin("x", E, E, b + nm + ".weight", buf, "T", bias=b + nm + ".bias")
        wm = n % 64 == 0 and os.environ.get("VISION_ATTN_WMMA", "0") == "1"   # the WMMA segment attention (choice vision.attn.wmma, VISION_ATTN_WMMA=1)
        ak = p.k(G.attention_seg_wmma(D, NH, E, D ** -0.5, n, n) if wm else G.attention_seg_lds(D, NH, E, D ** -0.5, n, n) if n % 64 == 0
                 else G.attention(D, NH, E, 0, 0, 0, D ** -0.5, qseg=n, kseg=n))
        p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
        lin("o", E, E, b + "attn_out.weight", "a", "T", bias=b + "attn_out.bias"); add("h", "a", "T", E)
        norm("h", "x", "T", E, "ln", b + "ln2.weight", b + "ln2.bias")
        lin("x", E, FF, b + "ffn_up.weight", "f", "T", act=c["act"], bias=b + "ffn_up.bias")
        lin("f", FF, E, b + "ffn_down.weight", "a", "T", bias=b + "ffn_down.bias"); add("h", "a", "T", E)
        if i in keep:
            ck = p.k(G.copy()); p.launch(ck, [S(f"T*{E}")], [S(f"T*{E}"), B("h"), B(f"l{i}")])
    hq, qe, win, qs, QF, out = c["qf_head"], c["qf_eps"], c["qf_window"], c["qf_query"], c["qf_ffn"], c["out"]
    for bi, (layer, off) in enumerate(zip(c["feature_layers"], c["spatial_offsets"])):
        b = f"v.proj_blk.{bi}."
        norm("h" if layer == last else f"l{layer}", "x", "T", E, "ln", b + "norm.weight", b + "norm.bias")
        gk = p.k(G.qf_gather(E, side, win, "copy")); p.launch(gk, [S("T")], [S("T"), B("x"), W(b + "img_pos"), B("ein")])
        gk = p.k(G.qf_gather(E, side, qs, "avg" if off < 0 else f"pick{off}")); p.launch(gk, [S("M")], [S("M"), B("x"), W(b + "query"), B("qi")])
        norm("qi", "qn", "M", E, "ln", b + "post_norm.weight", b + "post_norm.bias", eps=qe, tag="_qf")
        for nm, buf in (("self_attn_q", "sq"), ("self_attn_k", "sk"), ("self_attn_v", "sv")):
            lin("qn", E, E, b + nm + ".weight", buf, "M", bias=b + nm + ".bias")
        ak = p.k(G.attention(hq, E // hq, E, 0, 0, 0, hq ** -0.5, qseg=qs * qs, kseg=qs * qs))
        p.launch(ak, [S("M")], [S("M"), S("gw"), B("sq"), B("sk"), B("sv"), B("so")])
        lin("so", E, E, b + "self_attn_out.weight", "sa", "M", bias=b + "self_attn_out.bias"); add("sa", "qn", "M", E)
        norm("sa", "sa", "M", E, "ln", b + "self_attn_norm.weight", b + "self_attn_norm.bias", eps=qe, tag="_qf")
        lin("sa", E, E, b + "cross_attn_q.weight", "sq", "M", bias=b + "cross_attn_q.bias")
        lin("ein", E, E, b + "cross_attn_k.weight", "k", "T", bias=b + "cross_attn_k.bias")
        lin("ein", E, E, b + "cross_attn_v.weight", "v", "T", bias=b + "cross_attn_v.bias")
        ak = p.k(G.attention(hq, E // hq, E, 0, 0, 0, hq ** -0.5, qseg=qs * qs, kseg=win * win))
        p.launch(ak, [S("M")], [S("M"), S("gw"), B("sq"), B("k"), B("v"), B("so")])
        lin("so", E, E, b + "cross_attn_out.weight", "ca", "M", bias=b + "cross_attn_out.bias"); add("ca", "sa", "M", E)
        norm("ca", "ca", "M", E, "ln", b + "cross_attn_norm.weight", b + "cross_attn_norm.bias", eps=qe, tag="_qf")
        lin("ca", E, QF, b + "ffn_up.weight", "fu", "M", act="gelu_erf", bias=b + "ffn_up.bias")
        lin("fu", QF, E, b + "ffn_down.weight", "fd", "M", bias=b + "ffn_down.bias"); add("fd", "ca", "M", E)
        norm("fd", "fd", "M", E, "ln", b + "ffn_norm.weight", b + "ffn_norm.bias", eps=qe, tag="_qf")
        lin("fd", E, out, b + "linear.weight", "dso", "M", bias=b + "linear.bias")
        pp = p.k(G.place_perm(out, c["out_row"], bi * out, c["out_side"], qs)); p.launch(pp, [S("M")], [S("M"), B("dso"), B("out")])
    ak = p.k(G.anyres_assemble(c["out_row"], c["tensors"]["v.image_newline"]["shape"][0], c["out_side"]))
    p.launch(ak, [S("R")], [S("R"), S("gx"), S("uw"), S("uox"), S("uoy"), B("out"), W("v.image_newline"), B("final")])
