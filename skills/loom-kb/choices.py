#!/usr/bin/env python3
"""THE choice registry: every knob that changes what the generators emit (programs or model.json), declared once.

A *choice* is a model-affecting generator setting. Generators read each as an environment variable (env stays the internal
transport: build.py resolves the choices of a model, exports the ones that differ from the default, and starts gen_llm.py).
`legacy` is the behaviour of the generators today; introducing the registry changes no program. A new choice is opt-in by
scope: its legacy value is the old behaviour, and only a `scope.json` rule (skills/loom-kb/**/scope.json, resolve.py) or a
model's own `llm_config.json["choices"]` turns it on, for the models and devices that rule names.

Everything the generators read from the environment is in exactly one of two places:
  CHOICES      model-affecting (changes generated programs / model.json), keyed by dotted name by concern
  NOT_CHOICES  {ENV: reason}: paths, test selection, tuning harness, debugging, transport between generators, machine facts
tests/test_choices.py greps the generators and fails when an environment variable is in neither, or when a legacy value
disagrees with the generator's default. A new knob is registered here in the same PR that adds it (kind architecture:
choices.py is a protected core file).

CHOICE(key, type, legacy, env=..., kernels=[...], rows=[...], devices=None, per_target=False, from_pr=None, doc=...)
  key         dotted name by concern: decode.attn.kv_once.d256, prefill.gemm.m256 ...
  type        "bool" | "int" | "str"
  legacy      today's default in the generators, typed (None: the variable is unset and the generator decides)
  env         the environment variable the generators read
  kernels     kernel families the choice can change (for the fleet diff and the scope lint)
  rows        card rows it can move (decode, decode_2k, decode_32k, prefill_1k..prefill_32k, streams4)
  devices     device families the choice can change (None: every device). A key that only changes a gfx12 twin says ["rdna4"]
  per_target  True when one dual-target build can emit different values per device (a twin K / K_rdna4)
  from_pr     the PR (or file) the choice came from
  enc         ("true text", "false text") env spelling of a bool (default "1", "0"); None as false text: variable unset
  derive      f(cfg, values, ctx) -> the model's effective default (cfg-driven flags such as rdna4_f16_ffn, gemm_n_fastest)
  kits        kit examples that carry the knob (None: the plain starter and every kit)
  kit_legacy  {kit example: default} where a reference kit's patched generator defaults differently
  dynamic     the generator computes its default (legacy None): the unset case is "whatever the generator picks"
  experiment  an A/B switch kept for experiments; a scope may set it but no model ships it by default
  execution   a serving setting of one (model, device) preset in model.json (exec.*): no environment variable, no generator, no
              program changes; resolve.device_execution() reads it per device, make_info.py build writes the device preset from it
"""
import re

TYPES = ("bool", "int", "str")
ROWS_DECODE = ["decode", "decode_2k", "decode_32k"]
ROWS_PREFILL = ["prefill_1k", "prefill_2k", "prefill_8k", "prefill_16k", "prefill_32k"]
ROWS_STREAMS = ["streams4"]
ROWS_ALL = ROWS_DECODE + ROWS_PREFILL + ROWS_STREAMS

CHOICES = {}
BY_ENV = {}
NOT_CHOICES = {}
FALSE_WORDS = ("", "0", "false", "no", "off", "none")


class Choice:
    def __init__(self, key, type, legacy, env, kernels=(), rows=(), devices=None, per_target=False, from_pr=None, doc="",
                 enc=("1", "0"), derive=None, kits=None, kit_legacy=None, dynamic=False, experiment=False,
                 generator_defaults=None, execution=False):
        assert type in TYPES, (key, type)
        assert key not in CHOICES and (env is None or env not in BY_ENV), f"duplicate choice {key} / {env}"
        assert (env is None) == bool(execution), f"{key}: an execution choice has no environment variable (and only those)"
        assert re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+", key), key
        self.key, self.type, self.legacy, self.env = key, type, legacy, env
        self.kernels, self.rows, self.devices = list(kernels), list(rows), list(devices) if devices else None
        self.per_target, self.from_pr, self.doc, self.enc = per_target, from_pr, doc, enc
        self.derive, self.kits, self.kit_legacy = derive, kits, dict(kit_legacy or {})
        self.dynamic, self.experiment, self.execution = dynamic, experiment, execution
        # strings (None: no default) the generators pass as the default of this variable; tests compare legacy to them
        self.generator_defaults = generator_defaults
        self.check(legacy) if legacy is not None else None
        CHOICES[key] = self
        if env is not None:
            BY_ENV[env] = self

    # -- values -------------------------------------------------------------------------------------------------
    def check(self, value):
        """VALUE as a typed value of this choice (ValueError otherwise)."""
        if self.type == "bool":
            if isinstance(value, bool):
                return value
        elif self.type == "int":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        elif isinstance(value, str):
            return value
        raise ValueError(f"{self.key}: {value!r} is not a {self.type}")

    def to_env(self, value):
        """The environment spelling of VALUE (None: the variable is unset)."""
        if value is None:
            return None
        if self.type == "bool":
            return self.enc[0] if value else self.enc[1]
        return str(value)

    def default(self, cfg=None, values=None, ctx=None, kit=None):
        """The effective default for a model: derive() of a cfg-driven flag, else the kit's, else legacy."""
        if self.derive is not None and cfg is not None:
            v = self.derive(cfg, values if values is not None else {}, ctx or {})
            if v is not None:
                return v
        return self.kit_legacy.get(kit, self.legacy)

    @property
    def legacy_env(self):
        return self.to_env(self.legacy)

    def as_dict(self):
        return {"key": self.key, "env": self.env, "type": self.type, "legacy": self.legacy, "kernels": self.kernels,
                "rows": self.rows, "devices": self.devices, "per_target": self.per_target, "from_pr": self.from_pr,
                "kits": self.kits, "dynamic": self.dynamic, "experiment": self.experiment, "execution": self.execution,
                "doc": self.doc}


def CHOICE(key, type, legacy, env, **kw):
    return Choice(key, type, legacy, env, **kw)


def EXEC(key, type, doc, rows=(), from_pr=None):
    """An execution choice (see the module docstring): a per-(model, device) serving setting; legacy None = the preset keeps what the
    package's default preset (or the device's fit) says."""
    return Choice(key, type, None, None, rows=rows, execution=True, from_pr=from_pr, doc=doc)


def NOT(reason, *envs):
    for e in envs:
        assert e not in NOT_CHOICES and e not in BY_ENV, e
        NOT_CHOICES[e] = reason


def _twins(cfg, values, ctx):
    """A build for gfx11 only (no rdna4 device) emits no twins."""
    return "rdna4" in ctx["families"] if "families" in ctx else None


def _f16o(cfg, values, ctx):
    """rdna4_f16_ffn (llm_config) turns the gfx12 f16-output swiglu stack on, unless the twins are off."""
    return bool(cfg.get("rdna4_f16_ffn")) and values.get("target.rdna4_twins", True)


def _trim(cfg, values, ctx):
    return True if values.get("prefill.gemm.f16o_swiglu") else None


def _flash_b(cfg, values, ctx):
    return "2" if values.get("prefill.gemm.f16o_swiglu") else None


def _n_fastest(cfg, values, ctx):
    return bool(cfg["gemm_n_fastest"]) if "gemm_n_fastest" in cfg else None


def _mtp_rows(cfg, values, ctx):
    return 8 if ctx.get("draft_kind") == "mtp" else None


def _mtp_cols(cfg, values, ctx):
    return 4 if ctx.get("draft_kind") == "mtp" else None


# ======================================================================================================================
# Targets
# ======================================================================================================================
CHOICE("target.rdna4_twins", "bool", True, "LOOM_RDNA4", kernels=["*_rdna4"], devices=["rdna4"], per_target=False, derive=_twins,
       from_pr="dual_target.py", enc=("1", "0"),
       doc="Emit the gfx12 twins K_rdna4 and the dual-target selection (LOOM_RDNA4=0: gfx11 programs only, byte-identical to the "
           "pre-dual generator).")
CHOICE("target.dual.select", "str", "launch", "LOOM_DUAL_SELECT", kernels=[], rows=ROWS_ALL, devices=["rdna3"], per_target=False,
       from_pr="dual_target.py (refactor, dualprog)", generator_defaults=("launch",),
       doc="Where a dual-target package selects between K and K_rdna4: launch = one template.apply per kernel launch (today); "
           "program = one template.apply per command program that launches a twin (the gfx11 provider is the plain gfx11-only body, as "
           "in a single-target build). No kernel text changes; only the command programs.")

CHOICE("target.library.split", "str", "auto", "LOOM_LIBRARY_SPLIT", kernels=[], rows=ROWS_ALL, devices=["rdna3"], per_target=False,
       from_pr="split_library.py (q38xl fmt)", generator_defaults=("auto",),
       doc="Kernel-library split (split_library.py): auto = a program library deeper than hrx-loom's 16-bit encoding value ids "
           "(encoding kernels beyond ~60,000 values / 4 MB even after dual_target.encodings_first) moves its encoding kernels into "
           "program/llm_kernels_N.loom libraries, launched through kernel.decl lines; every smaller package is byte-identical; "
           "always = split any library with an encoding kernel (tests the path on a small model); off = never (a too-deep file "
           "raises, as before).")

# ======================================================================================================================
# Execution settings of one (model, device) preset (model.json): resolved per device, never part of a program
# ======================================================================================================================
EXEC("exec.prefill_capacity", "int", "Prefill chunk (tokens) of the device's preset; a larger chunk takes more scratch beside the weights "
     "(r9700 fit: 4096 for hidden <= 2048, 1024 for the 27B hybrids).", rows=ROWS_PREFILL, from_pr="#609 #617 #619 #630")
EXEC("exec.context_capacity", "int", "Context tokens one request holds in the device's preset (below the native context where the "
     "memory pool cannot hold the native KV).", rows=ROWS_ALL)
EXEC("exec.pool_capacity", "int", "KV pool positions the device's preset commits (fixed state backing commits it eagerly). hrx-loom 0.2.0 rejects the card field "
     "(the pool is the --memory_bytes budget; --pool_backing=fixed makes it context_capacity): kept only so v0.1-era scope files stay valid, never written to a card.", rows=ROWS_ALL)
EXEC("exec.rows", "int", "Concurrent rows (streams) of the device's preset.", rows=ROWS_STREAMS)
EXEC("exec.draft_depth", "int", "Draft depth of the device's preset (0: undrafted).", rows=ROWS_DECODE)
EXEC("exec.cache_target_bytes", "int", "Sizing target (bytes) of loom-serve's automatic prefix/session caches in the device's preset (hrx-loom 0.2: default 2 GiB, "
     "allocated eagerly by --pool_backing=fixed; 0 disables them). A model whose fixed-backing fit leaves less than that beside weights, KV and workspace "
     "(R9700 Flint, Muse-Glimmer-30B: RESOURCE_EXHAUSTED at the first request, image/draft components unavailable) sets a smaller one.", rows=ROWS_ALL)
EXEC("exec.context_cap", "int", "A measured limit on the context the device serves (the retained prefix state of the 8k/16k rows leaves "
     "no room for a longer request); lowers the fit's served context, which sets context_capacity and pool_capacity.", rows=ROWS_ALL)

# ======================================================================================================================
# Decode attention (attn_rules.py, gen_llm.py)
# ======================================================================================================================
_DA = dict(kernels=["g_attention_split", "g_attention_combine"], rows=ROWS_DECODE + ROWS_STREAMS)
CHOICE("decode.attn.full_blocks", "bool", False, "ATTN_FULL_BLOCKS", per_target=True, devices=["rdna4"],
       kernels=["g_attention_split_rdna4"], rows=ROWS_DECODE + ROWS_STREAMS, from_pr="1145",
       doc="Ordinary paged hd64 decode: bypass per-key masks on fully visible blocks; unsigned edge predicates preserve arithmetic.")
CHOICE("decode.attn.unroll", "int", 16, "ATTN_UNROLL", kit_legacy={"deepseek2": 4}, doc="Keys per decode-attention block.", **_DA)
CHOICE("decode.attn.butterfly", "bool", True, "ATTN_BFLY", doc="A block's key scores in one butterfly all-reduce.", **_DA)
CHOICE("decode.attn.paged", "bool", True, "ATTN_PAGED", doc="16-aligned key blocks, one page lookup each.", **_DA)
CHOICE("decode.attn.ilp", "int", 1, "ATTN_ILP", doc="Independent softmax chains per block (2, 4: no gain on Qwen3.8-27B at 32k).", **_DA)
CHOICE("decode.attn.kv_once", "bool", True, "ATTN_GQA", rows=["decode_32k", "decode_2k"],
       kernels=["g_attention_split"], from_pr="gqa_split",
       doc="Decode split kernel (non-drafting, head_dim 128): K/V loaded once for the G query heads of a KV head; the per-head "
           "body stays under decode.attn.kv_once.from_keys visible keys. Qwen3-4B decode_32k 24.5 -> 28.3 tok/s.")
CHOICE("decode.attn.kv_once.from_keys", "int", 4096, "ATTN_GQA_FROM", rows=["decode_32k"], kernels=["g_attention_split"],
       doc="Visible keys from which the K/V-once body is taken.")
CHOICE("decode.attn.kv_once.drafted", "bool", True, "ATTN_GQA_DRAFT", rows=["decode_32k"], kernels=["g_attention_split"],
       doc="Drafting packages carry the K/V-once body too (Flint 50.1 -> 57-61, Llama-3.1-8B 24.9 -> 29.7 at decode_32k). "
           "False: non-drafting packages only. Not with the segment path.")
CHOICE("decode.attn.kv_once.d256", "bool", True, "ATTN_GQA_D256", per_target=True, rows=["decode_32k"], kernels=["g_attention_split"],
       doc="head_dim 256 (qwen35 hybrids, 252 VGPRs) carries the K/V-once body in drafting packages too.")
CHOICE("decode.attn.kv_once.d64", "bool", False, "ATTN_GQA_D64", rows=["decode_32k", "decode_2k"], kernels=["g_attention_split"],
       from_pr="loom-skills#1711",
       doc="head_dim 64 (Granite 40/8 heads) carries the K/V-once body too. Granite Vision 5.0 4B decode_32k +11-12 % (split "
           "402 -> 320 us per layer), short-context device time unchanged (DevLab port A/B runs 46564220298, 46567993336).")
CHOICE("decode.attn.kv_once.keep_span", "bool", False, "ATTN_GQA_MT", rows=["decode_32k", "decode_2k"], kernels=["g_attention_split"],
       from_pr="loom-skills#1711", experiment=True,
       doc="Non-drafting packages with the K/V-once body keep the multi-token span path too (Granite: no gain, run 46567993336).")
CHOICE("decode.attn.kv_once.block_keys", "int", 8, "ATTN_GQA_U", rows=["decode_32k"], kernels=["g_attention_split"],
       doc="Keys per block of the K/V-once body (Qwen3-30B-A3B kv4 35.2 -> 36.5 tok/s vs 16).")
CHOICE("decode.attn.span.tokens", "int", 4, "ATTN_MT", rows=["decode_32k", "decode_2k"], kernels=["g_attention_split"],
       doc="Verify-span tokens per wave (gen_llm.multi_token_split).")
CHOICE("decode.attn.span.from_pos", "int", 1024, "ATTN_MT_FROM", rows=["decode_32k", "decode_2k"],
       kernels=["g_attention_split"], doc="Position from which the multi-token span path is taken.")
CHOICE("decode.attn.span.min_kv_heads", "int", 8, "ATTN_MT_MIN_KV", rows=["decode_32k", "decode_2k"],
       kernels=["g_attention_split"],
       doc="KV heads from which the span path is taken (8 KV heads +8..2x, 4 KV heads 0/-15 %, <= 2 KV heads -6..-27 %).")
CHOICE("decode.attn.segment", "bool", True, "SEG_ATTN", rows=["decode_32k"], kernels=["g_attention_split", "g_attention_combine"],
       doc="Drafting builds with <= 2 KV heads and head_dim 64/128 decode long spans in segments (False: split kernel everywhere).")
CHOICE("decode.attn.segment.min_ctx", "int", 8192, "SEG_MIN", rows=["decode_32k"], kernels=["g_attention_split"],
       doc="Visible keys from which the segment path applies.")
CHOICE("decode.attn.segment.max_tokens", "int", None, "SEG_TS_MAX", rows=["decode_32k"], kernels=["g_attention_split"], dynamic=True,
       doc="Longest segment (tokens read together); unset: 3 at head_dim 128, else 64.")

# ======================================================================================================================
# Decode matvecs and the head (gen_llm.py, mv_rows.py)
# ======================================================================================================================
_MV = dict(kernels=["g_mv*"], rows=ROWS_DECODE + ROWS_STREAMS)
CHOICE("decode.mv.act_q8", "bool", True, "ACT_Q8", kernels=["g_quant_q8", "g_mv*_q8", "g_head_mv*"], rows=ROWS_ALL,
       doc="Dense decode matvecs read int8 activations (integer dot4), like llama.cpp mul_mat_vec_q.")
CHOICE("decode.mv.butterfly_perm", "bool", True, "MV_BFLY_PERM", doc="Butterfly permutation in the int8 matvec reduction.", **_MV)
CHOICE("decode.mv.head_chunk", "int", 16, "MV_CHUNK", kernels=["g_head_mv*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="Chunks of the int8 head matvec (8 measured no faster).")
CHOICE("decode.head.butterfly_perm", "bool", True, "HEAD_BFLY_PERM", kernels=["g_head_mv*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="Butterfly permutation in the head matvec.")
CHOICE("decode.mv.adapt", "bool", True, "MV_ADAPT", doc="Halve R while a matvec grid is under-filled (False: R=16).", **_MV)
CHOICE("decode.mv.wg1", "int", 4096, "MV_WG1", kit_legacy={"deepseek2": 256}, doc="Workgroup target of 1-token matvecs.", **_MV)
CHOICE("decode.mv.wg4", "int", 128, "MV_WG4", doc="Workgroup target of 4-token matvecs. Setting it makes 1- and 4-token rounding "
       "differ (consistency.py fails): record it in the report.", **_MV)
CHOICE("decode.mv.wg_long", "int", 640, "MV_WG_LONG", doc="Workgroup target of 1-token matvecs with K >= 8192.", **_MV)
CHOICE("decode.mv.q8_r16", "bool", True, "MV_Q8_R16", doc="Int8 multi-token matvecs with 16 rows when n % 16 == 0.", **_MV)
CHOICE("decode.mv.q8_r32", "bool", True, "MV_Q8_R32", doc="Int8 16-token matvecs with 32 rows (pair kernels / K >= 8192).", **_MV)
CHOICE("decode.spec.gdn_copy_split", "int", 1, "GDN_COPY_SPLIT", kernels=["g_gdn_capture*", "g_gdn_restore*"], rows=ROWS_DECODE, devices=["rdna4"], per_target=True,
       doc="Workgroups per token of the gated delta-net capture / restore copies of a drafted step (gfx12 twin; 1 = the one-workgroup-per-token "
           "kernel on both targets). R9700 Qwen3.8-27B MTP 3: 8 = -0.8 ms of a 40 ms step.")
CHOICE("decode.spec.gdn_fold", "bool", False, "GDN_FOLD", enc=("1", None),
       kernels=["g_gdn_conv_bank", "g_gdn_recurrence_rec*", "g_gdn_fold*", "g_gdn_capture*", "g_gdn_restore*"], rows=ROWS_DECODE, from_pr="mxfp4st-ogdn",
       doc="Drafted verification of a gated delta-net hybrid without capture / restore / replay: the verification records each speculative "
           "step's fold factors (raw conv input + key, update scalar per value column, decay per head) and, after acceptance, one launch "
           "folds the accepted steps into every layer's state and one commits the conv histories (gen_gdn.fold_kernels). Published state "
           "bit-identical to the replay's; the verify scratch holds 8 rows per span instead of every epoch token's replay inputs.")
CHOICE("decode.spec.gdn_fold_defer", "bool", False, "GDN_FOLD_DEFER", enc=("1", None),
       kernels=["g_gdn_recurrence_rec*", "g_gdn_fold*", "g_gdn_pend*", "g_gdn_flush"], rows=ROWS_DECODE, from_pr="mxfp4st-defold",
       doc="With decode.spec.gdn_fold: the fold of a drafted verification is deferred. The accepted steps' factors become the writer "
           "slot's pending fold (each slot layer holds 8 steps of keys + dk + decay); the next verification's recurrence applies them in "
           "registers and writes the folded state back (one state read per drafted step instead of two), and every other reader (advance "
           "epochs, publishing spans, forks) applies them first (g_gdn_flush + g_gdn_pend_clear at the program start). Bit-identical to "
           "the eager fold (gen_gdn.defer_kernels).")
CHOICE("decode.mv.pair_proj", "str", "qg", "PAIR_PROJ", kernels=["g_mv*_pair"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="Paired projections: qg (q + gate), kv (k + v), 1 (both), 0 (off). k + v measured no faster end to end.")

# ======================================================================================================================
# Prefill: GEMMs, attention, row scales
# ======================================================================================================================
_PG = dict(kernels=["g_gemm_*"], rows=ROWS_PREFILL)
CHOICE("prefill.gemm.m256", "bool", True, "GEMM_M256", doc="256-row GEMM kernels (_m256) beside the 64/128-row ones.", **_PG)
CHOICE("prefill.gemm.m256_f16o", "bool", False, "GEMM_M256_F16O", kernels=["g_gemm_*swiglu_m256*"], rows=ROWS_PREFILL,
       from_pr="q38pf-gemm", doc="The 256-row swiglu GEMM stores its result as f16 with scales (1, 1) / (0, 0) per live / dead row "
       "(gen_gemm.f16out_m256, f16o_fuse.fuse_gfx11): no f32 round trip and no row-scale pass of the FFN activation.")
CHOICE("prefill.gemm.m256_g32", "bool", False, "GEMM_M256_G32", from_pr="q38pf-gemm", devices=["rdna3"],
       doc="gfx11 m256 GEMM (the gfx12 twin keeps the default dequant): each thread dequantizes its 32 weights of one K-quant group in one piece (q4_k; q6_k with GEMM_M256_G32_FMTS).", **_PG)
CHOICE("prefill.gemm.m256_g32_fmts", "str", "q4_k", "GEMM_M256_G32_FMTS", from_pr="q38pf-gemm", devices=["rdna3"], doc="formats prefill.gemm.m256_g32 applies to.", **_PG)
CHOICE("prefill.gemm.m256_swz", "int", 0, "GEMM_M256_SWZ", from_pr="q38pf-gemm",
       doc="m256 GEMM workgroup order in groups of N output tiles (0: launch order).", **_PG)
CHOICE("prefill.gemm.m256_xclamp", "bool", False, "GEMM_M256_XCLAMP", from_pr="q38pf-gemm",
       doc="m256 GEMM: the next step's activation loads at the clamped K, unconditionally (no scf.if: its yielded loads made the "
       "compiler wait for them right after the barrier on q6_k).", **_PG)
CHOICE("prefill.gemm.m256_mixed", "bool", False, "GEMM_M256_MIXED_F16O", kernels=["g_gemm_*_*_swiglu_m256_f16o", "g_silu_mul*"],
       rows=ROWS_PREFILL, from_pr="q38pf-gemm",
       doc="A layer whose ffn_gate and ffn_up differ in K-quant format (Q4_K_M: q4_k gate + q6_k up) runs, on whole 256-row "
       "epochs, one f16-output swiglu m256 kernel over both weights (gen_gemm.gemm_big256 fmt2) instead of two f32 GEMMs + "
       "g_silu_mul + the row scale of f.")
CHOICE("prefill.gemm.m256_mixed_bal", "bool", False, "GEMM_M256_MIXED_BAL", kernels=["g_gemm_*_*_swiglu_m256_f16o"],
       rows=ROWS_PREFILL, from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="gfx11 mixed-format swiglu m256 (prefill.gemm.m256_mixed): every thread stages 16 values of a gate row and 16 of the "
       "matching up row, so all waves do the same q4_k + q6_k dequant (no wave-uniform branch, the barrier does not wait for the "
       "q6_k waves) and each thread loads only what it dequantizes. The gfx12 twin keeps the branch form.")
CHOICE("prefill.gemm.m256_a32", "bool", False, "GEMM_M256_A32", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="gfx11 m256 GEMM weight addressing (gen_gemm.a32): the thread's row origin proven < 2^31 (32-bit offsets from the buffer's "
       "scalar base instead of 64-bit per-load address arithmetic; every m256 weight tensor must be < 2 GiB), the dequant column split "
       "into the uniform superblock and the thread's slice, and the swiglu gate/up buffer choice from the subgroup id. q6_k store loop "
       "VALU 227 -> 175 per 64 WMMA, q8_0 94 -> 80, mixed 222 -> 177. The gfx12 twins keep the default addressing.", **_PG)
CHOICE("prefill.gemm.m256_edq", "bool", False, "GEMM_M256_EDQ", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="gfx11 m256 GEMM: the next step's weights dequantized right after this step's MMAs (before the overwrite barrier) and "
       "carried as f16, so only the LDS stores sit between the overwrite and publication barriers (not the mixed branch form).", **_PG)
CHOICE("prefill.gemm.m256_ws", "int", 0, "GEMM_M256_WS", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="gfx11 q4_k m256 GEMM through a 2-slot 32-K LDS ring synchronised by LDS counters (gen_gemm_ws): 1 = 8 WMMA + 4 producer "
       "waves (loses 11 %), 2 = every wave fills the next slot and reads the current one (loses 33 %).", **_PG)
CHOICE("prefill.gemm.m256_ws_pd", "int", 1, "GEMM_M256_WS_PD", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="producer load distance in slots of prefill.gemm.m256_ws=1 (1 or 2).", **_PG)
CHOICE("prefill.gemm.m256_xg", "int", 0, "GEMM_M256_XG", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="gfx11 m256 GEMM with A fragments read straight from global memory (gen_gemm_xg): 1 = 256-row tiles, 2 = 512-row "
       "tiles (loses: latency-bound A loads).", **_PG)
CHOICE("prefill.gemm.m256_xg_fmts", "str", "q4_k,q6_k,q8_0,q5_k", "GEMM_M256_XG_FMTS", from_pr="q38pf-gemm2", devices=["rdna3"], doc="formats prefill.gemm.m256_xg applies to.", **_PG)
CHOICE("prefill.gemm.m256_xg_db", "bool", False, "GEMM_M256_XG_DB", from_pr="q38pf-gemm2", devices=["rdna3"],
       doc="double-buffered weight stage of prefill.gemm.m256_xg (one barrier per step).", **_PG)
CHOICE("prefill.gemm.m256_db", "bool", False, "GEMM_M256_DB", from_pr="q38pf-gemm", doc="m256 GEMM with double-buffered 32-K LDS stages (loses).", **_PG)
CHOICE("prefill.gemm.m256_db_fence", "bool", True, "GEMM_M256_DB_FENCE", from_pr="q38pf-gemm", doc="fence after the barrier of prefill.gemm.m256_db.", **_PG)
CHOICE("prefill.gemm.q4_0_native", "bool", False, "GEMM_Q4_0_NATIVE", kernels=["g_gemm_q4_0_*", "g_moe_*q4_0*"], rows=ROWS_PREFILL,
       from_pr="gemma-qat-perf",
       doc="Dense Q4_0 GEMMs stage their 16-value half-block straight to F16 (moe_q4_0.dequant16: the values of @g_q4_0_values + "
           "fptrunc) and get the 128/256-row kernels; off: the shared value helper and the 64-row tile at every size (quant/q4_0 node).")
CHOICE("prefill.gemm.iq4_native", "bool", False, "GEMM_IQ4_NATIVE", kernels=["g_gemm_iq4_xs_*", "g_gemm_iq4_nl_*", "g_gemm_*_*_swiglu_m256_f16o"],
       rows=ROWS_PREFILL, from_pr="q38xl-port",
       doc="Dense IQ4_XS / IQ4_NL GEMMs stage their 16-value half-group inline (gen_gemm.iq4_dequant16: the values of "
           "@g_<fmt>_values + fptrunc, loads exposed) and get the 128/256-row kernels, and iq4_xs joins the mixed-format swiglu m256 "
           "(prefill.gemm.m256_mixed); off: the shared value helper and the 64-row tile at every size (unsloth UD quants).")
CHOICE("prefill.gemm.iq4_g32", "bool", False, "GEMM_IQ4_G32", kernels=["g_gemm_iq4_xs_*_m256*", "g_gemm_iq4_nl_*_m256*"],
       rows=ROWS_PREFILL, from_pr="q38xl-iq4", devices=["rdna3"],
       doc="gfx11 m256 IQ4_XS / IQ4_NL GEMM (needs prefill.gemm.iq4_native and prefill.gemm.m256_g32; the gfx12 twin keeps the "
           "16-value dequant): each thread decodes its whole 32-weight group once (one IQ4_XS scale decode per 32), the nibble "
           "book holds kvalue + 128 so bytes become f16 by the 0x64 magic, and the scale is one f16 fma per value pair "
           "(round_f16(kvalue * f16(dl)), as the K-quant kernels; requires prefill.gemm.iq4_f16lut, set build-wide, so every tile size and target stages the same values). Loop VALU 467 -> 174 per 64 WMMA, no scratch spills.")
CHOICE("prefill.gemm.iq4_f16lut", "bool", False, "GEMM_IQ4_F16LUT", kernels=["g_gemm_iq4_xs_*", "g_gemm_iq4_nl_*", "g_gemm_*_*_swiglu_m256_f16o"],
       rows=ROWS_PREFILL, from_pr="q38xl-iq4",
       doc="gen_gemm.iq4_dequant16 (the 16-value IQ4 staging of the 64/128-row tiles, the mixed-format swiglu m256 and the "
           "gfx12 twins) with the unsigned book + 0x64 magic + one f16 fma per value pair instead of sign-extend + F32 "
           "convert/multiply/round (mixed iq4_xs/q5_k loop VALU 409 -> 309 per 64 WMMA).")
CHOICE("prefill.gemm.m256_mixed_nl", "bool", False, "GEMM_M256_MIXED_NL", kernels=["g_gemm_*_*_swiglu_m256_f16o"], rows=ROWS_PREFILL,
       from_pr="q38xl-fmt",
       doc="IQ4_NL (32-value blocks, inline under prefill.gemm.iq4_native) joins the mixed-format swiglu m256 "
           "(prefill.gemm.m256_mixed) on either side: unsloth UD layers pairing iq4_nl with q5_k / iq4_xs run one f16-output kernel "
           "instead of two GEMMs + silu_mul; the iq4_nl weight's row bytes come from its own block count.")
CHOICE("prefill.gemm.q3_k_native", "bool", False, "GEMM_Q3_K_NATIVE", kernels=["g_gemm_q3_k_*", "g_gemm_*_*_swiglu_m256_f16o"],
       rows=ROWS_PREFILL, from_pr="q38xl-fmt",
       doc="Dense Q3_K GEMMs stage their 16-value half-group inline (gen_gemm.q3_k_dequant16: the values of @g_q3_k_values + "
           "fptrunc, loads exposed) and get the 256-row kernels, and q3_k joins the mixed-format swiglu m256 "
           "(prefill.gemm.m256_mixed); off: the shared value helper and the 64/128-row tiles (unsloth UD: one ffn_up).")
CHOICE("prefill.gemm.prune", "bool", False, "GEMM_PRUNE", kernels=["g_gemm_*"], rows=ROWS_PREFILL, from_pr="q38xl-port",
       doc="Drop g_gemm_* kernel definitions nothing launches (and their gfx12 twins) from llm.loom: kernels a program rewrite "
           "replaced (plain swiglu m256 under f16o). Keeps a library with many formats under hrx-loom's 16-bit encoding value ids "
           "(dual_target.encodings_first).")
CHOICE("prefill.gemm.n_fastest", "bool", True, "GEMM_N_FASTEST", derive=_n_fastest, from_pr="gemm_n_fastest",
       doc="Output-column tiles fastest. cfg gemm_n_fastest is the model's own value (Glimmer-30B +4/+7/+6 % at 2k/8k/32k; "
           "Flint -4 % at 8k).", **_PG)
CHOICE("prefill.gemm.skip_padding", "bool", True, "GEMM_SKIP_PADDING",
       doc="A row tile whose rows all have scale 0 (padding rows) is skipped (gen_llm launches the GEMMs with it on).",
       generator_defaults=("1", "0"), **_PG)
CHOICE("prefill.gemm.f16o_swiglu", "bool", False, "GEMM_F16O", kernels=["g_gemm_*swiglu*_rdna4"], rows=ROWS_PREFILL,
       devices=["rdna4"], derive=_f16o, enc=("swiglu", "0"), from_pr="#656", dynamic=False,
       doc="gfx12 f16-output swiglu group with its row scale (the R9700 prefill stack of #656). Opt-in per model: llm_config "
           "rdna4_f16_ffn is its default there. Also turns on prefill.attn.flash2_trim and prefill.attn.flash2_b2 (cfg-driven).",
       generator_defaults=("",))
CHOICE("decode.mxfp4s.act_q8", "bool", False, "MXFP4S_Q8", kernels=["g_mv_mxfp4s_*_q8*", "g_mxfp4s_icodes"], rows=ROWS_DECODE + ROWS_STREAMS, from_pr="mxfp4st-kern",
       doc="MXFP4 split-plane dense matvecs take int8 activations (ACT_Q8's dot4 path, as Q8_0 / the K-quants) instead of f32 conversions and fused multiply-adds: the 4-token verify "
           "matvec of a drafted decode is ALU-bound on the f32 path (the GGUF MXFP4 Qwen3.8-27B measured 47 tok/s drafted vs 74 with int8 activations). Opt-in per model.")
CHOICE("decode.q4_0.act_q8", "bool", False, "Q4_0_Q8", kernels=["g_mv_q4_0_*", "g_head_mv*", "g_moe_*q4_0*", "g_quant_q8"],
       rows=ROWS_DECODE + ROWS_STREAMS, from_pr="gemma-qat-perf",
       doc="Q4_0 dense matvecs, head and expert matvecs take int8 activations (ACT_Q8's dot4 path with @g_q4_0_icodes, as llama.cpp's "
           "vec_dot_q4_0_q8_1) instead of f32 values and a per-row subgroup reduction per token, which is ALU-bound at 4 tokens "
           "(quant/q4_0 node).")
CHOICE("decode.iq4.act_q8", "bool", False, "IQ4_Q8", kernels=["g_mv_iq4_*", "g_quant_q8"],
       rows=ROWS_DECODE + ROWS_STREAMS, from_pr="q38xl-dec",
       doc="IQ4_XS / IQ4_NL dense matvecs take int8 activations (ACT_Q8's dot4 path with @g_iq4_<fmt>_icodes: kvalues codes x one "
           "scale per 32 values, as llama.cpp's vec_dot_iq4_xs_q8_1) instead of f32 values, which are ALU-bound at the 4-token "
           "verify and re-read weights per 4 tokens at 4 streams. Opt-in per model.")
CHOICE("decode.verify.fuse", "str", None, "VERIFY_FUSE", kernels=["g_pmv_*"], rows=ROWS_DECODE, from_pr="mxfp4st-ostep",
       doc="Drafted verify epochs of 2-4 tokens on the int8 matvec path run fused layers (starter gen_pstep.py; the layer as generated stays "
           "for every other epoch, every value is the launch chain's: kernel tests compare with equality). swq: gate + up + g_silu_mul + "
           "g_quant_q8 of the FFN in one launch (32-row workgroups whose epilogue writes the down projection's int8 input; kbench pstep_r9700 "
           "43811425655: FFN block 262 -> 251 us; in the model, R9700 run 43812485595: 157.3 us vs 2 x 78.9, decode tie). swqn: swq and every g_post_add_norm + g_quant_q8(h) pair as one g_post_add_norm_q8 launch (7.2 us vs 2.9 + 2.7: a loss). full: every projection takes its producer as a prologue (rmsnorm / f32 / silu + quant) and "
           "the out / down projections accumulate into the residual (7 launches -> 2 per FFN, but 261 -> 335+ us: the prologue is paid per workgroup).")
CHOICE("decode.verify.persist", "int", 0, "MV_PERSIST", kernels=["g_pmv_*"], rows=ROWS_DECODE, from_pr="mxfp4st-ostep",
       doc="decode.verify.fuse's matvecs as persistent row loops: min(G, row groups) workgroups each walk row groups id, id + G, ... "
           "(the prologue runs once per workgroup instead of once per row group); 0: one workgroup per row group.")
CHOICE("prefill.gemm.mxfp4s_f8", "bool", False, "GEMM_MXFP4S_F8", kernels=["g_gemm_mxfp4s_*_f8_*", "g_row_scale_f16*_f8_*", "g_post_add_norm_rs*_f8_*"], rows=ROWS_PREFILL,
       devices=["rdna4"], from_pr="mxfp4st-kern",
       doc="gfx12: MXFP4 split-plane (mxfp4s) prefill GEMMs on fp8 WMMA (v_wmma_f32_16x16x16_fp8_bf8): the nibble and scale planes are read as stored, weights decoded to bf8 "
           "exactly in LDS, activations fp8 e4m3 with a per-row power-of-two scale written by the row-scale producers' _f8_rdna4 twins (lossy activations, gated against the "
           "golden reference). Opt-in per model; every block exponent of the checkpoint must be in 107..132 (scan_mxfp4s_exponents.py). The gfx11 programs are unchanged.")
CHOICE("prefill.gemm.mxfp4s_f8_kernel", "str", None, "GEMM_MXFP4S_F8_KERNEL", kernels=["g_gemm_mxfp4s_*_f8_*"], rows=ROWS_PREFILL, devices=["rdna4"], from_pr="mxfp4st-ogemm",
       doc="The design of prefill.gemm.mxfp4s_f8's GEMM kernels (gen_mxfp4s.F8_KERNELS; None = v1, the #879 kernel). lvs: the store GEMMs load their operands lane-vector "
           "(one 16-byte load per lane covers two K substeps: activations global_load_b128 with immediate offsets, weights ds_load_b128; both operands in the same permuted K "
           "order) and issue the next K pair's loads before this pair's WMMAs; the SwiGLU pair stays v1. lv: lane-vector without the pipelining (SwiGLU at 64-row waves); "
           "ws: wave-specialized (4 producer waves decode the next step into a second LDS buffer). kbench gemm_mxfp4s (R9700): lvs store -5..-6 % at 1024 rows, lv +3..7 %, ws +8..19 %.")
CHOICE("prefill.attn.no_flash2", "bool", False, "NO_FLASH2", kernels=["*_attention_flash2*"], rows=ROWS_PREFILL, enc=("1", "0"),
       doc="No prefill flash attention (every token takes the listed split-K path).")
CHOICE("prefill.gemm.off", "bool", False, "NO_GEMM", kernels=["g_gemm_*"], rows=ROWS_PREFILL, enc=("1", None), experiment=True,
       doc="Debug/A-B: prefill epochs never take the GEMM path (the variable's presence turns it off).")
CHOICE("prefill.last_layer_rows", "bool", False, "LAST_OUT", rows=ROWS_PREFILL,
       doc="The last layer's post-attention work runs only on the rows the head reads (llama.cpp inp_out_ids). Opt-in: "
           "Qwen3.8-27B +1 %, Glimmer-30B -3.5 %. Off for MTP / assistant drafters.")
CHOICE("prefill.row_scale_live", "bool", True, "ROW_SCALE_LIVE", kernels=["g_row_scale_f16*"], rows=ROWS_PREFILL,
       doc="Live row scale (padding rows scale 0).")
CHOICE("prefill.post_add_row_scale", "bool", True, "POST_ADD_ROW_SCALE", kernels=["g_post_add_norm*"], rows=ROWS_PREFILL,
       doc="Fused post-add + row scale.")
CHOICE("prefill.live_row_skip", "bool", True, "LIVE_ROW_SKIP", rows=ROWS_PREFILL,
       doc="Rows with scale 0 skipped in the row-local post-attention kernels.")

CHOICE("prefill.prune_shared", "bool", False, "PRUNE_SHARED", kits=["gemma4"], rows=ROWS_PREFILL,
       kernels=["g_token_info_tail", "g_attention*", "g_gemm*"], from_pr=554,
       doc="Gemma4 shared-KV layers retain only the last live row per span in prefill; verify stays complete.")

# ----- prefill flash attention (gen_flash2.py, gen_flash2s.py, mv_rows.py) -----------------------------------------------
_FL = dict(kernels=["*_attention_flash2*"], rows=ROWS_PREFILL)
_FLR4 = dict(kernels=["*_attention_flash2*_rdna4"], rows=ROWS_PREFILL, devices=["rdna4"])
CHOICE("prefill.attn.flash2_split", "bool", True, "FLASH2_SPLIT", doc="head_dim 256/512 without sinks takes gen_flash2s.py's "
       "split-dims kernel (False: the generic one).", **_FL)
CHOICE("prefill.attn.flash2_kt", "int", 32, "FLASH2_KT", kit_legacy={"gemma4": 16}, doc="Keys per prefill tile (gemma4 kit: 16, "
       "head_dim 256 + window spills at 32).", **_FL)
CHOICE("prefill.attn.flash2_ts", "int", None, "FLASH2_TS", dynamic=True, doc="Forces one query-tile kernel (default: 2 tiles when "
       "head_dim <= 128 and G <= 2).", **_FL)
CHOICE("prefill.attn.flash2_ts_depth", "int", None, "FLASH2_TS_DEPTH", dynamic=True,
       doc="Position from which two 16-token tiles per workgroup run (0: off; default 16384 at head_dim 128, 32768 at 64).", **_FL)
CHOICE("prefill.attn.flash2_do", "int", None, "FLASH2_DO", kits=["gemma4"], dynamic=True, doc="Output dims per pass (gemma4 kit, "
       "FLASH512_DO=256: two output passes).", **_FL)
CHOICE("prefill.attn.flash512_do", "int", None, "FLASH512_DO", kits=["gemma4"], dynamic=True, doc="gemma4 kit: FLASH512_DO=256 runs the "
       "head_dim 512 global layers through gen_flash2.py's two output passes.", **_FL)
CHOICE("prefill.attn.flash2_edge_zero", "bool", False, "FLASH2_EDGE_ZERO", doc="Zero-fill the edge tile instead of masking.", **_FL)
CHOICE("prefill.attn.flash2_peel", "bool", True, "FLASH2_PEEL", per_target=True, from_pr="#771",
       doc="The masked path only in the last key tile (flash2_peel.py). Per target: the gfx11 kernel and its gfx12 twin may differ "
       "(FLASH2_PEEL, FLASH2_PEEL__RDNA4).", **_FL)
CHOICE("prefill.attn.flash2_entry", "str", None, "FLASH2_ENTRY", dynamic=True, experiment=True,
       doc="plain | bcast: the listed entry broadcast from lane 0 (default bcast when NF > 8).", **_FL)
CHOICE("prefill.attn.flash2_swa_twin", "str", None, "FLASH2_SWA_TWIN", dynamic=True,
       doc="s: the gfx12 sliding-layer twin is gen_flash2s.py's split-dims kernel (gemma4 kit: on when FLASH2_TRIM is 1).", **_FLR4)
CHOICE("prefill.attn.flash2_trim", "bool", False, "FLASH2_TRIM", derive=_trim, from_pr="#656",
       doc="gfx12 flash twin trims (flash2_trim.py) as one switch; the per-trim switches below default to it.", **_FLR4)
CHOICE("prefill.attn.flash2_b2", "str", None, "FLASH2_B", derive=_flash_b, from_pr="#656", generator_defaults=("2", None),
       doc="2: key-split two-heads-per-wave global-layer flash twin on gfx12 (flash2_b2.py): head_dim 512 / 8 query heads per KV head (gemma4 E2B) or head_dim 256 / 6 "
           "(Qwen3.5-class 27B, three head pairs per KV head). 3: three heads per wave at head_dim 256 / 6 (256 VGPRs: measured slower than 2).", **_FLR4)
CHOICE("prefill.attn.flash2_b2_fm", "bool", None, "FLASH2_B2_FM", from_pr="mxfp4st-oattn2",
       doc="With prefill.attn.flash2_b2 = 2 at head_dim 256 / 6 query heads per KV head: the whole-tile key-split loop uses a fixed softmax reference "
           "(the max of the first and the diagonal page; no running max, no per-block max exchange or O rescale, one barrier per 64 keys; when a "
           "lane has a later score above its reference + 15 in log2 units the workgroup reruns the loops with that lane's true max and every other "
           "lane's reference unchanged, so a token's bits depend on that token only), V^T prefetch, exp2 and an unmasked loop below the diagonal; "
           "whole- and partial-tile kernels alike (flash2_b2.py fmax).", **_FLR4)
CHOICE("prefill.attn.rope_qg", "bool", False, "ROPE_QG", kernels=["g_qk_rope_store*", "g_split_qgate"], rows=ROWS_ALL,
       doc="Gated attention with a fused q|gate projection (qwen35 family): the norm + RoPE kernel reads the query heads from the projection's rows and copies the gate half "
           "(g_qk_rope_store_qg), so g_split_qgate and a pass over q disappear. Full-attention layers only; no projection biases, no sliding layers.")
for _k, _env, _what in (("sx", "FLASH2_SX", "S partials exchanged as the lanes' own vectors"),
                        ("lazy", "FLASH2_LAZY", "O^T rescale only when a column's max changed"),
                        ("kvh", "FLASH2_KVH", "loop-invariant half of the paged-KV lookup hoisted"),
                        ("vtf", "FLASH2_VTF", "flat-index V^T stores"),
                        ("hot", "FLASH2_HOT", "the hot copy skips the validity / mask selects")):
    CHOICE(f"prefill.attn.flash2_trim.{_k}", "bool", None, _env, dynamic=True, doc=f"gfx12 twin trim, defaults to FLASH2_TRIM: {_what}.",
           **_FLR4)
CHOICE("prefill.attn.flash2_vp", "bool", False, "FLASH2_VP", experiment=True, doc="Two keys per staging lane: one 32-bit V^T "
       "store per dim pair (flash2_vpack.py); gfx12 twin only.", **_FLR4)
CHOICE("prefill.attn.flash2_pf", "bool", False, "FLASH2_PF", experiment=True, doc="The next K/V tile's loads in flight during this "
       "tile's math (flash2_prefetch.py); gfx12 twin only.", **_FLR4)
CHOICE("prefill.attn.flash2_kt256", "int", None, "FLASH2_KT256", per_target=True,
       doc="Keys per tile of the gfx11 head_dim-256 flash2s kernel (None: 32). 16: 208 VGPRs / 33 KB LDS, two 12-wave workgroups per WGP "
           "instead of one (G = 6): the second workgroup hides the first's exposed K/V load latency (Qwen3.8-27B Strix: kernel -21 % at 32k, prefill 32k +2.8 %).", **_FL)
CHOICE("prefill.attn.flash2_g11", "str", None, "FLASH2_G11", experiment=True,
       doc="gfx11 flash2s kernel only: comma list of the gfx12 twin's text transforms (lazy, kvh, vtf, hot, pf, pfu: unconditional clamped prefetch, vp, db) on the gfx11 kernel; abl=... "
           "timing ablations (garbage outputs, kbench only).", **_FL)
CHOICE("prefill.attn.flash2_db_at", "str", "end", "FLASH2_DB_AT", experiment=True,
       doc="With FLASH2_G11=db: where the next tile's staging stores go (end, or b2: after the S exchange barrier).", **_FL)
CHOICE("prefill.attn.flash2_ng256", "int", None, "FLASH2_NG256", experiment=True,
       doc="Experiment: query-head groups per KV head at head_dim 256 (gfx11 flash2s).", **_FL)
CHOICE("prefill.attn.flash2_ngx", "bool", None, "FLASH2_NGX", experiment=True,
       doc="Experiment: with FLASH2_NG256 > 1, a tile's head groups adjacent in dispatch order.", **_FL)
CHOICE("prefill.attn.flash2_mt256", "int", None, "FLASH2_MT256", experiment=True,
       doc="Experiment (gfx11, head_dim 256, 16-key tiles): 2 = two 16-token query tiles per workgroup (flash2_mt.py).", **_FL)
CHOICE("prefill.attn.flash2_vtpad", "int", None, "FLASH2_VTPAD", experiment=True,
       doc="Experiment: the V^T row pad of flash2s in halves (None: 8).", **_FL)
CHOICE("prefill.attn.flash2_ng512", "int", None, "FLASH2_NG512", experiment=True,
       doc="Experiment: query-head groups per KV head at head_dim 512.", **_FL)
CHOICE("prefill.attn.flash512", "bool", True, "FLASH512", kits=["gemma4"], kernels=["*_attention_flash2*"], rows=ROWS_PREFILL,
       doc="gemma4 kit: head_dim 512 global layers use flash2 (False: the split-K path).")
CHOICE("prefill.ple.gemm", "bool", True, "PLE_GEMM", kits=["gemma4"], kernels=["g_gemm_*"], rows=ROWS_PREFILL,
       doc="gemma4 kit: the per-layer-embedding projection takes the GEMM at prefill (False: matvec).")
CHOICE("prefill.gemm.min_tokens", "int", 64, "GEMM_MIN_TOKENS", kits=["lfm2moe"], kernels=["g_gemm_*"], rows=ROWS_PREFILL,
       doc="lfm2moe kit: epoch tokens from which the GEMM path is taken.")

# ======================================================================================================================
# MoE (gen_moe.py, gen_llm.py; lfm2moe and flint-moe reference kits)
# ======================================================================================================================
_PR = dict(kernels=["g_silu_mul*", "g_gdn_norm_gate*", "g_post_add_norm*", "g_row_scale*"], rows=ROWS_PREFILL)
CHOICE("prefill.fuse.silu_mul_rs", "bool", True, "SILU_MUL_RS", doc="g_silu_mul + the f16 row scale of its result in one kernel "
       "(GEMM-shape epochs; Qwen3.8-27B Strix: +0.4-0.6 % prefill).", **_PR)
CHOICE("prefill.fuse.gdn_norm_rs", "bool", True, "GDN_NORM_RS", doc="g_gdn_norm_gate + the f16 row scale of the ssm_out GEMM operand in one kernel.", **_PR)
CHOICE("prefill.fuse.post_norm_noh", "bool", True, "POST_NORM_NOH", doc="Post-attention norm without the f32 h store no GEMM-branch reader uses.", **_PR)
CHOICE("prefill.fuse.post_norm_noh_all", "bool", False, "POST_NORM_NOH_ALL", from_pr="q38pf-fuse2", devices=["rdna3"], kernels=["g_post_add_norm*"], rows=ROWS_PREFILL,
       doc="GEMM epochs: every g_post_add_norm_rs_live_lv whose f32 h no GEMM-epoch launch reads (attention-layer inputs; GDN-layer inputs with "
       "prefill.gdn.ab_wmma) runs as the _noh kernel (gen_llm.noh_dead_h).")
CHOICE("prefill.fuse.resid_epi", "bool", False, "RESID_EPI", from_pr="q38pf-fuse2", devices=["rdna3"], kernels=["g_gemm_*_acc_m256", "g_add_norm_rs_live*", "g_post_add_norm*"],
       rows=ROWS_PREFILL, doc="Whole 256-row epochs: the output GEMMs (attn o, ssm_out, ffn down) accumulate into the residual x in their m256 "
       "epilogue (g_gemm_<fmt>_acc_m256) and the next norm reads x only (g_add_norm_rs_live[_noh]_lv); gen_llm.resid_epi.")
CHOICE("prefill.gemm.acc_batch", "int", 16, "GEMM_ACC_BATCH", from_pr="q38pf-fuse2", kernels=["g_gemm_*_acc_m256"], rows=ROWS_PREFILL,
       doc="acc m256 epilogue: fragments whose old values are loaded before the batch's stores (0: per-fragment load/add/store, one DRAM round trip each).")
CHOICE("prefill.gdn.ab_wmma", "bool", False, "GDN_AB_WMMA", from_pr="q38pf-fuse2", devices=["rdna3"], kernels=["g_gemm_ab_f32w", "g_mv_f32_*"], rows=ROWS_PREFILL,
       doc="GEMM epochs: the F32 GDN alpha / beta projections as one WMMA GEMM on %h16 + %s_h (weights rounded to f16 while staging; gen_gdn_ab.py) "
       "instead of two 4-token f32 matvecs.")
CHOICE("prefill.gdn.o16", "bool", False, "GDN_O16", from_pr="q38pf-fuse2", devices=["rdna3"], kernels=["g_gdn_chunk_o16", "g_gdn_norm_gate_s_o16", "g_row_scale*"],
       rows=ROWS_PREFILL, doc="GEMM epochs (with the gated chunk kernel): the GDN output written as f16 with unit row scales by its producers; "
       "no g_row_scale_f16_live pass (gen_llm.gdn_o16).")
CHOICE("prefill.fuse.qg_split", "bool", False, "QG_SPLIT", from_pr="q38pf-fuse2", devices=["rdna3"], kernels=["g_gemm_*_store_m256_qgs", "g_split_qgate*"],
       rows=ROWS_PREFILL, doc="Whole 256-row epochs: the fused query+gate projection's m256 GEMM stores q and gate directly (gen_gemm.qg_split); "
       "g_split_qgate only in other GEMM epochs.")

_MO = dict(kernels=["g_moe_*"], rows=ROWS_DECODE + ROWS_PREFILL + ROWS_STREAMS)
CHOICE("moe.decode.rows_per_wg", "int", None, "MOE_R", dynamic=True, kit_legacy={"lfm2moe": 8},
       doc="Rows of one expert matvec per workgroup; default aims at ~3000 workgroups within 2..8 (Qwen3-30B-A3B decodes "
           "10 % faster at R=2 than R=8).", **_MO)
CHOICE("moe.decode.act_q8", "bool", True, "MOE_Q8", doc="Decode expert matvecs read int8 activations (with decode.mv.act_q8).", **_MO)
CHOICE("moe.route.unroll", "int", 4, "MOE_ROUTE_U", doc="Experts per wave scored together in the router.", **_MO)
CHOICE("moe.route.tokens_per_wg", "int", 0, "ROUTE_TR", doc="Router tokens per workgroup (0: the largest of 1/2/4/8 whose LDS fits 48 KiB).",
       **_MO)
CHOICE("moe.fold", "bool", True, "MOE_FOLD", doc="Fold the routing weights into the expert matvec.", **_MO)
CHOICE("moe.prefill.skip_empty", "bool", True, "MOE_SKIP_EMPTY", doc="Waves of empty expert tiles exit early.", **_MO)
CHOICE("moe.prefill.prefetch", "bool", True, "MOE_PREFETCH", doc="Stage prefetch in the grouped expert GEMMs.", **_MO)
_DS2 = dict(kits=["deepseek2"], rows=ROWS_PREFILL, from_pr="joyai-pfgemm")   # deepseek2 example kit (JoyAI-LLM-Flash campaign, PR #1361)
CHOICE("prefill.gemm.t64_g32", "bool", False, "GEMM_T64_G32", kernels=["g_gemm_iq4_*", "g_moe_g*_iq4_*"], **_DS2,
       doc="The 64-row WMMA tile stages IQ4_XS / IQ4_NL a whole 32-group per thread (_g32_iq4, the iq4_f16lut values): grouped MoE "
           "gate/up loop VALU 431 -> 284 per 16 WMMA; kbench joyai_moe (run 45229757827) ggu -7..-8 %, gdn -0..-23 % vs prefill.gemm.iq4_native alone.")
CHOICE("moe.prefill.cw", "str", "0", "MOE_CW", kernels=["g_moe_ggu_iq4_xs_*", "g_moe_gdn_iq4_xs_*"], **_DS2,
       doc="Column-wave grouped MoE GEMMs for IQ4_XS experts (gen_moe_cw.py; '1' both, or a list of swiglu,store): each wave owns "
           "output columns and dequantizes them straight into WMMA B fragments, the activation rows are staged once per 128 K, and only "
           "the tile's live 16-row fragments get MMAs. Bit-identical. kbench joyai_moe run 45232787685 (ms per layer, v2 -> cw): "
           "down 1k 2.65 -> 1.81, 4k 6.55 -> 4.77; gate/up needs moe.prefill.cw_swap.")
CHOICE("moe.prefill.cw_swap", "bool", False, "MOE_CW_SWAP", kernels=["g_moe_ggu_iq4_xs_*", "g_moe_gdn_iq4_xs_*"], **_DS2,
       doc="moe.prefill.cw with the half-waves dequantizing half a 32-group each (lanes 0-15 the low nibbles, 16-31 the high) and an "
           "xor-16 shuffle swapping them: half the dequant VALU (gate/up loop 1608 -> 977). Bit-identical. kbench run 45232787685 "
           "(v2 -> cws): gate/up 1k 3.46 -> 2.79, 4k 9.47 -> 7.72; down 1k 1.70, 4k 4.00. DevLab perf (run 45251424551): prefill 1k "
           "+9 % over v2.")
CHOICE("moe.prefill.cw_f16o", "bool", False, "MOE_CW_F16O", kernels=["g_moe_ggu_iq4_xs_*", "g_moe_gdn_iq4_xs_*"], **_DS2,
       doc="Numerics-moving: the column-wave gate/up writes f16 activations with row scale 1 for the down GEMM (no "
           "g_row_scale_f16_tiles). Within noise end-to-end (run 45251424551: 1k 1597 vs 1580) and its kernel tests need the "
           "old launch sequence: off.")
CHOICE("moe.prefill.t128", "int", 0, "MOE_T128", kernels=["g_moe_g*128_*"], **_DS2,
       doc="Epochs of >= N tokens bucket experts into 128-row tiles for the m128 grouped GEMMs. kbench run 45232787685: 2x slower "
           "than the 64-row tiles (no live-fragment skip, 49k vs 35k rows at 4k): off.")
CHOICE("mla.prefill.bmm2", "str", "0", "MLA_BMM2", kernels=["g_mla_kbm_*", "g_mla_vbm_*"], **_DS2,
       doc="k_b / v_b prefill products with the activations staged once per workgroup as f16 in LDS (128-row workgroups); '1' both "
           "or a list (kbm,vbm). Bit-identical. kbench joyai_mla run 45234212231: vbm 1k 1.00 -> 0.72, 4k 3.02 -> 2.64; kbm "
           "0.64 -> 0.75 (worse), 4k tie: use vbm.")
CHOICE("mla.prefill.bmm_live", "bool", False, "MLA_BMM_LIVE", kernels=["g_mla_kbm_*", "g_mla_vbm_*"], **_DS2,
       doc="k_b / v_b prefill products take the epoch's info and skip 64-token blocks of padding (an epoch runs at its power-of-two "
           "shape: 1151 tokens -> 2048). Live rows bit-identical. DevLab perf run 45261202924: prefill 1k 1557 -> 1642, 2k 1431 -> 1513.")
_DS2P = dict(kits=["deepseek2"], rows=ROWS_PREFILL, from_pr="joyai-pf2")   # deepseek2 example kit (JoyAI pf2 lane, PR #1378)
CHOICE("prefill.attn.list_live", "bool", False, "ATTN_LIST_LIVE", kernels=["g_attention_fallback_list"], **_DS2P,
       doc="Padding tokens stay off the listed split-K attention fallback (they have no run, so every padding token of a padded "
           "epoch was listed and g16_attention_combine_listed wrote a 74 KB zero row per padding token per layer: 9 % of a 2k "
           "prefill). DevLab perf run 45299823018: prefill 1151 2072 -> 2250, 2207 2225 -> 2490, decode 88 -> 92 (decode epochs "
           "are padded too). Gates dev PASS (runs 45304980060, 45315824142).")
CHOICE("mla.prefill.x_tail", "bool", False, "MLA_X_TAIL", kernels=["g_mla_xlist"], **_DS2P,
       doc="An expanded MLA segment also takes its run's tail block (< 16 live tokens after its last whole tile, rest of the window "
           "padding): keys expanded to the tail's last position, one more xflash tile, the block leaves flash2_partial's list. "
           "kbench mla_xpf case tC PASS (run 45304988214); DevLab perf run 45304980060: prefill 1151 +2.7 %, 2207 +3.3 %.")
CHOICE("prefill.gemm.m128_n", "str", "", "GEMM_M128_N", kernels=["g_gemm_*_m128", "g_gemm_*_m256"], **_DS2P,
       doc="Comma list of output widths that keep 128-row GEMM tiles at any token count. JoyAI shared expert gate/up (768): "
           "the 256-row swiglu ran 108 workgroups at ~15 TFLOP/s; m128 0.0180 -> 0.0118 ms/token, prefill +1.2 % (run 45304980060).")
CHOICE("moe.prefill.cw_dq", "bool", False, "MOE_CW_DQ", kernels=["g_moe_ggu_iq4_xs_*", "g_moe_gdn_iq4_xs_*"], **_DS2P,
       doc="Column-wave IQ4_XS dequant with a per-lane nibble shift, the codebook byte interleaved with 0x64, one pk_add (-1152) "
           "and one pk_mul by the f16 scale (no uitofp / pk_fma). Bit-identical. kbench joyai_moe run 45307119183 (with cw_zs): "
           "gate/up 1k -4.9 %, 4k -6.1 %.")
CHOICE("moe.prefill.cw_zs", "bool", False, "MOE_CW_ZS", kernels=["g_moe_ggu_iq4_xs_*", "g_moe_gdn_iq4_xs_*"], **_DS2P,
       doc="Column-wave GEMMs stage padding rows as zeros once per pass (no per-chunk select). Bit-identical. With cw_dq: DevLab "
           "perf run 45315824142 prefill 1151 +1.0 %, 2207 +1.4 %.")
CHOICE("moe.prefill.ys16", "bool", False, "MOE_YS16", kernels=["g_moe_gdn_iq4_xs_*", "g_moe_combine_sorted16*"], **_DS2P,
       doc="Numerics-moving: the column-wave down GEMM stores the expert rows as f16, g_moe_combine_sorted16 reads them (the "
           "grouped GEMMs at 1k-2k are DRAM-bound: 144 MB less per layer at 2197 tokens). DevLab perf run 45315824142: prefill "
           "1151 +3.3 %, 2207 +3.2 %; gates dev PASS (same run).")
CHOICE("moe.route.prefill_tg", "bool", False, "MOE_ROUTE_TG", kernels=["g_moe_route_tg_live"], **_DS2P,
       doc="Prefill router as a register-tiled f32 GEMM (32 tokens x 256 experts per workgroup). End to end a tie with "
           "g_moe_route_tr_live (run 45299823018); kbench joyai_route (run 45315766301) +18 %: off.")
CHOICE("moe.route.prefill_wm", "bool", False, "MOE_ROUTE_WM", kernels=["g_moe_route_wm_live"], **_DS2P,
       doc="Numerics-moving: prefill router logits on WMMA with f16 hi/lo operand splits. kbench joyai_route (run 45315766301) "
           "-49 % in isolation, but +56 % end to end (run 45309456312: 2.2 vs 1.4 ms per 2197-token layer): off.")
CHOICE("mla.prefill.xq_rev", "bool", False, "MLA_XQ_REV", kernels=["g_mla_xlist"], **_DS2P,
       doc="Expanded quad list latest-first. kbench mla_xpf run 45309654317: xflash 4k chunk +73 %: off.")

# The reference kit's remaining generator settings retain their shipped defaults. Debug-only ablations belong below.
_MLA_DECODE = dict(kits=["deepseek2"], rows=ROWS_DECODE + ROWS_STREAMS, kernels=["g_mla_dsplit", "g_mla_dcombine"])
for _key, _type, _default, _env, _doc in (
    ("kernel", "str", "wmma", "MLA_DEC", "Select the WMMA decode kernel or use listed attention."),
    ("max_splits", "int", 32, "MLA_DEC_S", "Maximum score splits per token."),
    ("min_blocks", "int", 2, "MLA_DEC_BMIN", "Minimum number of 16-key blocks per split."),
    ("q_lds", "int", 0, "MLA_DEC_QL", "Keep query fragments in local data share."),
    ("prefetch", "int", 0, "MLA_DEC_PF", "Decode prefetch depth and mode."),
    ("prefetch_chunks", "int", 9, "MLA_DEC_PFN", "Number of next-block score chunks to prefetch."),
    ("partials_layout", "int", 1, "MLA_DEC_PL", "Transpose partial output by head for contiguous stores."),
    ("head_groups", "int", 1, "MLA_DEC_HG", "Split heads across workgroups."),
    ("partial_f16", "int", 0, "MLA_DEC_PH", "Store normalized partial outputs in FP16."),
    ("k_lds", "int", 0, "MLA_DEC_KLDS", "Double-buffer key blocks in local data share."),
    ("qk_chains", "int", 0, "MLA_DEC_QK2", "Split the score accumulation into two chains."),
    ("combine_unroll", "int", 4, "MLA_DEC_CU", "Issue combine loads for multiple splits together."),
):
    CHOICE(f"mla.decode.{_key}", _type, _default, _env, doc=_doc, **_MLA_DECODE)
CHOICE("mla.decode.stage_v", "int", None, "MLA_DEC_STI", dynamic=True,
       doc="Stage each value chunk immediately after its score computation; defaults on with two head groups.", **_MLA_DECODE)
CHOICE("mla.decode.value_padding", "int", None, "MLA_DEC_VTPAD", dynamic=True,
       doc="Pad staged value rows by two elements with LDS queries and eight otherwise.", **_MLA_DECODE)

_MLA_PREFILL = dict(kits=["deepseek2"], rows=ROWS_PREFILL, kernels=["g_mla_x*", "g_attention_flash2*"])
for _key, _type, _default, _env, _doc in (
    ("flash", "bool", True, "MLA_FLASH", "Use flash attention for eligible prefill runs."),
    ("expanded", "bool", True, "MLA_X", "Expand eligible long prefill segments before flash attention."),
    ("expanded_capacity", "int", 131072, "MLA_XCAP", "Maximum expanded scratch positions in an epoch."),
    ("expand_min_tiles", "int", 16, "MLA_X_MIN_TILES", "Minimum whole query tiles in an expanded segment."),
    ("expand_min_keys", "int", 1024, "MLA_X_MIN_KEYS", "Minimum keys for an expanded segment."),
    ("query_tiles", "int", 4, "MLA_XQ", "Query tiles assigned to an expanded flash workgroup."),
    ("expand_lds", "int", 1, "MLA_XE_LDS", "Stage expanded key and value tiles in local data share."),
    ("expand_token_tiles", "int", 4, "MLA_XE_NT", "Expanded token tiles per workgroup."),
    ("expanded_flash", "str", "lds", "MLA_XF", "Select the expanded flash attention implementation."),
    ("expanded_query_lds", "int", 0, "MLA_XF_QL", "Keep expanded flash query fragments in local data share."),
    ("expanded_transforms", "str", "", "MLA_XF_T", "Enable listed expanded flash kernel scheduling transforms."),
    ("expanded_source", "str", "", "MLA_XF_SRC", "Stage selected expanded flash input fragments by source."),
    ("cap_partials", "bool", True, "PACC_CAP", "Allocate large split-K partials for live listed tokens."),
):
    CHOICE(f"mla.prefill.{_key}", _type, _default, _env, doc=_doc, **_MLA_PREFILL)
CHOICE("mla.prefill.flash_head_groups", "int", None, "FLASH2_NG_MLA", dynamic=True,
       doc="Query-head groups per MLA flash workgroup; defaults to a quarter of the attention group size.", **_MLA_PREFILL)

_MLA_FRONT = dict(kits=["deepseek2"], rows=ROWS_DECODE + ROWS_PREFILL, kernels=["g_mla_*", "g_mv_*"])
CHOICE("mla.projections.dual", "bool", True, "MLA_QA_DUAL", doc="Compute query and KV input projections in one launch.", **_MLA_FRONT)
CHOICE("mla.projections.rms_q", "bool", True, "MLA_RMSQ_FUSE", doc="Fuse query rank normalization with its producer.", **_MLA_FRONT)
CHOICE("mla.projections.rms_q_t4", "bool", False, "MLA_RMSQ_FUSE_T4", doc="Enable fused query rank normalization in four-token groups.", **_MLA_FRONT)
CHOICE("mla.projections.rope_k", "bool", True, "MLA_ROPE_KB", doc="Fuse rotary embedding with the key projection.", **_MLA_FRONT)
CHOICE("mla.projections.quantize_input", "bool", False, "MV_QIN", doc="Quantize matvec inputs in registers.", **_MLA_FRONT)
CHOICE("mla.projections.matvec_rows", "str", "", "MV_R", doc="Override matvec rows for explicit K:N shapes.", **_MLA_FRONT)

_DS2_MOE = dict(kits=["deepseek2"], rows=ROWS_DECODE + ROWS_PREFILL + ROWS_STREAMS, kernels=["g_moe_*"])
for _key, _type, _default, _env, _doc in (
    ("cw_pair", "bool", False, "MOE_CW_PAIR", "Pair column-wave expert tiles."),
    ("cw_prefetch", "bool", False, "MOE_CW_PF2", "Prefetch column-wave expert inputs."),
    ("cw_wave_split", "bool", False, "MOE_CW_WS", "Select the wave-split grouped expert kernel."),
    ("deduplicate", "bool", False, "MOE_DEDUP", "Reuse duplicate expert paths in decode."),
    ("down_unroll", "bool", True, "MOE_DN_U", "Unroll the expert down projection."),
    ("route_fused", "bool", True, "MOE_ROUTE_FUSE", "Fuse router stages."),
    ("route_split", "bool", True, "MOE_ROUTE_SPLIT", "Use the split router kernel where eligible."),
    ("shared_slot", "bool", True, "MOE_SHSLOT", "Include the shared expert in a separate router slot."),
):
    CHOICE(f"mla.moe.{_key}", _type, _default, _env, doc=_doc, **_DS2_MOE)
CHOICE("mla.moe.down_rows", "int", None, "MOE_R_DN", dynamic=True,
       doc="Rows per workgroup for the shared-slot down projection; the generator defaults to four.", **_DS2_MOE)
CHOICE("moe.prefill.n_fastest", "str", "swiglu,store", "MOE_N_FASTEST", kit_legacy={"lfm2moe": "1"},
       doc="Grouped-GEMM modes with output-column tiles fastest (Qwen3.6-35B-A3B prefill +74 % at 1k; lfm2moe +24-30 %). The "
           "lfm2moe kit reads 1/0 and MOE_N_FASTEST_MODES.", **_MO)
CHOICE("moe.prefill.n_fastest_modes", "str", "gu,dn", "MOE_N_FASTEST_MODES", kits=["lfm2moe"], doc="lfm2moe kit: the modes MOE_N_FASTEST "
       "applies to.", **_MO)
CHOICE("moe.route.par", "bool", True, "MOE_ROUTE_PAR", kits=["lfm2moe"], doc="lfm2moe kit: parallel router.", **_MO)
CHOICE("moe.route.waves", "int", 32, "MOE_ROUTE_WAVES", kits=["lfm2moe"], doc="lfm2moe kit: router waves.", **_MO)
CHOICE("moe.flint.fmt", "str", "q4_k", "FLINT_MOE_FMT", kits=["flint-moe"], doc="loom-optimize flint-moe example: expert format.", **_MO)
CHOICE("moe.flint.tile", "int", 32, "MOE_TILE", kits=["flint-moe"], doc="flint-moe example: rows per tile.", **_MO)
CHOICE("moe.flint.down_groups", "int", 8, "DOWN_GROUPS", kits=["flint-moe"], doc="flint-moe example: down-projection groups.", **_MO)

# ======================================================================================================================
# Hybrid gated delta-net (gen_gdn.py)
# ======================================================================================================================
_GD = dict(kernels=["g_gdn_*"], rows=ROWS_DECODE + ROWS_PREFILL + ROWS_STREAMS)
CHOICE("hybrid.gdn.channel_blocks", "int", None, "GDN_CB", dynamic=True, from_pr="gdn_cb",
       doc="Channel blocks per token/span in the history commit (default (C + 255) // 256; 1: the original serial grid).", **_GD)
CHOICE("hybrid.gdn.conv_unroll", "int", 8, "GDN_CONV_UNROLL", doc="Conv unroll.", **_GD)
CHOICE("hybrid.gdn.prefetch", "bool", True, "GDN_PREFETCH", doc="Recurrence prefetch.", **_GD)
CHOICE("hybrid.gdn.row_lanes", "int", 16, "GDN_ROW_LANES", derive=_mtp_rows, from_pr="#350",
       doc="Lanes per value column of the row-split recurrence (MTP-drafted hybrids: 8, one form for every span).", **_GD)
CHOICE("hybrid.gdn.cols", "int", 2, "GDN_COLS", derive=_mtp_cols, from_pr="#350",
       doc="Value-column width of the row-split recurrence (MTP-drafted hybrids: 4).", **_GD)
CHOICE("hybrid.gdn.chunk", "bool", False, "GDN_CHUNK", devices=["rdna4"], rows=ROWS_PREFILL, kernels=["g_gdn_chunk_rdna4", "g_gdn_recurrence*"],
       from_pr="q38r9700 gdnpf",
       doc="gfx12 chunked (WY) gated delta-net prefill (gen_gdn_chunk.py): spans of 64+ tokens run g_gdn_chunk_rdna4 (f16 WMMA, f32 state), the "
           "sequential kernel's gfx12 twin the shorter ones; the gfx11 kernels do not change (128 x 128 heads only).")
CHOICE("hybrid.gdn.chunk11", "bool", False, "GDN_CHUNK11", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_chunk", "g_gdn_recurrence*"],
       from_pr="q38pf gdn",
       doc="gfx11 chunked (WY) gated delta-net prefill (gen_gdn_chunk.py arch rdna3): spans of 64+ tokens run g_gdn_chunk (RDNA3 f16 WMMA, f32 "
           "state), the sequential g_gdn_recurrence the shorter ones (decode, verify); its gfx12 twin is g_gdn_chunk_rdna4 with hybrid.gdn.chunk, "
           "else the sequential kernel (gfx12 numerics unchanged). 128 x 128 heads only.")
CHOICE("hybrid.gdn.chunk11_fuse", "bool", False, "GDN_CHUNK11_FUSE", devices=["rdna3"], rows=ROWS_PREFILL,
       kernels=["g_gdn_chunk", "g_gdn_conv", "g_gdn_recurrence*"], from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11 (single-form models): g_gdn_chunk (and its gfx12 twin) also run the conv1d + SiLU and the q / k norms of their "
           "spans on the raw qkv projection; g_gdn_conv skips the rows of spans of 64+ tokens and the history commit runs after the recurrence.")
CHOICE("hybrid.gdn.chunk11_gate", "bool", False, "GDN_CHUNK11_GATE", devices=["rdna3"], rows=ROWS_PREFILL,
       kernels=["g_gdn_chunk", "g_gdn_norm_gate*"], from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11 (single-form models): g_gdn_chunk (and its gfx12 twin) run the gated RMSNorm of their rows and write the "
           "mixer output; g_gdn_norm_gate_s (the norm-gate with the span metadata) leaves the rows of spans of 64+ tokens alone.")
CHOICE("hybrid.gdn.chunk11_cn", "int", 32, "GDN_CHUNK11_CN", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_chunk"], from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11 (plain kernel, not fuse / gate): g_gdn_chunk's chunk length, 16 or 32 (default). 16: 240 VGPR and 25.9 KB "
           "LDS (32: 253 / 53.7 KB), so 3 workgroups fit a WGP and the 48 head workgroups of a 27B span run in one round; a 16-row serial solve.")
CHOICE("hybrid.gdn.chunk11_alias", "bool", False, "GDN_CHUNK11_ALIAS", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_chunk"],
       from_pr="q38pf gdn", doc="With hybrid.gdn.chunk11: K^T exp(G - gc) lives in Q's LDS rows (-9 KB LDS at CN 32).")
CHOICE("hybrid.gdn.chunk11_opt", "str", "", "GDN_CHUNK11_OPT", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_chunk"], from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11: comma list of g_gdn_chunk options: kbo (K S / Q S kb-outer: one state rhs copy live, -56 VGPR peak), xpf (with fuse: the next chunk's qkv rows loaded during this chunk, loop-carried), scan (the g prefix sum unrolled, independent LDS loads), acc4 "
           "(the solve's dot products in 4 partial sums).")
CHOICE("prefill.gdn.fused11", "bool", False, "GDN_FUSED11", devices=["rdna3"], rows=ROWS_PREFILL,
       kernels=["g_gdn_fa", "g_gdn_fb", "g_gdn_conv", "g_gdn_norm_gate*"], from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11 (single-form models, 128 x 128 heads, conv 4): GEMM-shape epochs run the spans of 64+ tokens through the "
           "gfx11 fused pair g_gdn_fa + g_gdn_fb (gen_gdn_fused.py arch rdna3; its gfx12 twins restricted the same way) after the chain of the "
           "shorter spans (g_gdn_conv skips the long ones, g_gdn_norm_gate_s); the history commit runs last.")
CHOICE("prefill.gdn.fused11_regnorm", "bool", False, "GDN_FUSED11_REGNORM", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_fb"],
       from_pr="q38pf gdn",
       doc="With prefill.gdn.fused11: g_gdn_fb's norm-gate epilogue keeps O in registers (row sums of squares by a 16-lane DPP butterfly into a "
           "[32][8] LDS table) instead of a 32 x 132 f32 LDS tile: 57.5 -> 41.6 KB LDS, 237 VGPR, so 3 workgroups fit a WGP and the 48 head "
           "workgroups of a 27B span run in one round instead of two.")
CHOICE("hybrid.gdn.skip_long", "bool", False, "GDN_SKIP_LONG", devices=["rdna3"], rows=ROWS_PREFILL, kernels=["g_gdn_norm_gate_s", "g_gdn_qk_norm_s"],
       from_pr="q38pf gdn",
       doc="With hybrid.gdn.chunk11_fuse / chunk11_gate / prefill.gdn.fused11: g_gdn_norm_gate_s and g_gdn_qk_norm_s skip the whole row of a "
           "64+-token span and padding rows (the fused long-span kernel did that row's work); off, g_gdn_norm_gate_s still loads and computes "
           "those rows (.012 ms/token at 8k) and g_gdn_qk_norm_lv normalizes every live row (.004).")
CHOICE("prefill.gdn.fused2", "bool", False, "GDN_FUSED2", devices=["rdna4"], rows=ROWS_PREFILL, kernels=["g_gdn_fa_rdna4", "g_gdn_fb_rdna4"],
       from_pr="mxfp4st olayer",
       doc="gfx12 fused gated delta-net prefill in two launches (gen_gdn_fused.py): g_gdn_fa_rdna4 (conv + SiLU, q/k norms, gates, the WY solve "
           "and W = T beta e^gc K, U = T beta V, P per (value head, 32-token chunk), fully parallel) and g_gdn_fb_rdna4 (the serial state pass "
           "d = U - W S, O = e^gc Q S + P d, S update, norm-gate epilogue, conv history commit) replace conv, commit, qk_norm, the chunk kernel and "
           "norm_gate in GEMM-shape epochs; gfx11 and short epochs keep the chain (128 x 128 heads, conv 4).")
CHOICE("prefill.gdn.fused2_min", "int", 64, "GDN_FUSED2_MIN", devices=["rdna4"], rows=ROWS_PREFILL, kernels=["g_gdn_fa_rdna4", "g_gdn_fb_rdna4"],
       from_pr="mxfp4st olayer2",
       doc="With prefill.gdn.fused2: the smallest epoch (rows) that takes the fused pair: 64 = every GEMM-shape epoch; 128 = 64-row epochs (prompts and "
           "tails under 64 tokens) keep the chain, whose spans under 64 tokens run the exact sequential recurrence.")
CHOICE("prefill.gdn.ab_f8", "bool", False, "GDN_AB_F8", devices=["rdna4"], rows=ROWS_PREFILL, kernels=["g_ab_gemm_mxfp4s_store_pair_f8_m256_rdna4"],
       from_pr="mxfp4st olayer2",
       doc="MXFP4 split-plane hybrids with prefill.gdn.ab_q8 and the fp8 GEMMs (gen_mxfp4s.ab_f8): in GEMM-shape epochs whose rows are a multiple of 32 "
           "the 48-row GDN alpha / beta projections run as ONE paired skinny fp8 WMMA GEMM (32 x 48 tiles, both weights, K step 256) on the fp8 rows the "
           "producer twin already wrote for the qkv GEMM (%h8), not g_quant_q8 + two int8 16-token matvecs; gfx11 keeps the int8 launches.")
CHOICE("prefill.gdn.ab_q8", "bool", False, "GDN_AB_Q8", devices=["rdna4"], rows=ROWS_PREFILL, kernels=["g_quant_q8", "g_mv_mxfp4s_k5120_t16_q8"],
       from_pr="mxfp4st olayer",
       doc="MXFP4 split-plane hybrids, GEMM-shape epochs: the 48-row GDN alpha / beta projections run as the 16-token int8 matvec on h quantized "
           "once to int8, not as the f32 4-token matvec over h (gen_llm.ab_q8).")

# ======================================================================================================================
# Speculative decoding (gen_llm.py, draft/)
# ======================================================================================================================
_SP = dict(kernels=["g_spec_*", "g_dfl_*", "g_ng_*", "g_mtp_*"], rows=ROWS_DECODE + ROWS_STREAMS)
CHOICE("draft.verify.mm_from", "int", None, "SPEC_MM_FROM", dynamic=True,
       doc="Tokens from which a verify epoch takes the f16 WMMA GEMM (default 17 with int8 matvecs, else 5).", **_SP)
CHOICE("draft.verify.exact", "bool", False, "SPEC_EXACT", enc=("1", "0"),
       doc="Verify with the 4-token matvec at every width (decode's rounding) instead of the GEMM from 5 tokens.", **_SP)
CHOICE("draft.warm.mm_from", "int", 5, "DRAFT_MM_FROM", doc="The drafter's catch-up program takes the GEMM from this many tokens.", **_SP)
CHOICE("draft.propose.head", "str", "q4_0", "PROPOSE_HEAD", doc="q4_0: the proposals' head pass reads a load-time Q4_0 copy of the "
       "target's head (off: the head itself; q6_k: with PROPOSE_HEAD_ROWS the subset's rows stay Q6_K).", **_SP)
CHOICE("draft.propose.head_rows", "int", 0, "PROPOSE_HEAD_ROWS", kernels=["g_prep_*", "g_head_mv*_p40", "g_head_select_p"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="MTP proposals over a reduced draft vocabulary (0: off, the target's own head): the proposals' head pass reads a load-time Q4_0 "
       "copy of a Q6_K or BF16 head's rows [0, N) plus every added-token row (draft/prep_weights.py); verification keeps the head, so only acceptance moves.", **{})
CHOICE("draft.propose.block", "str", None, "MTP_BLOCK_PREP", kernels=["g_prep_*", "g_mv_*_q8*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="MTP proposals of a safetensors checkpoint whose NextN block is BF16: the block's matrices (eh_proj, attention, FFN) are read from a "
       "load-time Q8_0 or Q4_0 copy (q8_0 | q4_0; empty: as stored). The block feeds proposals only (verification never reads it), so only "
       "acceptance moves (draft/prep_weights.py, weights.loom).", **{})
CHOICE("draft.propose.head_pieces", "bool", False, "PROPOSE_HEAD_PIECES", enc=("1", "0"), kernels=["g_prep_*", "g_head_mv*_p40_pc*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="The proposal head's copy (draft.propose.head_rows, BF16 head) as several load-time prepared tensors of decode.head.piece_rows rows "
       "(draft/prep_weights.piece_entries): hrx-loom stages a prepared tensor's input whole through four lanes, so one N-row copy costs "
       "4 x N x 2H bytes of device budget while loading, pieces 4 x piece x 2H; one head launch per piece (g_head_mv*_pc<chunks>).", **{})
CHOICE("decode.head.verify", "str", None, "VERIFY_HEAD_PREP", kernels=["g_prep_*", "g_head_mv*_q8_pc*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="q8_0: the verified head of a safetensors checkpoint with an untied BF16 head reads a load-time Q8_0 copy (int8 activations, "
       "decode.head.piece_rows-row prepared tensors) instead of the BF16 tensor: about half the head bytes per step, and the BF16 tensor is "
       "no longer resident. CHANGES the verified output (lossy weights): opt-in, gated (golden vs the reference, near-tie statistics).", **{})
CHOICE("decode.head.piece_rows", "int", 16384, "HEAD_PIECE_ROWS", kernels=["g_head_mv*_pc*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="Rows per prepared piece of a pieced head (draft.propose.head_pieces, decode.head.verify); a multiple of 128.", **{})
CHOICE("draft.dflash.splits", "int", 32, "DFL_SPLITS", kernels=["g_dfl_attention", "g_dfl_ctx_split"], rows=ROWS_DECODE,
       doc="DFlash context-attention splits.")
CHOICE("draft.dflash.prep_weights", "bool", True, "DRAFTER_PREP", kernels=["g_dfl_*"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="A BF16/F16 drafter is used as Q8_0 at load (draft_weights.loom); False: as is.")
CHOICE("draft.ngram.max", "int", 4, "NGRAM_MAX", kernels=["g_ng_propose"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="Longest suffix compared by the n-gram drafter.")
CHOICE("draft.ngram.window", "int", 32768, "NGRAM_WINDOW", kernels=["g_ng_propose"], rows=ROWS_DECODE + ROWS_STREAMS,
       doc="History positions scanned per proposal.")

CHOICE("sampling.final_softcap", "bool", False, "FINAL_SOFTCAP", kernels=["g_head_select", "g_logits_export"], rows=[], from_pr="gemma-qat-clean",
       doc="The final logit softcap of a config that names it final_softcap (gemma4: 30) is applied where logit_softcap is: the top-64 sampling "
           "candidates (g_head_select) and the exported logits rows (g_logits_export) see cap * tanh(z / cap), as llama.cpp's gemma4 graph. "
           "Greedy tokens are unchanged (tanh is monotonic); without it temperature sampling and host logits use the uncapped, sharper "
           "distribution (logits gate: log-probs about 2x llama.cpp's, e.g. -19.6 vs -9.1).")
CHOICE("feature.logits_export", "bool", True, "LLM_LOGITS", kernels=["g_logits_export"], rows=[], from_pr="loom-skills#736",
       doc="The package carries the opt-in logits readback (g_logits_export, a card-config-guarded tail of @llm_advance, a guarded larger "
           "outputs allocation). Off by default at load (card config llm.logits); False drops the code from the package.")

_VK = dict(kernels=["vision"], rows=[], from_pr="loom-skills#1711")
CHOICE("vision.gemm.edge", "bool", False, "VISION_GEMM_EDGE", **_VK,
       doc="Encoder linears with K % 16 == 0 but K or N not a multiple of 64 (the 1152 x 4304 SigLIP FFN) on the WMMA gemm_edge "
           "instead of the scalar gemm_any: 6.6 + 16-22 -> 1.4 + 1.8 ms per layer (granite4_vision, 5 tiles).")
CHOICE("vision.patch_gemm", "bool", False, "VISION_PATCH_GEMM", **_VK,
       doc="Patch embedding as im2col + the WMMA GEMM (3 P^2 % 64 == 0, one weight): 64 -> 0.22 ms (5 tiles).")
CHOICE("vision.scale_reuse", "bool", False, "VISION_SCALE_REUSE", **_VK,
       doc="One row scale per encoder input, shared by its q / k / v projections.")
CHOICE("vision.attn.wmma", "bool", False, "VISION_ATTN_WMMA", **_VK,
       doc="Encoder attention on WMMA (attention_seg_wmma): granite4_vision tiles 3.1 -> 1.2 ms per layer; full-image layers of "
           "the other families (non-windowed).")

# ======================================================================================================================
# Not choices: everything else the generators and their tools read from the environment
# ======================================================================================================================
NOT("kbench experiment options of the gfx12 flash kernels (flash_r9700 suite; the shipped variants are choices)", "FLASH2_B2_OPTS", "FLASH2_G6_OPTS")
NOT("timing-only ablations of the gfx11 chunked GDN kernel (kbench; wrong results)", "GDN_CHUNK11_ABL")
NOT("timing-only ablations of the gfx11 wave-specialised m256 GEMM (kbench; wrong results)", "GEMM_M256_WS_ABL")
NOT("input path or file selection (not a model-affecting knob)", "ENCODER_IMAGE", "CATALOG", "LOOM_SKILLS", "LOOM_KB_ROOT", "LOOM_ROOT", "VENV", "HF", "HF_HOME",
    "HF_HUB_CACHE", "LD_LIBRARY_PATH", "LOOM_SERVE_STATE", "VISION_TEST_DIR", "FLASH2_OUT", "LLM_OUT")
NOT("transport between a generator and its subprocesses (set by the caller from cfg / the build)", "LLM_CONFIG", "LLM_DRAFT",
    "LLM_TOKENIZER", "GEMM_FORMATS", "GEMM_M256_MIXED", "GEMM_ACC_M256_ONLY", "GEMM_QGS_FMTS", "GEMM_QGS_D", "GEMM_F16O_ON", "GEMM_KMETA", "GEMM_PREFIX", "FLASH2_TARGET", "FLASH2_ROLE", "FLASH2_ARCH",
    "FLASH2_NAME", "FLASH2_KV_FN", "FLASH2_SCALE", "FLASH2_POS_BYTES")
NOT("kernel-test selection (which cases make_kernel_tests.py writes), not a model choice", "FLASH_TESTS", "GEMM_TESTS", "MOE_TESTS",
    "MOE_GEMM_TESTS", "DRAFTER_TESTS", "KTEST_GEMM_ALL", "KTEST_GEMM_ERR", "KTEST_HEADS_SFX", "KTEST_LLM", "PREFILL_CONT",
    "DEVICE_ARCH", "VISION_TEST_RDNA4", "VISION_TEST_EMIT")
NOT("draft/tune.py harness or its recorded result (the tuned drafting config is llm_config drafter.*, the optimizer's choice)",
    "TUNE_BASELINE", "TUNE_CTX_MAX", "TUNE_KIND", "TUNE_LONG", "TUNE_NGRAM", "TUNE_PRIOR", "TUNE_REQUIRE_DRAFT", "TUNE_UNGATED",
    "SPEC_OCC_MIN", "SPEC_CTX_MAX", "MEMORY_GIB")
NOT("build input with a command-line twin: the drafting config of a package is llm_config drafter.* and the stamped draft block",
    "DRAFT", "DRAFTER", "DRAFT_DEPTH", "SPEC", "DRAFTER_REQUANT")
NOT("machine memory facts used to size context and pool in model.json (build.py memory_cap), not a model choice",
    "LOOM_MEMORY_CAP_GIB", "LOOM_RESERVED_GIB")
NOT("checkpoint selection (the quantization is never a knob: plain Q4_K_M as on the cards)", "QUANT_TIER")
NOT("credential of the Hugging Face range reads (inspect_safetensors.py), never part of a build", "HF_TOKEN")
NOT("catalog build switch: hand-written catalog packages are exempt from resolution (build.py hands over before it)", "VISION")
NOT("provenance of a snapshot build (the stamp records it), not a model choice", "LOOM_SKILLS_COMMIT")
NOT("profiling ablation or debug switch, never part of a published build", "FLASH2_ABL", "DBG_NO_FLASH", "DBG_NO_GEMM")
NOT("deepseek2 kernel benchmarks that omit computation or write debug data", "MLA_DEC_ABL", "MLA_XE_DBG", "MLA_XF_ABL", "MOE_CW_NODQ", "MOE_ROUTE_NOTOPK")


def registered_env():
    """Every environment variable name the registry knows (choices and not-choices)."""
    return set(BY_ENV) | set(NOT_CHOICES)


def choice_for_env(env):
    return BY_ENV.get(env)


if __name__ == "__main__":
    import json
    import sys
    if "--list" in sys.argv:
        for c in CHOICES.values():
            print(f"{c.key:48} {c.env or '-':22} {c.type:5} {c.legacy!r}")
    else:
        json.dump({"choices": [c.as_dict() for c in CHOICES.values()], "not_choices": NOT_CHOICES}, sys.stdout, indent=1)
        print()
