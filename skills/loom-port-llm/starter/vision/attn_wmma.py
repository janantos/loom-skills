"""Vision encoder full attention on WMMA (gfx11; gen_gemm_rdna4.with_twins derives the gfx12 twin).

attention_wmma(D, NH, S, OQ, OK, OV, scale, precision) is a drop-in for gen_vision.attention(...) without a window: the same launch
arguments (tokens, gw, q, k, v, o); q/k/v rows are f32 [tokens x S] at column offsets OQ/OK/OV + h*D, o is f32 [tokens x D*NH].
gen_vision.attention(...) runs one 32-lane workgroup per (query, head) and reads every key row from global memory in scalar f32;
its time grows with the square of the patch count (Qwen3.8-27B, 1437x1372 image, 7972 patches x 27 layers: ~65 s on Strix Halo).

Workgroup = 64 queries x 1 head, 4 waves (each owns 16 query rows). Per 32-key tile: K [32 x DP] and V^T [DP x 32] are staged in
workgroup memory as f16, S = Q K^T on WMMA (f32 accumulate), online softmax (lane = row, two lanes per row split the 32 keys,
xor-16 shuffle), P (f16) back to workgroup memory, O += P V on WMMA. The per-row rescale and 1/l go through a [64 x 16] tile read
as a result fragment, so nothing depends on the WMMA register layout (which is what lets the gfx12 twin be derived).
The head dim is padded to DP (a multiple of 16 with room for one more column): pad column D of Q is 1 and of K is 0 for live keys,
-30000 for keys past the end, which masks the last tile without per-element tests.

precision
  "f16"   Q, K, P, V rounded to f16 (max error ~1e-2 on sharp logits).
  "x3pv"  each of Q, K, P, V split into an f16 high part and an f16 low part (the rounding remainder):
          S = Qh Kh^T + Ql Kh^T + Qh Kl^T, O += Ph Vh + Pl Vh + Ph Vl. Matches NumPy f32 to 1e-4; the low parts of P and V reuse
          the Q staging area (free once Q is in registers) and the output tile reuses the K/S/P area after the key loop.
lds_bytes(D, precision) is the workgroup memory a variant needs; gen_vision.attention_full picks the most precise one that fits.
"""
BQ, KT = 64, 32
PRECISIONS = ("f16", "x3pv")
LDS_LIMIT = 65536   # workgroup memory per workgroup (gfx11 and gfx12)


def lds_bytes(D, precision):
    """Workgroup memory of attention_wmma(D, ..., precision): Q (+ low part / P, V low parts), the K/S/P arena (reused for O), V^T, the row tile."""
    DP = -(-(D + 1) // 16) * 16
    QS = KS = DP + 8
    VS = PS = KT + 8
    nk = 2 if precision == "x3pv" else 1
    q = max(BQ * QS * 2 * nk, (BQ * PS * 2 + DP * VS * 2) if nk == 2 else 0)
    arena = max(KT * KS * 2 * nk + BQ * KT * 4 + BQ * PS * 2, BQ * DP * 4)
    return q + arena + DP * VS * 2 + BQ * 16 * 4


def attention_wmma(D, NH, S, OQ, OK, OV, scale, precision="x3pv", maxrows=65536):
    """(name, kernel text) of the gfx11 kernel; precision "f16" or "x3pv" (see the module docstring)."""
    assert precision in PRECISIONS, precision
    split = split_pv = precision == "x3pv"
    DP = -(-(D + 1) // 16) * 16          # padded head dim with room for the mask column
    NF = DP // 16                        # 16-dim fragments
    CH = D // 8                          # 8-wide f32 chunks per head row
    assert D % 8 == 0
    QS, KS, VS, PS = DP + 8, DP + 8, KT + 8, KT + 8   # padded LDS row lengths (halves)
    E = D * NH
    name = f"v_attn_wmma_{D}x{NH}_s{S}_{OQ}_{OK}_{OV}" + ("_x3pv" if split else "")
    NK = 2 if split else 1
    PLB = BQ * PS * 2; VLB = DP * VS * 2
    KBY = KT * KS * 2; QBY = BQ * QS * 2
    OFF_SS = KBY * NK; OFF_PS = OFF_SS + BQ * KT * 4
    ARENA = max(OFF_PS + BQ * PS * 2, BQ * DP * 4)
    QLST = f"\n    vector.store %ql, %Ql[%r, %col] : vector<8xf16>, view<{BQ}x{QS}xf16>" if split else ""
    PLST = """
    %phf = vector.extf %ph : vector<16xf16> to vector<16xf32>
    %prs = vector.subf %p, %phf : vector<16xf32>
    %pl = vector.fptrunc %prs : vector<16xf32> to vector<16xf16>
    vector.store %pl, %Pl[%srow, %bscol] : vector<16xf16>, view<""" + f"{BQ}x{PS}xf16>" if split_pv else ""
    KLST = f"\n      vector.store %kl, %Kl[%r, %col] : vector<8xf16>, view<{KT}x{KS}xf16>" if split else ""
    o = []
    a = o.append
    a(f'''kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %heads = index.constant {NH} : index
  %tp = index.add %tokens, %c63 : index
  %qtiles = index.div %tp, %c64 : index
  kernel.launch.config workgroups(%qtiles, %heads, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {maxrows})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %cCH = index.constant {CH} : index
  %cD = index.constant {D} : index
  %cQCH = index.constant {BQ * CH} : index
  %cKCH = index.constant {KT * CH} : index
  %zf = scalar.constant 0.0 : f32
  %onef = scalar.constant 1.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %scale = scalar.constant {float(scale)!r} : f32
  %scv = vector.splat %scale : vector<8xf32>
  %z8f = vector.splatf 0.0 : vector<8xf32>
  %z8h = vector.splatf 0.0 : vector<8xf16>
  %exchange = scalar.constant 16 : i32
  %width = scalar.constant 32 : i32
  %qt_id = kernel.workgroup.id<x> : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, {NH - 1})] : index
  %wi = kernel.workitem.id<x> : index
  %tid = index.assume %wi [range(%wi, 0, 127)] : index
  %sg = kernel.subgroup.id : index
  %wave = index.assume %sg [range(%sg, 0, 3)] : index
  %ln = kernel.subgroup.lane.id : index
  %lane = index.assume %ln [range(%ln, 0, 31)] : index
  %lane_row = index.rem %lane, %c16 : index
  %lh = index.div %lane, %c16 : index
  %wrow = index.mul %wave, %c16 : index
  %bwrow = index.assume %wrow [range(%wrow, 0, 48)] : index
  %q0 = index.mul %qt_id, %c64 : index
  %qcol = index.madd %h, %cD, %cOQ : index
  %kcol = index.madd %h, %cD, %cOK : index
  %vcol = index.madd %h, %cD, %cOV : index
  %qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x{S}xf32>
  %kv = buffer.view %k[%zero] : buffer -> view<[%tokens]x{S}xf32>
  %vv = buffer.view %v[%zero] : buffer -> view<[%tokens]x{S}xf32>
  %qs_b = index.constant {max(QBY * NK, PLB + VLB if split_pv else 0)} : offset
  %qs_buf = buffer.alloca<workgroup> align(16) %qs_b : buffer
  %vlo_off = index.constant {PLB} : offset
  %Pl = buffer.view %qs_buf[%zero] : buffer -> view<{BQ}x{PS}xf16>
  %Vl = buffer.view %qs_buf[%vlo_off] : buffer -> view<{DP}x{VS}xf16>
  %Qs = buffer.view %qs_buf[%zero] : buffer -> view<{BQ}x{QS}xf16>
  %qlo_off = index.constant {QBY * (NK - 1)} : offset
  %Ql = buffer.view %qs_buf[%qlo_off] : buffer -> view<{BQ}x{QS}xf16>
  %ar_b = index.constant {ARENA} : offset
  %ar_buf = buffer.alloca<workgroup> align(16) %ar_b : buffer
  %Ks = buffer.view %ar_buf[%zero] : buffer -> view<{KT}x{KS}xf16>
  %klo_off = index.constant {KBY * (NK - 1)} : offset
  %Kl = buffer.view %ar_buf[%klo_off] : buffer -> view<{KT}x{KS}xf16>
  %ss_off = index.constant {OFF_SS} : offset
  %Ss = buffer.view %ar_buf[%ss_off] : buffer -> view<{BQ}x{KT}xf32>
  %ps_off = index.constant {OFF_PS} : offset
  %Ps = buffer.view %ar_buf[%ps_off] : buffer -> view<{BQ}x{PS}xf16>
  %Os = buffer.view %ar_buf[%zero] : buffer -> view<{BQ}x{DP}xf32>
  %vs_b = index.constant {DP * VS * 2} : offset
  %vs_buf = buffer.alloca<workgroup> align(16) %vs_b : buffer
  %Vt = buffer.view %vs_buf[%zero] : buffer -> view<{DP}x{VS}xf16>
  %cs_b = index.constant {BQ * 16 * 4} : offset
  %cs_buf = buffer.alloca<workgroup> align(16) %cs_b : buffer
  %Cs = buffer.view %cs_buf[%zero] : buffer -> view<{BQ}x16xf32>''')
    o[0] = o[0].replace("  %qcol = index.madd", f"  %cOQ = index.constant {OQ} : index\n  %cOK = index.constant {OK} : index\n  %cOV = index.constant {OV} : index\n  %qcol = index.madd", 1)
    # ---- stage Q (scaled, f16); pad columns D.. : column D = 1, rest 0
    a(f'''  scf.for %c = [%tid to %cQCH step %c128] {{
    %bc = index.assume %c [lt(%c, {BQ * CH})] : index
    %r0 = index.div %bc, %cCH : index
    %r = index.assume %r0 [range(%r0, 0, {BQ - 1})] : index
    %ch = index.rem %bc, %cCH : index
    %col = index.mul %ch, %c8 : index
    %row = index.add %q0, %r : index
    %live = index.cmp ult, %row, %tokens : index
    %qh, %ql = scf.if %live -> (vector<8xf16>, vector<8xf16>) {{
      %brow = index.assume %row [lt(%row, %tokens)] : index
      %gc0 = index.add %qcol, %col : index
      %gc = index.assume %gc0 [range(%gc0, 0, {S - 8})] : index
      %x = vector.load %qv[%brow, %gc] : view<[%tokens]x{S}xf32> -> vector<8xf32>
      %xs = vector.mulf %x, %scv : vector<8xf32>
      %xh = vector.fptrunc %xs : vector<8xf32> to vector<8xf16>
      %xhf = vector.extf %xh : vector<8xf16> to vector<8xf32>
      %xr = vector.subf %xs, %xhf : vector<8xf32>
      %xl = vector.fptrunc %xr : vector<8xf32> to vector<8xf16>
      scf.yield %xh, %xl : vector<8xf16>, vector<8xf16>
    }} else {{
      scf.yield %z8h, %z8h : vector<8xf16>, vector<8xf16>
    }}
    vector.store %qh, %Qs[%r, %col] : vector<8xf16>, view<{BQ}x{QS}xf16>{QLST}
  }}
  %padq = index.cmp ult, %tid, %c64 : index
  scf.if %padq {{''')
    for pc in range(D, DP, 8):
        a(f'''    %pq{pc} = index.constant {pc} : index
    vector.store %z8h, %Qs[%tid, %pq{pc}] : vector<8xf16>, view<{BQ}x{QS}xf16>''' + (f"\n    vector.store %z8h, %Ql[%tid, %pq{pc}] : vector<8xf16>, view<{BQ}x{QS}xf16>" if split else ""))
    a(f'''    %one_h = scalar.constant 1.0 : f16
    view.store %one_h, %Qs[%tid, %cD] : f16, view<{BQ}x{QS}xf16>
  }}
  %padv = index.cmp uge, %tid, %c64 : index
  scf.if %padv {{
    %t2 = index.sub %tid, %c64 : index
    %pvr0 = index.div %t2, %c8 : index
    %pvc0 = index.rem %t2, %c8 : index
    %pvr = index.add %pvr0, %cD : index
    %pvc = index.mul %pvc0, %c8 : index
    %pvr_lt = index.cmp ult, %pvr, %c{DP} : index
    %pvc_lt = index.cmp ult, %pvc, %c32 : index
    %pv_ok = scalar.andi %pvr_lt, %pvc_lt : i1
    scf.if %pv_ok {{
      %bpvr = index.assume %pvr [range(%pvr, {D}, {DP - 1})] : index
      vector.store %z8h, %Vt[%bpvr, %pvc] : vector<8xf16>, view<{DP}x{VS}xf16>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    a(f"  %c{DP} = index.constant {DP} : index")
    # move the %cDP constant before its use
    for f in range(NF):
        a(f'''  %fc{f} = index.constant {16 * f} : index
  %qf{f} = vector.fragment.load<lhs> %Qs[%bwrow, %fc{f}] shape [%c16, %c16] : view<{BQ}x{QS}xf16> -> vector<16xf16>''' + (f"\n  %qlf{f} = vector.fragment.load<lhs> %Ql[%bwrow, %fc{f}] shape [%c16, %c16] : view<{BQ}x{QS}xf16> -> vector<16xf16>" if split else ""))
    a('''  %init = vector.fragment<init> %z8f shape [%c16, %c16] : vector<8xf32>
  %mrow = scalar.constant -3.0e38 : f32
  %kp = index.add %tokens, %c31 : index
  %ktiles = index.div %kp, %c32 : index
  %srow0 = index.add %bwrow, %lane_row : index
  %srow = index.assume %srow0 [range(%srow0, 0, 63)] : index
  %scol = index.mul %lh, %c16 : index
  %bscol = index.assume %scol [range(%scol, 0, 16)] : index
  %ccol = index.mul %lh, %c8 : index
  %bccol = index.assume %ccol [range(%ccol, 0, 8)] : index''')
    accs_init = ", ".join(f"%acc{f}_c = %init : vector<8xf32>" for f in range(NF))
    accs_t = ", ".join(["vector<8xf32>"] * NF)
    a(f'''  %m_f, %l_f, {", ".join(f"%acc{f}_f" for f in range(NF))} = scf.for %kt = [%c0 to %ktiles step %c1](%m_c = %mrow : f32, %l_c = %zf : f32, {accs_init}) -> (f32, f32, {accs_t}) {{
    %k0 = index.mul %kt, %c32 : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.for %c = [%tid to %cKCH step %c128] {{
      %bc = index.assume %c [lt(%c, {KT * CH})] : index
      %r0 = index.div %bc, %cCH : index
      %r = index.assume %r0 [range(%r0, 0, {KT - 1})] : index
      %ch = index.rem %bc, %cCH : index
      %col = index.mul %ch, %c8 : index
      %key = index.add %k0, %r : index
      %live = index.cmp ult, %key, %tokens : index
      %kh, %kl, %vx = scf.if %live -> (vector<8xf16>, vector<8xf16>, vector<8xf32>) {{
        %bkey = index.assume %key [lt(%key, %tokens)] : index
        %kc0 = index.add %kcol, %col : index
        %kc = index.assume %kc0 [range(%kc0, 0, {S - 8})] : index
        %kx = vector.load %kv[%bkey, %kc] : view<[%tokens]x{S}xf32> -> vector<8xf32>
        %kxh = vector.fptrunc %kx : vector<8xf32> to vector<8xf16>
        %vc0 = index.add %vcol, %col : index
        %vc = index.assume %vc0 [range(%vc0, 0, {S - 8})] : index
        %vxx = vector.load %vv[%bkey, %vc] : view<[%tokens]x{S}xf32> -> vector<8xf32>
        %kxhf = vector.extf %kxh : vector<8xf16> to vector<8xf32>
        %kxr = vector.subf %kx, %kxhf : vector<8xf32>
        %kxl = vector.fptrunc %kxr : vector<8xf32> to vector<8xf16>
        scf.yield %kxh, %kxl, %vxx : vector<8xf16>, vector<8xf16>, vector<8xf32>
      }} else {{
        scf.yield %z8h, %z8h, %z8f : vector<8xf16>, vector<8xf16>, vector<8xf32>
      }}
      vector.store %kh, %Ks[%r, %col] : vector<8xf16>, view<{KT}x{KS}xf16>{KLST}
      %vh = vector.fptrunc %vx : vector<8xf32> to vector<8xf16>
      %vhf = vector.extf %vh : vector<8xf16> to vector<8xf32>
      %vrs = vector.subf %vx, %vhf : vector<8xf32>
      %vl = vector.fptrunc %vrs : vector<8xf32> to vector<8xf16>''')
    for i in range(8):
        a(f'''      %ve{i} = vector.extract %vh[{i}] : vector<8xf16> -> f16
      %vr{i}a = index.constant {i} : index
      %vr{i}b = index.add %col, %vr{i}a : index
      %vr{i} = index.assume %vr{i}b [range(%vr{i}b, 0, {D - 1})] : index
      view.store %ve{i}, %Vt[%vr{i}, %r] : f16, view<{DP}x{VS}xf16>''' + (f"""
      %vle{i} = vector.extract %vl[{i}] : vector<8xf16> -> f16
      view.store %vle{i}, %Vl[%vr{i}, %r] : f16, view<{DP}x{VS}xf16>""" if split_pv else ""))
    a(f'''    }}
    %padk = index.cmp ult, %tid, %c32 : index
    scf.if %padk {{
      %kr = index.assume %tid [range(%tid, 0, 31)] : index''')
    for pc in range(D, DP, 8):
        a(f'''      %pk{pc} = index.constant {pc} : index
      vector.store %z8h, %Ks[%kr, %pk{pc}] : vector<8xf16>, view<{KT}x{KS}xf16>''' + (f"\n      vector.store %z8h, %Kl[%kr, %pk{pc}] : vector<8xf16>, view<{KT}x{KS}xf16>" if split else ""))
    a(f'''      %pkey = index.add %k0, %kr : index
      %plive = index.cmp ult, %pkey, %tokens : index
      %mval = scf.if %plive -> (f16) {{
        %z1 = scalar.constant 0.0 : f16
        scf.yield %z1 : f16
      }} else {{
        %nb = scalar.constant -30000.0 : f16
        scf.yield %nb : f16
      }}
      view.store %mval, %Ks[%kr, %cD] : f16, view<{KT}x{KS}xf16>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    # S = Q K^T for the wave's 16 rows x 32 keys
    for kb in range(KT // 16):
        prev = "%init"
        a(f'''    %kb{kb}c = index.constant {16 * kb} : index
    %kn{kb}a = index.add %kb{kb}c, %lane_row : index
    %kn{kb} = index.assume %kn{kb}a [range(%kn{kb}a, 0, {KT - 1})] : index''')
        for f in range(NF):
            a(f'''    %krv{kb}_{f} = vector.load %Ks[%kn{kb}, %fc{f}] : view<{KT}x{KS}xf16> -> vector<16xf16>
    %krh{kb}_{f} = vector.fragment<rhs> %krv{kb}_{f} shape [%c16, %c16] : vector<16xf16>
    %s{kb}_{f} = vector.mma %qf{f}, %krh{kb}_{f}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
            prev = f"%s{kb}_{f}"
            if split:
                a(f'''    %krlv{kb}_{f} = vector.load %Kl[%kn{kb}, %fc{f}] : view<{KT}x{KS}xf16> -> vector<16xf16>
    %krl{kb}_{f} = vector.fragment<rhs> %krlv{kb}_{f} shape [%c16, %c16] : vector<16xf16>
    %sa{kb}_{f} = vector.mma %qlf{f}, %krh{kb}_{f}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %sb{kb}_{f} = vector.mma %qf{f}, %krl{kb}_{f}, %sa{kb}_{f} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
                prev = f"%sb{kb}_{f}"
        a(f"    vector.fragment.store<result> {prev}, %Ss[%bwrow, %kb{kb}c] shape [%c16, %c16] : vector<8xf32>, view<{BQ}x{KT}xf32>")
    a(f'''    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %sv = vector.load %Ss[%srow, %bscol] : view<{BQ}x{KT}xf32> -> vector<16xf32>
    %tmax0 = vector.reduce<maxnumf> %sv, %neg_big : vector<16xf32>, f32
    %tmaxo, %tmaxu = kernel.subgroup.shuffle<xor> %tmax0, %exchange, %width : f32, i32, i32
    %tmax = scalar.maxnumf %tmax0, %tmaxo : f32
    %m_n = scalar.maxnumf %m_c, %tmax : f32
    %dm = scalar.subf %m_c, %m_n : f32
    %corr = scalar.expf<afn> %dm : f32
    %mv = vector.splat %m_n : vector<16xf32>
    %sd = vector.subf %sv, %mv : vector<16xf32>
    %p = vector.expf<afn> %sd : vector<16xf32>
    %ps0 = vector.reduce<addf> %p, %zf : vector<16xf32>, f32
    %pso, %psu = kernel.subgroup.shuffle<xor> %ps0, %exchange, %width : f32, i32, i32
    %psum = scalar.addf %ps0, %pso : f32
    %lc = scalar.mulf %l_c, %corr : f32
    %l_n = scalar.addf %lc, %psum : f32
    %ph = vector.fptrunc %p : vector<16xf32> to vector<16xf16>
    vector.store %ph, %Ps[%srow, %bscol] : vector<16xf16>, view<{BQ}x{PS}xf16>{PLST}
    %corr8 = vector.splat %corr : vector<8xf32>
    vector.store %corr8, %Cs[%srow, %bccol] : vector<8xf32>, view<{BQ}x16xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %cf = vector.fragment.load<result> %Cs[%bwrow, %c0] shape [%c16, %c16] : view<{BQ}x16xf32> -> vector<8xf32>''')
    for kb in range(KT // 16):
        a(f"    %pf{kb} = vector.fragment.load<lhs> %Ps[%bwrow, %kb{kb}c] shape [%c16, %c16] : view<{BQ}x{PS}xf16> -> vector<16xf16>")
        if split_pv:
            a(f"    %plf{kb} = vector.fragment.load<lhs> %Pl[%bwrow, %kb{kb}c] shape [%c16, %c16] : view<{BQ}x{PS}xf16> -> vector<16xf16>")
    for f in range(NF):
        a(f'''    %ac{f} = vector.mulf %acc{f}_c, %cf : vector<8xf32>
    %dn{f}a = index.add %fc{f}, %lane_row : index
    %dn{f} = index.assume %dn{f}a [range(%dn{f}a, 0, {DP - 1})] : index''')
        prev = f"%ac{f}"
        for kb in range(KT // 16):
            a(f'''    %vrv{f}_{kb} = vector.load %Vt[%dn{f}, %kb{kb}c] : view<{DP}x{VS}xf16> -> vector<16xf16>
    %vrh{f}_{kb} = vector.fragment<rhs> %vrv{f}_{kb} shape [%c16, %c16] : vector<16xf16>
    %an{f}_{kb} = vector.mma %pf{kb}, %vrh{f}_{kb}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
            prev = f"%an{f}_{kb}"
            if split_pv:
                a(f'''    %vlv{f}_{kb} = vector.load %Vl[%dn{f}, %kb{kb}c] : view<{DP}x{VS}xf16> -> vector<16xf16>
    %vlh{f}_{kb} = vector.fragment<rhs> %vlv{f}_{kb} shape [%c16, %c16] : vector<16xf16>
    %apa{f}_{kb} = vector.mma %plf{kb}, %vrh{f}_{kb}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %an{f}_{kb}x = vector.mma %pf{kb}, %vlh{f}_{kb}, %apa{f}_{kb} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
                prev = f"%an{f}_{kb}x"
    last = KT // 16 - 1
    xs = "x" if split_pv else ""
    a(f"    scf.yield %m_n, %l_n, {', '.join(f'%an{f}_{last}{xs}' for f in range(NF))} : f32, f32, {accs_t}\n  }}")
    # normalize and write out
    a(f'''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %invl = scalar.divf %onef, %l_f : f32
  %inv8 = vector.splat %invl : vector<8xf32>
  vector.store %inv8, %Cs[%srow, %bccol] : vector<8xf32>, view<{BQ}x16xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %if = vector.fragment.load<result> %Cs[%bwrow, %c0] shape [%c16, %c16] : view<{BQ}x16xf32> -> vector<8xf32>''')
    for f in range(NF):
        a(f'''  %of{f} = vector.mulf %acc{f}_f, %if : vector<8xf32>
  vector.fragment.store<result> %of{f}, %Os[%bwrow, %fc{f}] shape [%c16, %c16] : vector<8xf32>, view<{BQ}x{DP}xf32>''')
    a(f'''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ov = buffer.view %o[%zero] : buffer -> view<[%tokens]x{E}xf32>
  %ocol = index.mul %h, %cD : index
  scf.for %c = [%tid to %cQCH step %c128] {{
    %bc = index.assume %c [lt(%c, {BQ * CH})] : index
    %r0 = index.div %bc, %cCH : index
    %r = index.assume %r0 [range(%r0, 0, {BQ - 1})] : index
    %ch = index.rem %bc, %cCH : index
    %col = index.mul %ch, %c8 : index
    %row = index.add %q0, %r : index
    %live = index.cmp ult, %row, %tokens : index
    scf.if %live {{
      %brow = index.assume %row [lt(%row, %tokens)] : index
      %x = vector.load %Os[%r, %col] : view<{BQ}x{DP}xf32> -> vector<8xf32>
      %gc0 = index.add %ocol, %col : index
      %gc = index.assume %gc0 [range(%gc0, 0, {E - 8})] : index
      vector.store %x, %ov[%brow, %gc] : vector<8xf32>, view<[%tokens]x{E}xf32>
    }}
  }}
  kernel.return
}}
''')
    src = "\n".join(o)
    src = src.replace("{QLST}", f"\n    vector.store %ql, %Ql[%r, %col] : vector<8xf16>, view<{BQ}x{QS}xf16>" if split else "")
    src = src.replace("{KLST}", f"\n      vector.store %kl, %Kl[%r, %col] : vector<8xf16>, view<{KT}x{KS}xf16>" if split else "")
    # %cDP is used inside the V^T pad block before its definition line: hoist it to the constants
    src = src.replace(f"  %c{DP} = index.constant {DP} : index\n", "")
    src = src.replace("  %cD = index.constant", f"  %c{DP} = index.constant {DP} : index\n  %cD = index.constant", 1)
    return name, src
