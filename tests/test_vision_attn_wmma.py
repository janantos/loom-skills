"""Choice vision.attn.kernel (env VISION_ATTN): the image encoder's full attention on WMMA (vision/attn_wmma.py).

CPU only, stdlib only: the legacy value emits today's scalar kernel byte for byte; f16 / x3pv emit the tiled kernel with the same launch
arguments and a derived gfx12 twin; a variant over the workgroup-memory limit steps down (x3pv -> f16 -> scalar); the encoder plan of a
real projector (the Qwen3.8-27B mmproj header from the fleet dumps) launches the selected kernel in every full-attention layer.
The kernels' numerics are checked on the GPU by skills/loom-port-llm/starter/vision/tests/test_attn.py."""
import os
import re
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(STARTER / "vision"))
sys.path.insert(0, str(ROOT / "fleet"))
MMPROJ_DUMP = ROOT / "fleet/bartowski-Qwen3.8-27B-loom/gguf/mmproj-Qwen3.8-27B-f16.gguf.json.gz"
try:
    import gguf
except ImportError:   # the CI python has no gguf: EncoderPlan skips
    gguf = None
LAUNCH = "launch(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer)"


@contextmanager
def vision_attn(value):
    old = os.environ.get("VISION_ATTN")
    if value is None:
        os.environ.pop("VISION_ATTN", None)
    else:
        os.environ["VISION_ATTN"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VISION_ATTN", None)
        else:
            os.environ["VISION_ATTN"] = old


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import attn_wmma
        import gen_vision
        cls.A, cls.G = attn_wmma, gen_vision

    def test_legacy_is_the_scalar_kernel_byte_for_byte(self):
        for value in (None, "scalar"):
            with vision_attn(value):
                self.assertEqual(self.G.attention_full(72, 16, 3456, 0, 1152, 2304, 72 ** -0.5),
                                 self.G.attention(72, 16, 3456, 0, 1152, 2304, 72 ** -0.5))

    def test_most_precise_variant_that_fits(self):
        want = {64: "_x3pv", 72: "_x3pv", 80: "_x3pv", 96: "", 128: None}   # None: the scalar kernel
        for D, suffix in want.items():
            with vision_attn("x3pv"):
                name, _ = self.G.attention_full(D, 16, 16 * D, 0, 0, 0, D ** -0.5)
            self.assertEqual(name, f"v_attn_{D}x16_s{16 * D}_0_0_0" if suffix is None else f"v_attn_wmma_{D}x16_s{16 * D}_0_0_0{suffix}", D)
        for D in (64, 72, 80, 96):
            self.assertLessEqual(self.A.lds_bytes(D, "f16"), self.A.LDS_LIMIT)
        self.assertGreater(self.A.lds_bytes(96, "x3pv"), self.A.LDS_LIMIT)
        self.assertGreater(self.A.lds_bytes(128, "f16"), self.A.LDS_LIMIT)

    def test_same_launch_arguments_and_a_gfx12_twin(self):
        for value in ("f16", "x3pv"):
            for args in ((72, 16, 3456, 0, 1152, 2304, 72 ** -0.5), (64, 16, 1024, 0, 0, 0, 0.125)):
                with vision_attn(value):
                    name, text = self.G.attention_full(*args)
                self.assertIn("v_attn_wmma_", name)
                self.assertEqual(text.count(LAUNCH), 2, (value, name))          # the kernel and its twin
                twin = text[text.index(f'export("{name}_rdna4")'):]
                self.assertIn("kernel.def target(@rdna4)", text)
                self.assertNotIn("vector.fragment<rhs>", twin)                  # every rhs fragment rewritten for gfx12
                self.assertNotIn("vector<16xf16>, vector<16xf16>, vector<8xf32>", twin)
                mmas = len(re.findall(r"vector\.mma ", text[:text.index(f'export("{name}_rdna4")')]))
                nf = -(-(args[0] + 1) // 16)
                self.assertEqual(mmas, nf * 2 * 2 * (3 if value == "x3pv" else 1), (value, name))   # (S + O) x 2 key blocks x fragments

    def test_unknown_value_is_refused(self):
        with vision_attn("fast"):
            with self.assertRaises(AssertionError):
                self.G.attention_full(64, 16, 1024, 0, 0, 0, 0.125)


@unittest.skipUnless(gguf, "the gguf package (encoder.config reads the mmproj header with it)")
class EncoderPlan(unittest.TestCase):
    """The Qwen3.8-27B projector (qwen3vl_merger: fused QKV, head_dim 72, 27 layers) from its header dump."""

    @classmethod
    def setUpClass(cls):
        import encoder as EN
        import gguf_stub
        cls.EN = EN
        cls.tmp = tempfile.TemporaryDirectory()
        cls.mmproj = gguf_stub.write_stub(gguf_stub.load(str(MMPROJ_DUMP)), os.path.join(cls.tmp.name, "mmproj.gguf"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def attention_launches(self, value):
        with vision_attn(value):
            c = self.EN.config(self.mmproj)
            p = self.EN.build(c)
        return c, [k for k, _, _ in p.ops if k.startswith("v_attn")]

    def test_every_layer_launches_the_selected_kernel(self):
        c, legacy = self.attention_launches(None)
        self.assertEqual((c["D"], c["NH"], c["layers"]), (72, 16, 27))
        self.assertEqual(legacy, ["v_attn_72x16_s3456_0_1152_2304"] * 27)
        _, fast = self.attention_launches("x3pv")
        self.assertEqual(fast, ["v_attn_wmma_72x16_s3456_0_1152_2304_x3pv"] * 27)


if __name__ == "__main__":
    unittest.main()
