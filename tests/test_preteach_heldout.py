import importlib.util
import pathlib
import unittest

spec = importlib.util.spec_from_file_location(
    "preteach_heldout", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "preteach_heldout.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class PreteachHeldoutTests(unittest.TestCase):
    def test_pool_lists_never_look_at_the_text_itself(self):
        texts = {"a": {"counts": {"x": 5, "y": 1}, "tokens": 10},
                 "b": {"counts": {"y": 2}, "tokens": 10},
                 "c": {"counts": {"y": 1, "z": 9}, "tokens": 10}}
        g = mod.gains(texts, 1)["a"]
        self.assertEqual(g, {"own": 50.0, "pool_count": 0.0, "pool_texts": 10.0})


if __name__ == "__main__":
    unittest.main()
