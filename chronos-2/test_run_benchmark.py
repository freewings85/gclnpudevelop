"""离线检查评估逻辑，不依赖 GPU 或模型权重。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import run_benchmark as runner
from run_benchmark import cfg
from train_precision import check_training_precision, configure_training


class TrainingPrecisionTest(unittest.TestCase):
    def test_default_does_not_override_framework(self):
        for device, mixed in (("cuda:0", True), ("npu:0", False)):
            self.assertEqual(configure_training("default", device, None), {})
            audit = dict(fp16=False, bf16=mixed, tf32=mixed, dtype="torch.float32")
            check_training_precision("default", device, audit)
            with self.assertRaises(RuntimeError):
                check_training_precision("default", device, dict(audit, bf16=not mixed))

    def test_explicit_comparisons(self):
        for device in ("cuda:0", "npu:0"):
            for precision in ("fp32", "bf16"):
                with self.subTest(device=device, precision=precision):
                    torch = MagicMock()
                    mixed = precision == "bf16"
                    flags = configure_training(precision, device, torch)
                    self.assertEqual(flags, dict(fp16=False, bf16=mixed, tf32=mixed and device == "cuda:0"))
                    if device == "npu:0":
                        self.assertIs(torch.npu.matmul.allow_hf32, mixed)
                        self.assertIs(torch.npu.conv.allow_hf32, mixed)
                    elif not mixed:
                        self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
                    check_training_precision(precision, device, dict(flags, dtype="torch.float32"))
                    with self.assertRaises(RuntimeError):
                        check_training_precision(precision, device, dict(flags, dtype="torch.float16"))

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            configure_training("fp16", "cuda:0", None)


class BenchmarkEvaluationTest(unittest.TestCase):
    def test_time_alignment(self):
        date = cfg.list_infer_dates()[0]
        original = pd.read_csv(runner.VAL_DIR / f"val_dataset_{date}.csv")
        shuffled = original.iloc[::-1]
        result = runner.checked_series(shuffled, date, "actual")
        np.testing.assert_array_equal(original.actual, result)
        for invalid in (original.iloc[1:], pd.concat([original.iloc[1:], original.iloc[-1:]]),
                        original.assign(actual=np.nan),
                        original.assign(ts=pd.to_datetime(original.ts) + pd.Timedelta(minutes=15))):
            with self.assertRaises(ValueError):
                runner.checked_series(invalid, date, "actual")

    def test_wape_includes_zero_and_negative_prices(self):
        frame = pd.DataFrame({"actual": [0, -2, 8], "pre_value": [1, -1, 10]})
        self.assertAlmostEqual(runner.score("mock", "ALL", frame)["wape_pct"], 40)
        with self.assertRaises(ValueError):
            runner.score("mock", "ALL", frame.assign(actual=0))

    def test_run_uses_original_scripts_and_pools_all_points(self):
        self.check_run(zero_dropout=False)

    def test_zero_dropout_only_changes_finetuning_and_skips_base(self):
        self.check_run(zero_dropout=True)

    def test_overrides_do_not_affect_inference(self):
        for precision in ("bf16", "fp32"):
            with self.subTest(precision=precision):
                self.check_run(zero_dropout=False, precision=precision)

    def check_run(self, zero_dropout, precision="default"):
        dates = cfg.list_infer_dates()
        actuals = {d: pd.read_csv(runner.VAL_DIR / f"val_dataset_{d}.csv") for d in dates}
        versions = ["chronos2_base", "chronos2_lora_202612311200", "chronos2_full_202612311200"]
        calls = []

        def launch(command, cwd, env, check):
            self.assertEqual(env["PYTHONHASHSEED"], "42")
            self.assertEqual(env["CHRONOS_BENCHMARK"], "1")
            self.assertNotIn("ACCELERATE_MIXED_PRECISION", env)
            self.assertTrue(check)
            self.assertEqual(cwd, cfg.CURRENT_DIR)
            script, *args = command[2:]
            calls.append(script)
            training = script in ("ft_test.py", "full_test.py")
            self.assertEqual(env["CHRONOS_TRAIN_PRECISION"], precision if training else "default")
            self.assertEqual(env["CHRONOS_ZERO_DROPOUT"], "1" if training and zero_dropout else "0")
            if training:
                self.assertEqual(args, [])
                (models / versions[1 if script == "ft_test.py" else 2]).mkdir()
                return
            version = Path(args[0]).name if args else versions[0]
            output = results / version
            output.mkdir(exist_ok=True)
            for date, actual in actuals.items():
                data = actual.assign(pre_value=actual.actual + 1)[["ts", "pre_value"]]
                data.iloc[::-1].to_csv(output / f"result_1200_{date}.csv", index=False)

        with tempfile.TemporaryDirectory() as tmp:
            models, results = Path(tmp) / "models", Path(tmp) / "output"
            (models / "chronos2_lora_202701011200").mkdir(parents=True)
            (results / versions[0]).mkdir(parents=True)
            (results / versions[0] / f"result_1300_{dates[0]}.csv").touch()
            with patch.dict("os.environ", ACCELERATE_MIXED_PRECISION="fp16", CHRONOS_TRAIN_PRECISION="fp32"), \
                    patch.object(cfg, "modelFinetunePath", str(models)), \
                    patch.object(cfg, "save_result_root_path", str(results)), \
                    patch("run_benchmark.subprocess.run", side_effect=launch):
                runner.run(["lora", "full"], Path(tmp), zero_dropout=zero_dropout, precision=precision)
            summary = pd.read_csv(Path(tmp) / "wape.csv")
        expected = ["base_test.py", "ft_test.py", "ft_infer_test.py", "full_test.py", "full_infer_test.py"]
        if zero_dropout:
            expected = expected[1:]
            versions = versions[1:]
        self.assertEqual(calls, expected)
        overall = summary[summary.pre_date == "ALL"]
        self.assertEqual(overall.model_version.tolist(), versions)
        total = pd.concat(actuals.values())
        np.testing.assert_array_equal(overall.n, len(total))
        np.testing.assert_allclose(overall.wape_pct, 100 * len(total) / total.actual.abs().sum())


if __name__ == "__main__":
    unittest.main()
