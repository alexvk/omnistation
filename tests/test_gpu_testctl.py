import datetime as dt
import unittest

from gpu_testctl import (
    Thresholds,
    evaluate_sample,
    parse_gpu_selection,
    parse_samples,
)


class GpuTestCtlTests(unittest.TestCase):
    def test_parse_samples_from_nvidia_smi_csv(self):
        raw = (
            "0, GPU-abc, NVIDIA L4, 42, 95, 11, 1024, 23034, "
            "68.5, 72.0, 35, 1410, 6251, 0\n"
        )
        samples = parse_samples(raw, dt.datetime(2026, 4, 24, tzinfo=dt.timezone.utc))

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].index, 0)
        self.assertEqual(samples[0].uuid, "GPU-abc")
        self.assertEqual(samples[0].name, "NVIDIA L4")
        self.assertEqual(samples[0].temp_c, 42.0)
        self.assertEqual(samples[0].ecc_volatile_uncorrected, 0)

    def test_gpu_selection_supports_ranges_and_deduplication(self):
        selected = parse_gpu_selection("0,2-3,2", available=[0, 1, 2, 3])
        self.assertEqual(selected, [0, 2, 3])

    def test_thresholds_flag_temperature_and_ecc(self):
        raw = (
            "0, GPU-abc, NVIDIA L4, 91, 95, 11, 1024, 23034, "
            "68.5, 72.0, 35, 1410, 6251, 1\n"
        )
        sample = parse_samples(raw)[0]
        findings = evaluate_sample(sample, Thresholds(max_temp_c=85, max_ecc_errors=0))
        metrics = {finding.metric for finding in findings}

        self.assertIn("temperature.gpu", metrics)
        self.assertIn("ecc.errors.uncorrected.volatile.total", metrics)

    def test_low_utilization_threshold_waits_for_warmup(self):
        raw = (
            "0, GPU-abc, NVIDIA L4, 42, 10, 11, 1024, 23034, "
            "68.5, 72.0, 35, 1410, 6251, 0\n"
        )
        sample = parse_samples(raw)[0]
        thresholds = Thresholds(min_util_pct=80, warmup_seconds=30)

        early = evaluate_sample(sample, thresholds, elapsed_seconds=10, require_utilization=True)
        late = evaluate_sample(sample, thresholds, elapsed_seconds=31, require_utilization=True)

        self.assertEqual(early, [])
        self.assertEqual(late[0].metric, "utilization.gpu")


if __name__ == "__main__":
    unittest.main()
