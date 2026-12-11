"""Check scoring and alignment semantics before interpreting sweep statistics."""
import unittest
import numpy as np
from parameter_sweep import app, iou, summarize


class SweepChecks(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou([0, 8], [0, 8]), 1)
        self.assertEqual(iou([0, 4], [4, 8]), 0)
        self.assertAlmostEqual(iou([2, 7], [0, 8]), 5/8)

    def test_wrong_source_counts_and_localization(self):
        def row(positive, predicted, correct):
            return dict(positive=positive, predicted=predicted, correct_source=correct,
                        reference_iou=1. if correct else 0., query_iou=1. if correct else 0.,
                        sample_count=8, min_samples=3, endpoint_mae_seconds=0. if correct else None,
                        estimated_warm_query_seconds=.1)
        result = summarize([row(True, True, True), row(True, True, False), row(True, False, False),
                            row(False, True, False), row(False, False, False)])
        self.assertEqual((result['tp_correct_source'], result['fp_wrong_source_or_negative'],
                          result['fn_missing_or_wrong_source'], result['tn']), (1, 2, 2, 1))
        self.assertAlmostEqual(result['f1'], 1/3)
        self.assertAlmostEqual(result['mean_reference_iou_all_positives'], 1/3)
        self.assertEqual(result['negative_fpr'], .5)
        self.assertAlmostEqual(result['localization_f1_iou80'], 1/3)
        self.assertEqual(result['endpoint_mae_matched_only_seconds'], 0)

    def test_minimum_run_and_order(self):
        times = np.arange(6, dtype=float)
        sim = np.eye(6)
        self.assertEqual(len(app.temporal_match(times, times, sim, .9, 1)['pairs']), 6)
        self.assertIsNone(app.temporal_match(times, times, sim, .9, 1, 7))
        self.assertIsNone(app.temporal_match(times, times, sim[:, ::-1], .9, 1, 3))

    def test_gap_breaks_continuity(self):
        times = np.arange(7, dtype=float)
        sim = np.eye(7)
        sim[3, 3] = 0
        self.assertEqual(len(app.temporal_match(times, times, sim, .9, 1, 3)['pairs']), 3)
        self.assertIsNone(app.temporal_match(times, times, sim, .9, 1, 4))


if __name__ == '__main__':
    unittest.main()
