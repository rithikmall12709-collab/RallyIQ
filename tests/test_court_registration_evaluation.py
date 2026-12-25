import unittest
import numpy as np

from evaluate_court_registration import best_corner_alignment


class CourtRegistrationEvaluationTests(unittest.TestCase):
    def test_alignment_handles_cyclic_corner_order(self):
        reference = np.asarray([[0, 100], [100, 100], [90, 0], [10, 0]], dtype=float)
        predicted = np.roll(reference, 2, axis=0)
        aligned, errors = best_corner_alignment(predicted, reference)
        self.assertTrue(np.allclose(predicted, aligned))
        self.assertTrue(np.allclose(errors, 0.0))

    def test_alignment_handles_reversed_corner_orientation(self):
        reference = np.asarray([[0, 100], [100, 100], [90, 0], [10, 0]], dtype=float)
        predicted = reference[::-1]
        aligned, errors = best_corner_alignment(predicted, reference)
        self.assertTrue(np.allclose(predicted, aligned))
        self.assertTrue(np.allclose(errors, 0.0))


if __name__ == '__main__':
    unittest.main()