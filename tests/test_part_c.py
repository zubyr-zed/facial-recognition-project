import unittest
import numpy as np
from src.evaluation.part_c import verify, nearest, calibrate, open_metrics, protocol


class EvaluationTests(unittest.TestCase):
    def test_distances_and_sign(self):
        a = np.eye(2)
        s, same, other, _, _ = verify(a, a.copy(), 0.)
        np.testing.assert_allclose(same, [0, 0])
        np.testing.assert_allclose(other, [np.sqrt(2)]*2)
        self.assertEqual((s["auc"], s["accuracy"]), (1., 1.))
        self.assertEqual((s["tp"], s["tn"]), (2, 2))

    def test_equality_is_accepted(self):
        a = np.array([[0.], [1.]])
        s = verify(a, a, 1.)[0]
        self.assertEqual((s["far"], s["frr"]), (1., 0.))

    def test_unknown_and_misidentification(self):
        i, d = nearest(np.array([[0.], [1.]]), np.array([[.1], [.2], [3.]]))
        m = open_metrics(i, d, 2, .3)
        self.assertEqual(m["correct_accepted"], .5)
        self.assertEqual(m["wrong_accepted"], .5)
        self.assertEqual(m["unknown_rejected"], 1.)

    def test_validation_threshold(self):
        t = calibrate(np.array([0,1,0,1]), np.array([.2,.4,.8,1.]), 2)
        self.assertAlmostEqual(t, .6)

    def test_repeatability_and_disjoint_images(self):
        people = {str(i): [str(i)+"a", str(i)+"b"] for i in range(252)}
        m = {"people": people, "splits": {"test": list(people)}}
        a, b = protocol(m, "test")
        self.assertEqual((a,b), protocol(m, "test"))
        self.assertEqual(len(set(a+b)), 504)
        for x,y in zip(a,b):
            self.assertEqual(x[:-1],y[:-1])

    def test_nearest_tie(self):
        i, d = nearest(np.array([[-1.], [1.]]), np.array([[0.]]))
        self.assertEqual(i.tolist(), [0])
        self.assertEqual(d.tolist(), [1.])
