import numpy as np
import GPR
import unittest


class Test(unittest.TestCase):
    def test_stop_before_first_iteration(self):
        # tol so loose that L-BFGS-B stops at the initial point: opt_callback never runs, so optimize() used to fail
        # with AttributeError: 'GP' object has no attribute 'current_best_ll'
        rng = np.random.default_rng(0)
        X = rng.standard_normal((30, 2))
        Y = np.sin(X[:, :1]) + 0.01 * rng.standard_normal((30, 1))
        k = GPR.kern.Matern52()
        gp = GPR.GP(X, Y, k, 1e-3)
        gp.optimize(messages=False, tol=1e10)
        self.assertEqual(int(gp.result.nit), 0)
        # the model state is the returned point, and refitting there reproduces its likelihood
        x = np.asarray(gp.unique_transformations_group.inv(gp.init_params.tolist()))
        np.testing.assert_allclose(gp.params, x, rtol=1e-12)
        ll = gp.ll
        gp.fit(grad=True)
        self.assertAlmostEqual(gp.ll, ll, places=10)


if __name__ == '__main__':
    unittest.main()
