"""Модульные тесты прямой модели и классической идентификации."""

import unittest

import numpy as np
from scipy.linalg import expm

from vacflow.classical import Problem, fit
from vacflow.config import BASE
from vacflow.model import exact_solution, rk4, simulate, system_matrix


class ForwardModelTest(unittest.TestCase):
    def test_sylvester_matches_expm(self):
        B = system_matrix(2e-8, 0.5e-8)
        p0 = np.array([1.0, 0.1])
        t = np.array([0.0, 100.0, 1000.0, 4000.0])
        ours = exact_solution(B, p0, t)
        ref = np.array([expm(B * tk) @ p0 for tk in t])
        np.testing.assert_allclose(ours, ref, atol=1e-14)

    def test_rk4_fourth_order(self):
        B = system_matrix(1e-8, 1e-8)
        p0 = np.array([1.0, 0.1])
        exact = expm(B * 4000.0) @ p0
        e1 = np.abs(rk4(B, p0, 4000.0, 100)[1][-1] - exact).max()
        e2 = np.abs(rk4(B, p0, 4000.0, 200)[1][-1] - exact).max()
        self.assertAlmostEqual(np.log2(e1 / e2), 4.0, delta=0.15)

    def test_particle_balance_and_positivity(self):
        p = simulate(np.array([[0.5, -1.0], [-1.2, 1.09]]), method="rk4")
        self.assertTrue(np.all(p > 0))
        p_c0 = exact_solution(system_matrix(1e-8, 0.0), np.array([1.0, 0.1]), BASE.times)
        total = BASE.V1 * p_c0[:, 0] + BASE.V2 * p_c0[:, 1]
        np.testing.assert_allclose(total, total[0], rtol=1e-12)


class ClassicalTest(unittest.TestCase):
    def test_noise_free_recovery(self):
        truth = np.array([0.7, -0.9])
        data = simulate(truth)
        res = fit(Problem(data, sigma=0))
        np.testing.assert_allclose(res.theta, truth, atol=1e-7)

    def test_complex_step_jacobian(self):
        data = simulate(np.zeros(2))
        prob = Problem(data)
        theta = np.array([0.3, -0.2])
        _, J = prob.residual_and_jacobian(theta)
        h = 1e-6
        fd = np.stack([(prob.residual(theta + h * e) - prob.residual(theta - h * e)) / (2 * h)
                       for e in np.eye(2)], axis=1)
        np.testing.assert_allclose(J, fd, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
