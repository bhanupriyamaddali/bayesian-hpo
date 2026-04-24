"""
Tests for Bayesian optimizer, ASHA scheduler, and study orchestration.
Uses synthetic benchmark functions with known optima.
"""

import math
import time

import numpy as np
import pytest

from optimizer.bayesian import (
    BayesianOptimizer,
    GaussianProcess,
    HyperparameterSpace,
    RBFKernel,
    expected_improvement,
)
from optimizer.study import Study, StudyConfig, compare_to_random_search
from scheduler.asha import ASHAScheduler


# ---------------------------------------------------------------------------
# Benchmark functions
# ---------------------------------------------------------------------------


def branin(params: dict, resource: float = 1.0) -> float:
    """
    Branin function — standard HPO benchmark with 3 global minima.
    Global minimum ≈ 0.397887 at (π, 2.275), (−π, 12.275), (9.42478, 2.475)
    """
    x1 = params["x1"]
    x2 = params["x2"]
    a, b = 1.0, 5.1 / (4 * math.pi**2)
    c, r = 5 / math.pi, 6.0
    s, t = 10.0, 1 / (8 * math.pi)
    return float(a * (x2 - b * x1**2 + c * x1 - r)**2 + s * (1 - t) * math.cos(x1) + s)


def noisy_quadratic(params: dict, resource: float = 1.0) -> float:
    """Quadratic with noise decreasing as resource increases."""
    x = params["x"]
    noise_std = 0.5 / math.sqrt(resource)
    noise = np.random.default_rng(int(abs(x * 100) + resource)).normal(0, noise_std)
    return float((x - 0.3)**2 + noise)


def multi_fidelity_obj(params: dict, resource: float = 1.0) -> float:
    """Objective where more resource = less noise = better estimate."""
    true_val = (params["lr"] - 0.01)**2 + (params["depth"] - 5)**2
    noise = np.random.default_rng(int(resource * 10)).normal(0, 1.0 / resource)
    return float(true_val + noise)


# ---------------------------------------------------------------------------
# RBF Kernel
# ---------------------------------------------------------------------------


class TestRBFKernel:
    def test_symmetric(self):
        k = RBFKernel(length_scale=1.0, output_scale=1.0)
        X = np.random.default_rng(0).normal(0, 1, (5, 2))
        K = k(X, X)
        np.testing.assert_array_almost_equal(K, K.T)

    def test_positive_definite(self):
        k = RBFKernel()
        X = np.linspace(0, 1, 10).reshape(-1, 1)
        K = k(X, X) + 1e-6 * np.eye(10)
        eigvals = np.linalg.eigvalsh(K)
        assert np.all(eigvals > 0)

    def test_diagonal_is_output_scale(self):
        k = RBFKernel(output_scale=2.5)
        X = np.array([[0.0], [1.0]])
        K = k(X, X)
        assert K[0, 0] == pytest.approx(2.5)

    def test_decays_with_distance(self):
        k = RBFKernel(length_scale=1.0, output_scale=1.0)
        X_near = np.array([[0.0], [0.1]])
        X_far = np.array([[0.0], [10.0]])
        K_near = k(X_near, X_near)
        K_far = k(X_far, X_far)
        assert K_near[0, 1] > K_far[0, 1]


# ---------------------------------------------------------------------------
# Gaussian Process
# ---------------------------------------------------------------------------


class TestGaussianProcess:
    def test_zero_uncertainty_at_training_points(self):
        gp = GaussianProcess(noise=1e-8)
        X = np.linspace(0, 1, 5).reshape(-1, 1)
        y = np.sin(X.flatten())
        gp.fit(X, y)
        mu, std = gp.predict(X)
        np.testing.assert_allclose(mu, y, atol=0.01)
        assert np.all(std < 0.1)

    def test_higher_uncertainty_far_from_data(self):
        gp = GaussianProcess(noise=1e-6)
        X_train = np.array([[0.0], [0.1], [0.2]])
        y_train = np.array([0.0, 0.1, 0.2])
        gp.fit(X_train, y_train)
        _, std_near = gp.predict(np.array([[0.15]]))
        _, std_far = gp.predict(np.array([[10.0]]))
        assert std_far[0] > std_near[0]

    def test_predict_shape(self):
        gp = GaussianProcess()
        X = np.random.default_rng(0).normal(0, 1, (10, 3))
        y = np.random.default_rng(0).normal(0, 1, 10)
        gp.fit(X, y)
        X_test = np.random.default_rng(1).normal(0, 1, (7, 3))
        mu, std = gp.predict(X_test)
        assert mu.shape == (7,)
        assert std.shape == (7,)


# ---------------------------------------------------------------------------
# Expected Improvement
# ---------------------------------------------------------------------------


class TestExpectedImprovement:
    def test_positive(self):
        mu = np.array([1.5, 0.5, 2.0])
        std = np.array([0.2, 0.3, 0.1])
        ei = expected_improvement(mu, std, y_best=1.0)
        assert np.all(ei >= 0)

    def test_larger_for_better_mean(self):
        std = np.array([0.3, 0.3])
        mu_good = np.array([2.0, 1.5])
        mu_bad = np.array([0.5, 0.5])
        ei_good = expected_improvement(mu_good, std, y_best=1.0)
        ei_bad = expected_improvement(mu_bad, std, y_best=1.0)
        assert ei_good[0] > ei_bad[0]

    def test_zero_when_std_zero(self):
        mu = np.array([0.5])
        std = np.array([0.0])
        ei = expected_improvement(mu, std, y_best=1.0)
        assert ei[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Search Space
# ---------------------------------------------------------------------------


class TestHyperparameterSpace:
    def test_random_samples_in_bounds(self):
        space = HyperparameterSpace()
        space.add_float("lr", 0.001, 0.1)
        space.add_int("depth", 2, 10)
        samples = space.sample_random(100, seed=0)
        assert np.all(samples[:, 0] >= 0.001)
        assert np.all(samples[:, 0] <= 0.1)
        assert np.all(samples[:, 1] >= 2)
        assert np.all(samples[:, 1] <= 10)

    def test_to_dict(self):
        space = HyperparameterSpace()
        space.add_float("lr", 0.001, 0.1)
        space.add_int("depth", 2, 10)
        x = np.array([0.05, 5.7])
        d = space.to_dict(x)
        assert d["lr"] == pytest.approx(0.05)
        assert d["depth"] == 6  # rounded int

    def test_dim(self):
        space = HyperparameterSpace()
        space.add_float("a", 0, 1)
        space.add_float("b", 0, 1)
        space.add_int("c", 1, 5)
        assert space.dim == 3


# ---------------------------------------------------------------------------
# Bayesian Optimizer
# ---------------------------------------------------------------------------


class TestBayesianOptimizer:
    def test_suggest_returns_trial(self):
        space = HyperparameterSpace()
        space.add_float("x", -5, 5)
        opt = BayesianOptimizer(space)
        trial = opt.suggest()
        assert "x" in trial.params
        assert -5 <= trial.params["x"] <= 5

    def test_best_trial_after_reports(self):
        space = HyperparameterSpace()
        space.add_float("x", 0, 1)
        opt = BayesianOptimizer(space, n_initial=3)
        for _ in range(5):
            t = opt.suggest()
            opt.report(t.trial_id, (t.params["x"] - 0.5)**2)
        best = opt.best_trial
        assert best is not None
        assert best.score <= 0.25  # should be near 0

    def test_finds_rough_optimum_branin(self):
        """BO should get close to the Branin optimum (~0.397) in 20 trials."""
        space = HyperparameterSpace()
        space.add_float("x1", -5, 10)
        space.add_float("x2", 0, 15)
        opt = BayesianOptimizer(space, n_initial=5)
        for _ in range(20):
            t = opt.suggest()
            score = branin(t.params)
            opt.report(t.trial_id, score)
        best = opt.best_trial
        # Should be within 5x of global min
        assert best.score < 2.0, f"Best={best.score:.4f}, expected < 2.0"

    def test_improvement_curve_monotone(self):
        space = HyperparameterSpace()
        space.add_float("x", 0, 1)
        opt = BayesianOptimizer(space, n_initial=3)
        for _ in range(8):
            t = opt.suggest()
            opt.report(t.trial_id, np.random.default_rng(t.trial_id).random())
        curve = opt.get_improvement_curve()
        # Must be non-increasing (minimization)
        for i in range(1, len(curve)):
            assert curve[i] <= curve[i - 1] + 1e-9


# ---------------------------------------------------------------------------
# ASHA Scheduler
# ---------------------------------------------------------------------------


class TestASHAScheduler:
    def test_rungs_computed(self):
        scheduler = ASHAScheduler(min_resource=1, max_resource=27, reduction_factor=3)
        assert len(scheduler._rungs) > 1
        assert scheduler._rungs[0] == pytest.approx(1.0)

    def test_bad_config_pruned(self):
        scheduler = ASHAScheduler(min_resource=1, max_resource=9, reduction_factor=3)
        # Add many bad configs and one good one
        good_id = scheduler.add_config({"lr": 0.01})
        bad_ids = [scheduler.add_config({"lr": 0.9}) for _ in range(5)]

        # Report all at rung 1: good gets low score, bad get high
        good_decision = scheduler.report(good_id, resource=1.0, score=0.1)
        bad_decisions = [
            scheduler.report(bid, resource=1.0, score=0.9 + i * 0.01)
            for i, bid in enumerate(bad_ids)
        ]
        # After enough reports at rung, bad ones should be pruned
        prune_count = sum(1 for d in bad_decisions if d == ASHAScheduler.PRUNE)
        assert prune_count >= 1

    def test_leaderboard_sorted(self):
        scheduler = ASHAScheduler(min_resource=1, max_resource=9, reduction_factor=3)
        for i in range(5):
            cid = scheduler.add_config({"param": i})
            scheduler.report(cid, resource=1.0, score=float(i))
        lb = scheduler.leaderboard()
        scores = [r["best_score"] for r in lb]
        assert scores == sorted(scores)

    def test_resource_efficiency(self):
        scheduler = ASHAScheduler(min_resource=1, max_resource=9, reduction_factor=3)
        for i in range(10):
            cid = scheduler.add_config({"x": i})
            scheduler.report(cid, resource=1.0, score=float(i))
        ratio = scheduler.resource_vs_full_training()
        assert 0 < ratio <= 1.0


# ---------------------------------------------------------------------------
# Full Study
# ---------------------------------------------------------------------------


class TestStudy:
    def test_sequential_study_runs(self):
        space = HyperparameterSpace()
        space.add_float("x", -2, 2)
        study = Study(
            space=space,
            objective=lambda p, r: (p["x"] - 0.5)**2,
            config=StudyConfig(n_trials=10, max_resource=3, min_resource=1),
        )
        result = study.run()
        assert result.best_score < 1.0
        assert len(result.all_trials) > 0

    def test_best_params_in_space(self):
        space = HyperparameterSpace()
        space.add_float("x", 0, 1)
        study = Study(
            space=space,
            objective=lambda p, r: abs(p["x"] - 0.7),
            config=StudyConfig(n_trials=15, max_resource=1, min_resource=1),
        )
        result = study.run()
        assert 0 <= result.best_params["x"] <= 1

    def test_parallel_study_runs(self):
        space = HyperparameterSpace()
        space.add_float("x", -1, 1)
        study = Study(
            space=space,
            objective=lambda p, r: p["x"]**2,
            config=StudyConfig(n_trials=8, n_jobs=2, max_resource=1, min_resource=1),
        )
        result = study.run(n_jobs=2)
        assert result.best_score < 0.5

    def test_summary_output(self):
        space = HyperparameterSpace()
        space.add_float("lr", 0.001, 0.1)
        study = Study(
            space=space,
            objective=lambda p, r: p["lr"],
            config=StudyConfig(n_trials=5, max_resource=1, min_resource=1),
        )
        result = study.run()
        summary = result.summary()
        assert "Best score" in summary
        assert "Trials run" in summary
