"""Regression checks for the 16-feature threat model and PGD optimization."""
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autonomous_driving.device import resolve_device
from autonomous_driving.pgd import neighbour_bounds, pgd_attack
from autonomous_driving.train_student import evaluate_pgd, run_pgd_epoch


def observations(batch=4):
    x = torch.zeros(batch, 5, 5)
    x[:, :, 0] = 1
    x[:, 0, 1:] = torch.tensor([1.0, 0.5, 0.3, 0.0])
    return x.reshape(batch, 25)


class PerturbationTests(unittest.TestCase):
    def test_only_the_sixteen_neighbour_features_have_width(self):
        x = observations()
        lower, upper = neighbour_bounds(x, [0.01, 0.02, 0.03, 0.04])
        expected = [6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
        self.assertEqual(torch.where((upper - lower)[0] > 0)[0].tolist(), expected)
        torch.testing.assert_close(upper[0, 6:10], torch.tensor([0.01, 0.02, 0.03, 0.04]))
        torch.testing.assert_close(lower[:, :5], x[:, :5], rtol=0, atol=0)
        torch.testing.assert_close(upper[:, ::5], x[:, ::5], rtol=0, atol=0)

    def test_empty_slots_stay_fixed_and_continuous_bounds_are_clipped(self):
        x = observations()
        x[:, 10:15] = 0
        x[:, 6], x[:, 7] = 0.999, -0.999
        lower, upper = neighbour_bounds(x, [0.01] * 4)
        torch.testing.assert_close(lower[:, 10:15], x[:, 10:15], rtol=0, atol=0)
        torch.testing.assert_close(upper[:, 10:15], x[:, 10:15], rtol=0, atol=0)
        self.assertTrue((upper[:, 6] == 1).all())
        self.assertTrue((lower[:, 7] == -1).all())
        self.assertTrue((lower <= x).all() and (upper >= x).all())

    def test_zero_radius_and_disabled_features_are_exactly_fixed(self):
        x = observations()
        lower, upper = neighbour_bounds(x, [0, 0, 0, 0])
        torch.testing.assert_close(lower, x, rtol=0, atol=0)
        torch.testing.assert_close(upper, x, rtol=0, atol=0)
        lower, upper = neighbour_bounds(x, [0.1, 0, 0, 0])
        self.assertEqual(torch.where((upper - lower)[0] > 0)[0].tolist(), [6, 11, 16, 21])

    def test_bad_budgets_and_observations_are_rejected(self):
        for eps in ([0.1] * 3, [-1, 0, 0, 0], [float("nan"), 0, 0, 0]):
            with self.subTest(epsilon=eps), self.assertRaises(ValueError):
                neighbour_bounds(observations(), eps)
        x = observations()
        x[:, 6] = 2
        with self.assertRaises(ValueError):
            neighbour_bounds(x, [0.1] * 4)

    def test_export_uses_the_same_box_as_training(self):
        from autonomous_driving.export_verification import bounds

        x = observations(1)[0]
        x[15:20] = 0
        lo, hi = bounds(x.numpy(), [0.01] * 4)
        expected_lo, expected_hi = neighbour_bounds(x, [0.01] * 4)
        torch.testing.assert_close(torch.from_numpy(lo), expected_lo, rtol=0, atol=0)
        torch.testing.assert_close(torch.from_numpy(hi), expected_hi, rtol=0, atol=0)


class PGDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(1)
        self.model = nn.Linear(25, 2)
        with torch.no_grad():
            self.model.weight.zero_()
            self.model.bias.zero_()
            self.model.weight[0, 6] = 1
            self.model.weight[1, 6] = -1
        self.x = observations()
        self.x[:, 6] = 0.02
        self.y = torch.zeros(len(self.x), dtype=torch.long)
        self.attack = dict(epsilon=[0.1] * 4, step_size=[0.025] * 4, steps=8, restarts=2)

    def test_attack_crosses_a_known_boundary_and_respects_all_constraints(self):
        self.x[:, 10:15] = 0
        lower, upper = neighbour_bounds(self.x, self.attack["epsilon"])
        before = nn.functional.cross_entropy(self.model(self.x), self.y)
        adv = pgd_attack(self.model, self.x, self.y, **self.attack, random_start=False)
        self.assertTrue((self.model(adv).argmax(1) != self.y).all())
        self.assertGreater(nn.functional.cross_entropy(self.model(adv), self.y).item(), before.item())
        self.assertTrue((adv >= lower).all() and (adv <= upper).all())
        torch.testing.assert_close(adv[:, :5], self.x[:, :5], rtol=0, atol=0)
        torch.testing.assert_close(adv[:, ::5], self.x[:, ::5], rtol=0, atol=0)
        torch.testing.assert_close(adv[:, 10:15], self.x[:, 10:15], rtol=0, atol=0)
        self.assertFalse(adv.requires_grad)

    def test_attack_preserves_model_mode_and_existing_parameter_gradients(self):
        self.model.train()
        self.model(self.x).sum().backward()
        grads = [p.grad.clone() for p in self.model.parameters()]
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        with torch.no_grad():
            pgd_attack(self.model, self.x, self.y, **self.attack)
        self.assertTrue(self.model.training)
        for p, grad in zip(self.model.parameters(), grads):
            torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_clean_errors_are_retained_and_zero_radius_is_identity(self):
        self.y[0] = 1
        adv = pgd_attack(self.model, self.x, self.y, **self.attack)
        self.assertNotEqual(self.model(adv)[0].argmax().item(), self.y[0].item())
        attack = dict(self.attack, epsilon=[0] * 4)
        torch.testing.assert_close(pgd_attack(self.model, self.x, self.y, **attack), self.x, rtol=0, atol=0)

    def test_training_updates_weights_and_validation_preserves_them_and_rng(self):
        loader = DataLoader(TensorDataset(self.x, self.y, torch.zeros(len(self.x), 2)), batch_size=2)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        before = self.model.weight.detach().clone()
        metrics = run_pgd_epoch(self.model, loader, torch.device("cpu"), self.attack, optimizer)
        self.assertFalse(torch.equal(self.model.weight, before))
        self.assertEqual(set(metrics), {"loss", "clean_loss", "pgd_loss", "clean_accuracy", "pgd_accuracy"})
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        rng = torch.random.get_rng_state().clone()
        first = evaluate_pgd(self.model, loader, torch.device("cpu"), self.attack, seed=99)
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
        second = evaluate_pgd(self.model, loader, torch.device("cpu"), self.attack, seed=99)
        self.assertEqual(first, second)
        self.assertLessEqual(first["pgd_accuracy"], first["clean_accuracy"])
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_requested_cuda_has_a_clear_error_when_not_available(self):
        from unittest.mock import patch

        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "CUDA requested but unavailable"):
                resolve_device("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware is unavailable")
    def test_attack_and_training_on_cuda(self):
        device = resolve_device("cuda")
        self.model.to(device)
        x, y = self.x.to(device), self.y.to(device)
        adv = pgd_attack(self.model, x, y, **self.attack)
        lower, upper = neighbour_bounds(x, self.attack["epsilon"])
        self.assertEqual(adv.device.type, "cuda")
        self.assertTrue((adv >= lower).all() and (adv <= upper).all())
        torch.testing.assert_close(adv[:, :5], x[:, :5], rtol=0, atol=0)
        loader = DataLoader(TensorDataset(self.x, self.y, torch.zeros(len(self.x), 2)),
                            batch_size=2, pin_memory=True)
        before = self.model.weight.detach().clone()
        run_pgd_epoch(self.model, loader, device, self.attack,
                      torch.optim.AdamW(self.model.parameters(), lr=0.01))
        self.assertFalse(torch.equal(self.model.weight, before))


if __name__ == "__main__":
    unittest.main()
