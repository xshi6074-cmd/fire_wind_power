"""Small known-value checks for losses, metrics, time brackets and vote behavior."""
import unittest
import numpy as np
import torch
from wind_forecast.grid import bracket, sample_physical
from wind_forecast.losses import strong_bce, wind_loss
from wind_forecast.metrics import score
from wind_forecast.model import StrongWindHead, direct_vote, probabilities72
from wind_forecast.training import fit_wind, vote_step


class ContractTests(unittest.TestCase):
    def test_wind_loss_and_empty_mask(self):
        p = torch.tensor([3., 6., 9., 99.], requires_grad=True)
        y = torch.tensor([5., 8., 8., 0.])
        mask = torch.tensor([True, True, True, False])
        loss = wind_loss(p, y, mask)
        self.assertAlmostEqual(loss.item(), 13/3, places=6)
        loss.backward()
        self.assertEqual(p.grad[-1].item(), 0)
        self.assertEqual(wind_loss(p, y, torch.zeros_like(mask)).item(), 0)

    def test_missing_never_counts_as_negative(self):
        s = score(np.array([8., 9., 0., 100.]), np.array([8., 7., 9., 0.]), np.array([1, 1, 1, 0], bool))
        self.assertEqual((s['n'], s['tp'], s['fp'], s['fn'], s['tn']), (3, 1, 1, 1, 0))
        self.assertEqual(s['recall'], .5)
        self.assertEqual(s['precision'], .5)

    def test_direct_vote_endpoints_and_bce(self):
        c = torch.tensor([1., 2.]); a = torch.tensor([5., 6.]); q = torch.tensor([0., 1.])
        torch.testing.assert_close(direct_vote(c, a, q), torch.tensor([1., 6.]))
        self.assertEqual(tuple(probabilities72(torch.zeros(2, 71)).shape), (2, 72))
        self.assertEqual(probabilities72(torch.zeros(1, 71))[0, 0].item(), 0)
        self.assertAlmostEqual(strong_bce(torch.zeros(2), torch.tensor([8., 7.]), torch.tensor([1, 1], dtype=torch.bool)).item(), np.log(2), places=6)
        with self.assertRaises(ValueError):
            direct_vote(c, a, torch.tensor([0., 1.1]))

    def test_forecast_time_and_endpoint_missing(self):
        lo, hi, w = bracket([6, 9], [6, 7.5, 9])
        np.testing.assert_array_equal(lo, [0, 0, 0]); np.testing.assert_array_equal(hi, [1, 1, 1])
        np.testing.assert_allclose(w, [0, .5, 1])
        with self.assertRaises(ValueError): bracket([6, 9], [5])
        surface = np.zeros((10, 6, 1, 1)); upper = np.zeros((10, 3, 3, 1, 1))
        surface[1, 0] = np.nan
        stats = {'surface': {'mean': [0]*6, 'std': [1]*6}, 'upper': {'mean': [[0]*3]*3, 'std': [[1]*3]*3}}
        s, u = sample_physical(surface, upper, np.arange(6, 36, 3), 6, stats)
        self.assertEqual((s.shape, u.shape), ((72, 12, 1, 1), (72, 6, 3, 1, 1)))
        self.assertEqual(s[0, 6, 0, 0], 1)

    def test_vote_step_keeps_frozen_experts_and_updates_q(self):
        class Expert(torch.nn.Module):
            def __init__(self, value):
                super().__init__(); self.value = torch.nn.Parameter(torch.tensor(value))
            def predict_speed(self, batch):
                return self.value.expand_as(batch['y'])
            def features(self, batch):
                return self.value.expand(*batch['y'].shape, 144)
        c, a, provider = Expert(2.), Expert(4.), Expert(1.)
        head = StrongWindHead(dropout=0)
        before = [p.detach().clone() for p in head.parameters()]
        opt = torch.optim.AdamW(head.parameters(), lr=.001)
        batch = {'y':torch.full((2,72), 8.), 'mask':torch.ones((2,72), dtype=torch.bool)}
        value = vote_step(c, a, provider, head, batch, batch, torch.zeros(2,71), opt)
        self.assertTrue(np.isfinite(value))
        self.assertTrue(any(not torch.equal(p, old) for p, old in zip(head.parameters(), before)))
        self.assertTrue(all(p.grad is None for mod in [c, a, provider] for p in mod.parameters()))

    def test_wind_fit_uses_valid_points_and_restores_best_epoch(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.value = torch.nn.Parameter(torch.tensor(1.))
            def predict_speed(self, batch, probability=None):
                return self.value.expand_as(batch['y'])
        model = Model(); opt = torch.optim.SGD(model.parameters(), lr=.1)
        batch = {'y':torch.tensor([[2.,99.]]), 'mask':torch.tensor([[True,False]])}
        result = fit_wind(model, [batch], [batch], opt, epochs=2, patience=2, clip=100)
        self.assertEqual(result['best_epoch'], 2)
        self.assertAlmostEqual(model.value.item(), 1.36, places=5)
        self.assertEqual(len(result['history']), 2)


if __name__ == '__main__':
    unittest.main()
