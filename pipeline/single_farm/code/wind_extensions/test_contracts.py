import unittest
import numpy as np
import torch
from .core import rollout, masked_mse, Correction
from .data import validate, split_check
from .diagnostics import five_point
from .prepare import weather
import tempfile
from pathlib import Path


class Contracts(unittest.TestCase):
    def test_finite_large_gradients_are_clipped_not_rejected(self):
        from .core import stable_clip_grad_norm_
        p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.tensor([3e23,4e23])
        self.assertFalse(torch.isfinite(p.grad.norm()))
        norm=stable_clip_grad_norm_([p],1.)
        self.assertTrue(torch.isfinite(norm))
        self.assertTrue(torch.allclose(p.grad,torch.tensor([.6,.8]),atol=1e-6))

    def test_actual_nonfinite_gradients_remain_rejected(self):
        from .core import stable_clip_grad_norm_
        for bad in [float('inf'),float('nan')]:
            p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.tensor([1.,bad])
            with self.assertRaises(RuntimeError):stable_clip_grad_norm_([p],1.)

    def test_normal_clipping_agrees_with_existing_rule(self):
        from .core import stable_clip_grad_norm_
        p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.tensor([3.,4.])
        q=torch.nn.Parameter(torch.zeros(2));q.grad=p.grad.clone()
        stable_clip_grad_norm_([p],1.)
        torch.nn.utils.clip_grad_norm_([q],1.,error_if_nonfinite=True)
        self.assertTrue(torch.allclose(p.grad,q.grad,atol=1e-7))
    def test_report_window_without_short_horizon_labels_is_preserved(self):
        from .data import STEP
        mask=np.ones((2,6),dtype=bool);mask[0]=False
        labels=np.zeros((2,6));labels[0]=np.nan
        d=dict(label=labels,hist=np.zeros((2,432)),base=np.zeros((2,6)),
               restore=np.zeros((2,6)),mask=mask,features=np.zeros((2,6,12)),
               farm=np.array(['f','f']),turbine=np.array(['t','t']),origin_ns=np.array([100*STEP,200*STEP]),
               init_ns=np.array([0,0]),base_fit_end_ns=np.array([0,0]))
        self.assertEqual(len(validate(d)['label']),2)
        self.assertEqual(validate(d)['mask'].sum(),6)
    def test_chunk_backward_matches_truncated_reference(self):
        from .run import recursive_backward
        class Step(torch.nn.Module):
            def __init__(self):
                super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.9))
            def forward(self,x):
                return x[:,-1]*self.scale
        m=Step();ref=Step()
        b=dict(hist=torch.ones(2,12),label=torch.zeros(2,6),restore=torch.ones(2,6),mask=torch.ones(2,6,dtype=torch.bool))
        recursive_backward(m,b,{'detach_every':2})
        p=rollout(ref,b['hist'],6,detach_every=2)
        p.square().mean().backward()
        self.assertTrue(torch.allclose(m.scale.grad,ref.scale.grad,atol=1e-6))
    def test_rollout_uses_own_output_and_fixed_history(self):
        seen = []
        def step(x):
            seen.append(x.detach().clone())
            return x[:, -1] + 1
        x = torch.tensor([[0., 1., 2.]])
        self.assertEqual(rollout(step, x, 4).tolist(), [[3., 4., 5., 6.]])
        self.assertEqual(seen[-1].tolist(), [[3., 4., 5.]])

    def test_last_step_gradient_through_feedback(self):
        scale = torch.tensor(2., requires_grad=True)
        p = rollout(lambda x: x[:, -1]*scale, torch.ones(1, 3), 3)
        p[:, -1].sum().backward()
        self.assertAlmostEqual(scale.grad.item(), 12.)

    def test_mask_excludes_nan_but_rejects_bad_prediction(self):
        self.assertEqual(masked_mse(torch.tensor([[2., 8.]]),
                         torch.tensor([[1., float('nan')]]), torch.tensor([[True, False]])).item(), 1.)
        with self.assertRaises(ValueError):
            masked_mse(torch.tensor([[float('nan')]]), torch.ones(1,1), torch.ones(1,1,dtype=torch.bool))

    def test_five_point_counts_gain_and_harm(self):
        y = np.array([[1., 1., 3., 1., 1.]])
        b = np.ones_like(y)
        p = np.array([[1., 1., 2., 1., 1.]])
        r = five_point(y,b,p,np.ones_like(y,dtype=bool),1.)
        self.assertEqual(r['peak']['n'], 1)
        self.assertAlmostEqual(r['peak']['gain_mse'], .6)
        self.assertEqual(r['valley']['n'], 0)
        self.assertEqual(five_point(y,b,b,np.ones_like(y,dtype=bool),1.)['peak']['gain_mse'], 0.)

    def test_information_ablation_and_reload(self):
        torch.manual_seed(2)
        model=Correction('direct','center',False,8)
        h=torch.randn(2,12); b=torch.randn(2,6); f=torch.randn(2,6,12)
        a=model(h,b,f)
        f[:,:,1:]=100
        self.assertTrue(torch.equal(a,model(h,b,f)))
        clone=Correction('direct','center',False,8)
        clone.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(a,clone(h,b,f)))

    def test_temporal_split_purge(self):
        def d(o):
            return {'origin_ns':np.array([o],dtype=np.int64),'label':np.zeros((1,6))}
        with self.assertRaises(ValueError):
            split_check(d(0),d(10*60*10**9),d(10**15))

    def test_unavailable_weather_and_lookahead_baseline_rejected(self):
        from .data import STEP
        d=dict(label=np.zeros((1,6)),hist=np.zeros((1,432)),base=np.zeros((1,6)),
               restore=np.zeros((1,6)),mask=np.ones((1,6),dtype=bool),features=np.zeros((1,6,12)),
               farm=np.array(['f']),turbine=np.array(['t']),origin_ns=np.array([100*STEP]),
               init_ns=np.array([99*STEP]),base_fit_end_ns=np.array([0]))
        with self.assertRaisesRegex(ValueError,'NWP unavailable'):
            validate(d)
        d['init_ns']=np.array([0]);d['base_fit_end_ns']=np.array([101*STEP])
        with self.assertRaisesRegex(ValueError,'baseline fit'):
            validate(d)

    def test_native_grid_and_upstream_sign(self):
        from .data import STEP
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'grid.npz'
            # Eastward wind increases eastward: upstream-minus-downstream < 0.
            u=np.broadcast_to(np.arange(9)+5.,(3,8,9,9)).copy()
            np.savez(path,wind_u_80m=u,wind_v_80m=np.zeros_like(u),temperature_80m=u*0+280,
                     pressure_80m=u*0+100000,latitudes=np.arange(9),longitudes=np.arange(9),
                     init_time='1970-01-01T00:00:00')
            f,g=weather(path,0,42*STEP,6)
            self.assertEqual(g.shape,(6,6,9,9))
            self.assertTrue((f[:,5]<0).all())
            self.assertTrue((f[:,6]>0).all())
            self.assertTrue(np.array_equal(f[0],f[-1]))
            with self.assertRaisesRegex(ValueError,'init differs'):
                weather(path,STEP,42*STEP,6)

    def test_raw_grid_is_real_information_only_when_enabled(self):
        model=Correction('direct','grid',False,8,True)
        with torch.no_grad():
            model.output.weight.fill_(.2)
        h=torch.zeros(1,12);b=torch.ones(1,6);f=torch.zeros(1,6,12)
        a=model(h,b,f,grid=torch.zeros(1,6,6,9,9))
        z=model(h,b,f,grid=torch.ones(1,6,6,9,9))
        self.assertFalse(torch.allclose(a,z))

    def test_center_field_control_ignores_neighbors(self):
        model=Correction('direct','grid',False,8,True,True)
        with torch.no_grad():
            model.output.weight.fill_(.2)
        h=torch.zeros(1,12);b=torch.ones(1,6);f=torch.zeros(1,6,12)
        g=torch.zeros(1,6,6,9,9)
        a=model(h,b,f,grid=g)
        g[:,:,:4,0,0]=100
        self.assertTrue(torch.equal(a,model(h,b,f,grid=g)))

    def test_long_rollouts_and_inference_cannot_read_labels(self):
        from .run import predict
        class Step(torch.nn.Module):
            def forward(self,x):
                return x[:,-1]+.1
        for horizon in [6,24,144]:
            b={'hist':torch.zeros(2,12),'label':torch.randn(2,horizon),
               'restore':torch.ones(2,horizon)}
            a=predict(Step(),b,{'arm':'direct_recursive'})
            b['label'].fill_(float('nan'))
            self.assertTrue(torch.equal(a,predict(Step(),b,{'arm':'direct_recursive'})))
            self.assertAlmostEqual(a[0,-1].item(),1+horizon*.1,places=4)


if __name__ == '__main__':
    unittest.main()
