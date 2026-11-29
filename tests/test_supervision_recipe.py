import unittest
import torch
from photo_revival.training.supervision_lora_trainer import latent_role_weights,role_loss


class RoleLossTests(unittest.TestCase):
    def test_thin_roles_keep_fractional_area(self):
        r=torch.zeros(1,1,16,16);r[0,0,1,1]=1;p=torch.zeros_like(r);p[0,0,10,10]=1
        w=latent_role_weights(r,p,torch.ones_like(r),(2,2))
        self.assertAlmostEqual(float(w[0,0,0,0]),1/64)
        self.assertAlmostEqual(float(w[0,1,1,1]),1/64)

    def test_unknown_cell_excluded_and_gradient_only_supervised(self):
        r=torch.zeros(1,1,16,16);r[0,0,1,1]=1;p=torch.zeros_like(r);p[0,0,10,10]=1
        t=torch.ones_like(r);t[0,0,3,3]=0
        w=latent_role_weights(r,p,t,(2,2));self.assertEqual(float(w[0,0].sum()),0)
        pred=torch.ones(1,4,2,2,requires_grad=True)
        loss,_=role_loss(pred,torch.zeros_like(pred),w,torch.ones(1));loss.backward()
        self.assertEqual(float(pred.grad[0,:,0,0].sum()),0)
        self.assertGreater(float(pred.grad[0,:,1,1].sum()),0)

    def test_empty_and_untrusted_roles_fail(self):
        z=torch.zeros(1,1,8,8)
        with self.assertRaisesRegex(ValueError,'Empty'):
            role_loss(torch.ones(1,4,1,1),torch.zeros(1,4,1,1),torch.zeros(1,2,1,1),torch.ones(1))
        with self.assertRaisesRegex(ValueError,'outside'):
            latent_role_weights(torch.ones_like(z),z,z,(1,1))

    def test_roles_normalize_separately_and_fp32_loss(self):
        prediction=torch.tensor([[[[2.,3.],[0.,0.]]]],dtype=torch.bfloat16,requires_grad=True)
        w=torch.tensor([[[[.01,0],[0,0]],[[0,.5],[0,0]]]])
        loss,stats=role_loss(prediction,torch.zeros_like(prediction),w,torch.ones(1),protect_weight=2)
        self.assertEqual(loss.dtype,torch.float32);self.assertAlmostEqual(float(loss.detach()),22)
        self.assertAlmostEqual(stats['repair'],4);self.assertAlmostEqual(stats['protect'],9)


if __name__=='__main__':unittest.main()
