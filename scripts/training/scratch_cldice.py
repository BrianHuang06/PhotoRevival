"""Binary soft-clDice, with explicit partial-label handling for this experiment.

Method: Shit et al., CVPR2021, https://arxiv.org/abs/2003.07311.
Reference operations: https://github.com/jocpae/clDice/tree/master/cldice_loss/pytorch
The official loss currently uses10 skeleton iterations irrespective of iter_.
Here10 is an explicit, frozen argument. This is not the paper's exact full loss:
we retain the historical BCE/Dice and add0.2 times this foreground term.
"""
from __future__ import annotations
import cv2
import numpy as np
import torch
import torch.nn.functional as F

ITERATIONS = 10
COEFFICIENT = .2


def erode(x):
    vertical = -F.max_pool2d(-x, (3,1), stride=1, padding=(1,0))
    horizontal = -F.max_pool2d(-x, (1,3), stride=1, padding=(0,1))
    return torch.minimum(vertical, horizontal)


def opening(x):
    return F.max_pool2d(erode(x), 3, stride=1, padding=1)


def skeleton(x, iterations=ITERATIONS):
    x = x.float()
    value = F.relu(x - opening(x))
    for _ in range(iterations):
        x = erode(x)
        addition = F.relu(x - opening(x))
        value = value + F.relu(addition * (1 - value))
    return value


def skeleton_numpy(array, iterations=ITERATIONS):
    """Independent OpenCV implementation, also used for fixed target caching."""
    x = np.asarray(array, np.float32)
    cross = np.array([[0,1,0],[1,1,1],[0,1,0]], np.uint8)
    square = np.ones((3,3), np.uint8)
    def shrink(a): return cv2.erode(a,cross,borderType=cv2.BORDER_CONSTANT,borderValue=1)
    def opened(a): return cv2.dilate(shrink(a),square,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    result = np.maximum(x-opened(x),0)
    for _ in range(iterations):
        x = shrink(x); addition = np.maximum(x-opened(x),0)
        result = result + np.maximum(addition*(1-result),0)
    return result


def from_probability(probability, target, valid, target_skeleton=None):
    assert probability.ndim == 4 and probability.shape[:2] == (1,1)
    p, y, v = probability.float(), target.float(), valid.bool()
    if not (y[v] > 0).any():
        return p.sum()*0
    # Unknown predictions retain their values as fixed morphological context.
    # No ignored label is treated as background, or contributes directly to the
    # precision/sensitivity sums. Gradients at ignored logits are exactly zero.
    # Context values can affect neighbouring valid skeleton positions; this is
    # explicitly a partial-label adaptation, not a topology guarantee.
    context = torch.where(v,p,p.detach())
    predicted = skeleton(context)*v
    if target_skeleton is None:
        with torch.no_grad(): target_skeleton = skeleton(y)
    reference = target_skeleton.float()*v
    if not (reference > 0).any(): return p.sum()*0
    precision = ((predicted*y).sum()+1)/(predicted.sum()+1)
    sensitivity = ((reference*p).sum()+1)/(reference.sum()+1)
    return 1-2*precision*sensitivity/(precision+sensitivity)


def loss(logits,target,valid,target_skeleton=None):
    return from_probability(logits.float().sigmoid(),target,valid,target_skeleton)


def numeric_checks():
    checks={};rng=np.random.default_rng(2026102508)
    for kind in ("random","binary"):
        array=rng.random((47,53),dtype=np.float32)
        if kind=="binary":array=(array>.6).astype(np.float32)
        actual=skeleton(torch.from_numpy(array)[None,None]).numpy()[0,0]
        np.testing.assert_allclose(actual,skeleton_numpy(array),atol=2e-7,rtol=2e-6)
        checks[kind+"_independent_skeleton_match"]=True
    y=torch.zeros((1,1,64,64));y[:,:,32,8:25]=1;y[:,:,32,39:56]=1
    v=torch.ones_like(y,dtype=torch.bool)
    sk=skeleton(y)
    assert float(from_probability(y,y,v,sk))==0
    checks["perfect_broken_mask_zero_loss"]=True
    bridge=y.clone();bridge[:,:,32,25:39]=.7;bridge.requires_grad_(True)
    value=from_probability(bridge,y,v,sk);value.backward()
    assert value>0 and bridge.grad[:,:,32,25:39].sum()>0
    checks["false_bridge_penalized_with_correct_gradient"]=True
    missed=y.clone();missed[:,:,32,12:19]=.2;missed.requires_grad_(True)
    value=from_probability(missed,y,v,sk);value.backward()
    assert value>0 and missed.grad[:,:,32,12:19].sum()<0
    checks["missing_segment_correct_gradient"]=True
    v[:,:,29:36,20:28]=False;logits=torch.from_numpy(rng.normal(size=(1,1,64,64)).astype(np.float32)).requires_grad_(True)
    known=y*v;value=loss(logits,known,v);value.backward()
    assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad[~v])==0
    checks["ignored_logits_zero_direct_gradient"]=True
    z=torch.zeros_like(y,requires_grad=True);empty=loss(z,torch.zeros_like(y),v);empty.backward()
    assert float(empty)==0 and torch.count_nonzero(z.grad)==0
    checks["empty_control_zero_auxiliary_and_gradient"]=True
    # Equal to the published foreground formula when all labels are valid.
    probability=torch.from_numpy(rng.random((1,1,64,64),dtype=np.float32)).requires_grad_(True)
    ps=skeleton(probability);ts=skeleton(y)
    precision=((ps*y).sum()+1)/(ps.sum()+1);sensitivity=((ts*probability).sum()+1)/(ts.sum()+1)
    reference=1-2*precision*sensitivity/(precision+sensitivity)
    actual=from_probability(probability,y,torch.ones_like(y,dtype=torch.bool),ts)
    assert torch.equal(reference,actual)
    expected_gradient=torch.autograd.grad(reference,probability,retain_graph=True)[0]
    actual_gradient=torch.autograd.grad(actual,probability)[0]
    # where(valid, p, stop_gradient(p)) changes accumulation order only when all
    # labels are valid; allow FP32 rounding, not a different training gradient.
    torch.testing.assert_close(actual_gradient,expected_gradient,atol=1e-8,rtol=2e-6)
    checks["all_valid_reference_value_exact_gradient_close"]=True
    checks["reference_max_gradient_error"]=float((actual_gradient-expected_gradient).abs().max())
    # Cached binary targets match the tensor path; visible foreground is retained.
    assert np.array_equal(skeleton_numpy(y.numpy()[0,0]),ts.numpy()[0,0])
    checks["cached_target_exact"]=True
    return dict(status="passed",checks=checks,iterations=ITERATIONS,coefficient=COEFFICIENT)
