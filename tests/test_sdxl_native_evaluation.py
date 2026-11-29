"""CPU checks for full-image native-tile writeback and damage/protection metrics."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
from evaluate_sdxl_r8_full_20261109 import tiles,metric


class NativeEvaluationTests(unittest.TestCase):
    def test_identity_reconstruction_and_once_only_coverage_at_seams_and_edges(self):
        rng=np.random.default_rng(42)
        for h,w in ((256,400),(512,512),(941,732),(1,1)):
            image=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            mask=np.zeros((h,w),np.uint8)
            mask[::7,::11]=255;mask[-1,-1]=255
            if h>384 and w>384:mask[382:387,382:387]=255
            output=image.copy();coverage=np.zeros((h,w),int)
            for y,x,rh,rw,tile,support in tiles(image,mask):
                self.assertEqual(tile.shape,(512,512,3))
                self.assertEqual(support.shape,(512,512))
                selected=mask[y:y+rh,x:x+rw]>0
                output[y:y+rh,x:x+rw][selected]=tile[64:64+rh,64:64+rw][selected]
                coverage[y:y+rh,x:x+rw][selected]+=1
            np.testing.assert_array_equal(output,image)
            np.testing.assert_array_equal(coverage,(mask>0).astype(int))

    def test_metrics_do_not_count_unchanged_outside_mask_as_inside_protection(self):
        target=np.zeros((8,8,3),np.uint8);output=target.copy()
        normal=np.zeros((8,8),bool);normal[0,0]=True
        damage=np.zeros_like(normal);damage[1,1]=True
        output[0,0]=20;output[1,1]=25
        self.assertEqual(metric(output,target,normal),20)
        self.assertEqual(metric(output,target,damage,2),625)
        self.assertIsNone(metric(output,target,np.zeros_like(normal)))


if __name__=='__main__':
    unittest.main()
