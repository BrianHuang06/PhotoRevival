"""Semantic edge cases in paired supervision, without model or CUDA loading."""
import unittest
import numpy as np
from scripts.data.finalize_sdxl_supervision_v2 import role_masks


class SupervisionV2(unittest.TestCase):
    def test_no_hit_gets_oracle_repair_but_not_automatic_repair(self):
        clean=np.zeros((8,8,3),np.uint8);inp=clean.copy();inp[4,4]=200
        alpha=np.zeros((8,8),bool);alpha[4,4]=True
        auto=np.zeros_like(alpha);auto[0,0]=True
        r=role_masks(inp,clean,auto,alpha,np.ones_like(alpha))
        self.assertEqual(int(r['repair'].sum()),0)
        self.assertEqual(int(r['full_coverage_repair'].sum()),1)
        self.assertEqual(int(r['protect'].sum()),1)
        self.assertFalse(r['protect'][4,4])

    def test_weak_alpha_and_excluded_pixels_neither_repair_nor_protect(self):
        clean=np.zeros((8,8,3),np.uint8);inp=clean.copy()
        inp[2,2]=2;inp[3,3]=200;inp[4,4]=200
        alpha=np.zeros((8,8),bool);alpha[2,2]=alpha[3,3]=alpha[4,4]=True
        trust=np.ones_like(alpha);trust[3,3]=False
        r=role_masks(inp,clean,np.ones_like(alpha),alpha,trust)
        for key in ('repair','protect','full_coverage_repair','full_coverage_protect'):
            self.assertFalse(r[key][2,2],key)
            self.assertFalse(r[key][3,3],key)
        self.assertTrue(r['repair'][4,4])

    def test_identity_has_only_protection(self):
        clean=np.ones((8,8,3),np.uint8)*128
        ones=np.ones((8,8),bool);zero=np.zeros_like(ones)
        r=role_masks(clean,clean,ones,zero,ones)
        self.assertEqual(int(r['protect'].sum()),64)
        self.assertFalse(r['repair'].any() or r['full_coverage_condition'].any())

    def test_changed_pixels_outside_alpha_fail(self):
        clean=np.zeros((8,8,3),np.uint8);inp=clean.copy();inp[2,2]=50
        mask=np.zeros((8,8),bool)
        with self.assertRaisesRegex(AssertionError,'outside synthesis'):
            role_masks(inp,clean,mask,mask,~mask)


if __name__=='__main__':
    unittest.main()
