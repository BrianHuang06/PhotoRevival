import unittest
import numpy as np
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import aggregate,metric,paired_comparison,real_crop


class RecipeEvaluationTests(unittest.TestCase):
    def test_source_macro_does_not_overweight_multiple_conditions(self):
        records=[dict(source='a',metrics={'normal_mae':10.,'damage_mse':None}) for _ in range(4)]
        records.append(dict(source='b',metrics={'normal_mae':20.,'damage_mse':9.}))
        source,means=aggregate(records)
        self.assertEqual(means['normal_mae'],15.)
        self.assertEqual(means['damage_mse'],9.)
        self.assertNotIn('damage_mse',source['a'])

    def test_error_region_ignores_unselected_pixels_and_empty_is_not_zero(self):
        a=np.zeros((8,8,3),np.uint8);b=a.copy();b[0,0]=12;b[7,7]=255
        m=np.zeros((8,8),bool);m[0,0]=True
        self.assertEqual(metric(a,b,m),12.)
        self.assertEqual(metric(a,b,m,2),144.)
        self.assertIsNone(metric(a,b,np.zeros_like(m)))

    def test_regression_crop_is_native_and_deterministic_from_mask(self):
        a=np.random.default_rng(7).integers(0,256,(700,900,3),dtype=np.uint8)
        m=np.zeros((700,900),bool);m[550:650,700:800]=True
        crop,support,coords=real_crop(a,m)
        x,y=coords['x'],coords['y']
        self.assertEqual(crop.shape,(512,512,3))
        np.testing.assert_array_equal(crop,a[y:y+512,x:x+512])
        self.assertEqual(int(support.sum()),10000)
        self.assertEqual(coords,real_crop(a,m)[2])


if __name__=='__main__':unittest.main()
