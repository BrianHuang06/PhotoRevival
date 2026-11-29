import unittest
import numpy as np
from scripts.data.prepare_sdxl_1024_validation_v2_20261111 import synthesize

class BlendTests(unittest.TestCase):
    def test_expected_tones_without_uint8_overflow(self):
        clean=np.full((1024,1024,3),128,np.uint8);trust=np.ones((1024,1024),bool)
        for kind,value in [('bright_thin',229),('dark_thin',35),('white_loss',245)]:
            with self.subTest(kind=kind):
                out,a=synthesize(clean,trust,kind,42)
                self.assertTrue((a>0).any());self.assertTrue(np.all(out[a>0]==value))
                self.assertTrue(np.array_equal(out[a==0],clean[a==0]))
    def test_identity_and_excluded_regions_unchanged(self):
        clean=np.full((1024,1024,3),128,np.uint8);trust=np.ones((1024,1024),bool);trust[:512]=False
        out,a=synthesize(clean,trust,'identity',42)
        self.assertFalse(a.any());self.assertTrue(np.array_equal(out,clean))
        out,a=synthesize(clean,trust,'white_loss',42)
        self.assertFalse(a[:512].any());self.assertTrue(np.array_equal(out[:512],clean[:512]))

if __name__=='__main__':unittest.main()
