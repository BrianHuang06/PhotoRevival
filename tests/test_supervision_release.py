"""Checks prevent unknown reference pixels and no-hit samples becoming supervision."""
import unittest
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import tempfile
import json
import hashlib
from scripts.data.prepare_sdxl_supervision_20261110 import regions
from photo_revival.training.method_lock import check_method_lock


class SupervisionRegions(unittest.TestCase):
    def test_disjoint_regions_and_unknown_exclusion(self):
        auto=np.array([[1,1,1],[0,1,0]],dtype=bool)
        damage=np.array([[1,0,1],[1,0,0]],dtype=bool)
        trusted=np.array([[1,1,0],[1,0,1]],dtype=bool)
        repair,protect,unknown=regions(auto,damage,trusted)
        self.assertEqual(int(repair.sum()),1)
        self.assertEqual(int(protect.sum()),1)
        self.assertFalse(np.any(repair & protect))
        self.assertFalse(np.any((repair|protect) & unknown))

    def test_missed_damage_does_not_become_repair_or_protection(self):
        auto=np.array([[1,0]],dtype=bool)
        damage=np.array([[0,1]],dtype=bool)
        repair,protect,_=regions(auto,damage,np.ones_like(auto))
        self.assertFalse(repair.any())
        self.assertEqual(protect.tolist(),[[True,False]])

    def test_unreviewed_target_has_no_trusted_supervision(self):
        m=np.ones((4,4),dtype=bool)
        repair,protect,_=regions(m,m,np.zeros_like(m))
        self.assertFalse(repair.any() or protect.any())

    def test_method_lock_rejects_substituted_base_and_modified_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'configs').mkdir()
            checkpoint=root/'detector.pt';checkpoint.write_bytes(b'frozen detector')
            detector=root/'detector.json';detector.write_text(json.dumps({'threshold':.1,'checkpoint':str(checkpoint)}))
            base=root/'base';base.mkdir();asset=base/'model.json';asset.write_bytes(b'original SDXL')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            audit=root/'audit.json';audit.write_text(json.dumps({'base_file_audit':{str(asset):{'historical':digest(asset)}}}))
            lock={'base_model':str(base),'detector_config':'detector.json','detector_config_sha256':digest(detector),
                'detector_threshold':.1,'detector_checkpoint_sha256':digest(checkpoint),'base_audit_reference':'audit.json'}
            (root/'configs/research_method_lock.json').write_text(json.dumps(lock))
            self.assertEqual(check_method_lock(SimpleNamespace(base_model=str(base)),root=root)['base_files_verified'],1)
            with self.assertRaisesRegex(ValueError,'base model differs'):
                check_method_lock(SimpleNamespace(base_model=str(root/'another')),root=root)
            checkpoint.write_bytes(b'changed detector')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'):
                check_method_lock(SimpleNamespace(base_model=str(base)),root=root)


if __name__=='__main__': unittest.main()
