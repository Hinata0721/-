import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from interaction_budget_study import train, update_checkpoint


class BudgetStudyTest(unittest.TestCase):
    def test_checkpoints_only_use_validated_allowed_rounds(self):
        states = {}
        weight = torch.tensor([1.])
        for epoch,loss in enumerate((3.,2.,1.,1.5),start=1):
            weight.fill_(epoch)
            for tag,limit in (("short",2),("long",4)):
                update_checkpoint(states,tag,loss,epoch,{"weight":weight},epoch<=limit)
        self.assertEqual(states["short"][:2],(2.,2))
        self.assertEqual(states["long"][:2],(1.,3))
        self.assertEqual(states["short"][2]["weight"].item(),2.)
        self.assertEqual(states["long"][2]["weight"].item(),3.)

    def test_training_cli_core_produces_normalized_120_class_predictions(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            rng = np.random.default_rng(23)
            for n,v in dict(x=rng.normal(size=(48,6,5)).astype(np.float32),
                            ids=rng.integers(0,10,size=(48,6)),
                            y=rng.integers(0,120,size=48),train=np.arange(0,24),
                            valid=np.arange(24,36),scored=np.arange(36,48)).items():
                np.save(p/f"{n}.npy",v)
            torch.set_num_threads(1)
            train(p,p,seed=71,epochs=3,short=2)
            report=json.loads((p/"seed_71.json").read_text())
            self.assertEqual(report["epochs_run"],3)
            self.assertLessEqual(report["best"]["short"]["epoch"],2)
            self.assertLessEqual(report["best"]["long"]["nll"],report["best"]["short"]["nll"])
            with np.load(p/"seed_71.npz") as npz:
                for k in ("short","long"):
                    self.assertEqual(npz[k].shape,(12,120))
                    np.testing.assert_allclose(npz[k].sum(1),1.,rtol=1e-6)


if __name__=="__main__":
    unittest.main()
