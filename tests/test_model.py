"""Model checks use random tensors and temporary checkpoints only."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
    AVAILABLE = hasattr(torch, 'nn')
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Install the ml extra for model tests')
class ModelTests(unittest.TestCase):
    def test_forward_backward_and_checkpoint(self):
        from oct_choroid.model import UNet, CombinedLoss
        from oct_choroid.inference import load_models, predict, normalize
        self.assertEqual(normalize(np.zeros((8, 8), dtype=np.uint8)).dtype, np.dtype('float32'))
        torch.set_num_threads(2)
        model = UNet()
        prediction = model(torch.randn(2, 1, 32, 48))
        self.assertEqual(tuple(prediction.shape), (2, 3, 32, 48))
        loss = CombinedLoss()(prediction, torch.zeros_like(prediction))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'random.pth'
            torch.save(model.state_dict(), path)
            models = load_models([path], 'cpu')
            curves = predict(models, np.zeros((64, 96), dtype=np.uint8), 'cpu')
        self.assertEqual(curves.shape, (3, 96))
        self.assertTrue(np.isfinite(curves).all())
        self.assertTrue(np.all(curves[0] + 4 <= curves[1] + 1e-5))
        self.assertTrue(np.all(curves[1] + 4 <= curves[2] + 1e-5))
        self.assertTrue(np.all((curves >= 0) & (curves <= 63)))

    def test_training_dataset_and_optimizer(self):
        import json
        from oct_choroid.training import OCTDataset
        from oct_choroid.imaging import write_image
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'scan.png'
            label = Path(tmp) / 'scan.json'
            write_image(image, np.zeros((64, 96), dtype=np.uint8))
            label.write_text(json.dumps(dict(imageWidth=96, imageHeight=64, shapes=[dict(label=str(i+1), points=[[0,y], [95,y]]) for i,y in enumerate([10,20,40])])), encoding='utf-8')
            tensor, masks = OCTDataset([(image, label)], augment=True)[0]
        self.assertEqual(tuple(tensor.shape), (1, 512, 768))
        self.assertEqual(tuple(masks.shape), (3, 512, 768))
        self.assertTrue(torch.isfinite(masks).all())


if __name__ == '__main__':
    unittest.main()
