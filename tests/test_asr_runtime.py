"""Run in the ASR image to exercise its long-recording clustering branch."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("funasr"), "requires the ASR runtime")
class AsrRuntimeTest(unittest.TestCase):
    def test_long_recording_clustering_accepts_funasr_float32_tensors(self):
        import numpy as np
        import torch
        from funasr.models.campplus.cluster_backend import ClusterBackend

        rng = np.random.default_rng(42)
        centers = rng.normal(size=(3, 192))
        embeddings = np.vstack([
            center + rng.normal(scale=0.05, size=(700, 192))
            for center in centers
        ]).astype(np.float32)
        # FunASR switches from spectral clustering to UMAP at 2048 embeddings.
        labels = ClusterBackend()(torch.from_numpy(embeddings))

        self.assertEqual(labels.shape, (2100,))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))
        self.assertTrue(np.any(labels >= 0))


if __name__ == "__main__":
    unittest.main()
