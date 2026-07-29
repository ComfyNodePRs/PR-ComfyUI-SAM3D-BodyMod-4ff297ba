import sys
import unittest
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from shape_fit import (  # noqa: E402
    _body_type_target,
    body_type_profile,
    exaggerate_profile,
)


class FakeRig:
    def __init__(self, base_shape, identity_basis):
        self.base_shape = base_shape
        self.identity_basis = identity_basis


class FakeHead:
    def __init__(self, rig):
        self.mhr = rig


class FakeInner:
    def __init__(self, rig):
        self.head_pose = FakeHead(rig)


class BodyTypeTests(unittest.TestCase):
    def test_recognition_exaggeration_scales_shape_and_proportions(self):
        profile = {
            "shape_params": np.ones(45, dtype=np.float32),
            "scale_params": np.full(28, 2.0, dtype=np.float32),
        }
        out = exaggerate_profile(profile, 1.5)
        np.testing.assert_allclose(out["shape_params"], 1.5)
        np.testing.assert_allclose(out["scale_params"], 3.0)
        np.testing.assert_allclose(profile["shape_params"], 1.0)

    def test_maximize_detected_amplifies_all_coefficients(self):
        profile = {
            "shape_params": np.ones(45, dtype=np.float32),
            "scale_params": np.full(28, 2.0, dtype=np.float32),
        }
        out = body_type_profile(object(), profile, "maximize_detected", 1.0)
        np.testing.assert_allclose(out["shape_params"], 2.0)
        np.testing.assert_allclose(out["scale_params"], 4.0)

    def test_semantic_preset_is_projected_into_identity_basis(self):
        base = torch.tensor([
            [-15.0, 40.0, 0.0], [15.0, 40.0, 0.0],
            [-18.0, 80.0, 4.0], [18.0, 80.0, 4.0],
            [-8.0, 120.0, 2.0], [8.0, 120.0, 2.0],
            [-10.0, 160.0, 3.0], [10.0, 160.0, 3.0],
        ])
        target = _body_type_target(base, "endomorph")
        basis = torch.zeros(45, *base.shape)
        basis[0] = target
        profile = {
            "shape_params": np.zeros(45, dtype=np.float32),
            "scale_params": np.zeros(28, dtype=np.float32),
        }
        out = body_type_profile(FakeInner(FakeRig(base, basis)), profile, "endomorph", 1.0)
        self.assertGreater(abs(float(out["shape_params"][0])), 0.1)
        np.testing.assert_allclose(out["shape_params"][1:], 0.0, atol=1e-5)
        np.testing.assert_allclose(out["scale_params"], 0.0)


if __name__ == "__main__":
    unittest.main()
