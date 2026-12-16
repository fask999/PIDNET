"""PIDNet-L for the KITTI mixed fine-tuning run C (initial LR 3e-4)."""
import hashlib

import torch
from torch.nn import functional as F

from .model_utils import segmenthead
from .pidnet import PIDNet


BEST_SHA256 = '7bc3926f3d9560c234193dfa64ca681119159d014be16217a4f917d3ea720bf7'


class FourPositionHead(segmenthead):
    """Predict four spatial positions per class on the stride-eight grid."""

    def forward(self, x):
        return F.pixel_shuffle(super().forward(x), 2)


def build_kitti_c():
    """Build the full checkpoint architecture, including both auxiliary heads."""
    model = PIDNet(m=3, n=4, num_classes=19, planes=64, ppm_planes=112,
                   head_planes=256, augment=True, context='denseaspp',
                   dense_rates=(1, 2, 3, 4))
    model.final_layer = FourPositionHead(256, 192, 19 * 4)
    return model


def load_kitti_c(path):
    """Verify the original C best.pt, then return an eval-mode CPU model."""
    with open(path, 'rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != BEST_SHA256:
            raise ValueError('Expected KITTI C best.pt with SHA256 ' + BEST_SHA256)
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    model = build_kitti_c()
    model.load_state_dict(state, strict=True)
    return model.eval()
