"""Single-image inference using the KITTI C validation preprocessing."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from models.kitti_c import load_kitti_c


def prepare_image(bgr):
    """Normalize in RGB order and zero-pad the bottom and right in feature space."""
    h, w = bgr.shape[:2]
    if h > 384 or w > 1280:
        raise ValueError('KITTI C expects images up to 1280 wide and 384 high')
    rgb = bgr.astype(np.float32)[:, :, ::-1] / 255.0
    rgb -= [0.485, 0.456, 0.406]
    rgb /= [0.229, 0.224, 0.225]
    padded = np.pad(rgb.transpose(2, 0, 1), ((0, 0), (0, 384 - h), (0, 1280 - w)))
    return torch.from_numpy(padded[None])


@torch.no_grad()
def predict(model, bgr):
    h, w = bgr.shape[:2]
    x = prepare_image(bgr).to(next(model.parameters()).device)
    scores = model(x)[1]  # P auxiliary, main segmentation, D boundary
    full = F.interpolate(scores, size=x.shape[-2:], mode='bilinear', align_corners=True)
    return full[0, :, :h, :w].argmax(0).byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path, help='New PNG file containing train IDs 0-18')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png' or args.output.exists():
        parser.error('Choose a new .png path for the mask')
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        parser.error('Cannot read image: ' + str(args.image))
    model = load_kitti_c(args.weights).to(args.device)
    ok, png = cv2.imencode('.png', predict(model, image))
    if not ok:
        raise RuntimeError('Could not encode the prediction')
    with args.output.open('xb') as stream:
        stream.write(png.tobytes())


if __name__ == '__main__':
    main()
