"""Dense grasp-success maps from the wrist camera (fully convolutional, rotation by input rotation).

The same idea as "Learning Synergies between Pushing and Grasping" (Zeng et al., IROS 2018) and
the Transporter / FC-GQ-CNN family: instead of scoring a few hand-picked grasp candidates, one
network pass scores *every pixel* of the wrist image as a grasp point, and the image is rotated
to N_ROT angles so the network only ever has to judge "jaws closing left-right". The best
(pixel, angle) is the grasp. Training is self-supervised: only the pixel and angle the robot
actually tried gets a loss, with the label the gripper servo gave (load high = held).

Image convention: H x W = 120 x 160 RGB (the 320 x 240 wrist render, 2x2 averaged).
Angle k means the jaws close along image angle alpha_k = k * pi / N_ROT (u right, v down).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ROT = 16
H, W = 120, 160
PAD = 100            # padded square so nothing is cut off when rotating (diag of 120x160 = 200)


def conv_bn(cin, cout, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=dil, dilation=dil, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c, dil=1):
        super().__init__()
        self.a = conv_bn(c, c, dil=dil)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=dil, dilation=dil, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class GraspFCN(nn.Module):
    """Small fully convolutional net: 200x200 rotated image -> 200x200 grasp-success logits.

    Receptive field ~90 px (about 10 cm on the mat), enough to see both jaw contacts of a 5.5 cm
    opening and the object's extent along the jaws.
    """

    def __init__(self, width=32):
        super().__init__()
        c = width
        self.enc = nn.Sequential(
            conv_bn(5, c, 2),            # rgb + 2 coordinate channels (lets it learn the jaw shadow / parallax)
            Res(c),
            conv_bn(c, 2 * c, 2),        # 1/4
            Res(2 * c), Res(2 * c, dil=2), Res(2 * c, dil=4),
        )
        self.head = nn.Sequential(conv_bn(2 * c, c), nn.Conv2d(c, 1, 1))

    def forward(self, x):
        y = self.head(self.enc(x))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def _rot_grid(angles, size, device):
    """Sampling grids that rotate a size x size image by `angles` (rad, counter-clockwise on screen)."""
    c, s = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros(len(angles), 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1] = c, -s
    theta[:, 1, 0], theta[:, 1, 1] = s, c
    return F.affine_grid(theta, (len(angles), 1, size, size), align_corners=False)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 H x W x 3 -> 1 x 5 x S x S float, padded to the square, with coordinate channels."""
    x = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.25
    S = H + 2 * ((PAD * 2 - H) // 2)
    py, px = (S - H) // 2, (S - W) // 2
    out = torch.zeros(5, S, S)
    out[:3, py:py + H, px:px + W] = x
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    out[3, py:py + H, px:px + W] = xx
    out[4, py:py + H, px:px + W] = yy
    return out[None]


class GraspPredictor:
    def __init__(self, width=32, lr=1e-3, device="cpu", seed=0, total_steps=None, lr_min=1e-4):
        torch.manual_seed(seed)
        self.net = GraspFCN(width).to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
        self.lr, self.lr_min, self.total_steps = lr, lr_min, total_steps
        self.device = device
        self.S = H + 2 * ((PAD * 2 - H) // 2)
        self.py, self.px = (self.S - H) // 2, (self.S - W) // 2
        self.angles = torch.arange(N_ROT, dtype=torch.float32) * math.pi / N_ROT
        self.steps = 0

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, img: np.ndarray) -> np.ndarray:
        """Grasp-success probability for every angle and pixel: N_ROT x H x W."""
        self.net.eval()
        x = to_tensor(img).to(self.device).expand(N_ROT, -1, -1, -1)
        # rotate the image by -alpha_k so angle k's closing direction becomes horizontal
        # grid theta=R(a) shows input point q at R(-a) q: direction alpha_k ends up horizontal
        g = _rot_grid(self.angles, self.S, self.device)
        xr = F.grid_sample(x, g, align_corners=False)
        y = self.net(xr)
        gb = _rot_grid(-self.angles, self.S, self.device)             # rotate the map back
        y = F.grid_sample(y, gb, align_corners=False, padding_mode="border")
        p = torch.sigmoid(y[:, 0, self.py:self.py + H, self.px:self.px + W])
        return p.cpu().numpy()

    # ------------------------------------------------------------------ training
    def _logits_at(self, imgs, ks, uv, train_aug=True):
        """Logit of the tried grasp for each sample (only that pixel and angle get a loss)."""
        x = torch.cat([to_tensor(i) for i in imgs]).to(self.device)
        ang = self.angles[ks].to(self.device)
        n = len(imgs)
        uv = np.array(uv, float)
        if train_aug:
            # small shifts: the same grasp a few pixels away in the picture (camera repeatability)
            sh = np.random.randint(-4, 5, size=(n, 2))
            x = torch.stack([torch.roll(x[j], (int(sh[j, 1]), int(sh[j, 0])), (1, 2)) for j in range(n)])
            uv = uv + sh
            # the gripper is close to symmetric: the same grasp rotated by pi is (almost) the same grasp
            flip = torch.rand(n) < 0.5
            ang = ang + flip.float().to(self.device) * math.pi
            x = x.clone()
            x[:, :3] *= (1 + 0.15 * torch.randn(n, 1, 1, 1, device=self.device))   # brightness
            x[:, :3] += 0.15 * torch.randn(n, 3, 1, 1, device=self.device)         # colour cast
        g = _rot_grid(ang, self.S, self.device)
        xr = F.grid_sample(x, g, align_corners=False)
        y = self.net(xr)[:, 0]                                             # n x S x S
        # where the tried pixel lands in the rotated image
        u = torch.as_tensor(uv[:, 0], dtype=torch.float32) + self.px
        v = torch.as_tensor(uv[:, 1], dtype=torch.float32) + self.py
        cx = (u + 0.5) / self.S * 2 - 1
        cy = (v + 0.5) / self.S * 2 - 1
        c, s = torch.cos(ang).cpu(), torch.sin(ang).cpu()
        # grid theta=R(a): output p samples input R(a) p, so the input point q appears at R(-a) q
        rx = c * cx + s * cy
        ry = -s * cx + c * cy
        grid = torch.stack([rx, ry], -1).view(n, 1, 1, 2).to(self.device)
        return F.grid_sample(y[:, None], grid, align_corners=False)[:, 0, 0, 0]

    def train_step(self, imgs, ks, uv, labels, weights=None):
        self.net.train()
        logit = self._logits_at(imgs, np.asarray(ks), np.asarray(uv, float))
        y = torch.as_tensor(labels, dtype=torch.float32, device=self.device)
        w = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        loss = F.binary_cross_entropy_with_logits(logit, y, weight=w)
        if self.total_steps:                     # cosine learning-rate decay: calm, stable late training
            f = min(self.steps / self.total_steps, 1.0)
            for g in self.opt.param_groups:
                g["lr"] = self.lr_min + 0.5 * (self.lr - self.lr_min) * (1 + math.cos(math.pi * f))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        return float(loss.detach())

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "opt": self.opt.state_dict(), "steps": self.steps}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["net"])
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
        self.steps = ck.get("steps", 0)
