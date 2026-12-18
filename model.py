"""Classical baseline (HOG + kNN) and a MobileNetV2 fine-tuned from ImageNet weights."""
import cv2
import numpy as np
import timm
import torch
from torch import nn

LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
URL = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth"
SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def centre(img, box=None):
    """Crop the ink and centre it in a 32 x 32 tile, so training and word reading see the same framing."""
    if box is not None:
        img = img[box[1]:box[3], box[0]:box[2]]
    ys, xs = np.nonzero(img > 40)
    if len(xs) == 0:
        return np.zeros((32, 32), np.uint8)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 26 / max(img.shape)
    im = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((32, 32), np.uint8)
    y, x = (32 - im.shape[0]) // 2, (32 - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def hog(img):
    """Gradient histograms on a 4 x 4 grid with 9 orientations, soft-assigned to neighbouring cells."""
    g = img.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    f = []
    for k in range(9):
        d = np.abs(ang - k)
        ch = cv2.GaussianBlur(mag * np.clip(1 - np.minimum(d, 9 - d), 0, 1), (0, 0), 2)
        f.append(ch[2::4, 2::4].ravel())
    f = np.concatenate(f)
    return np.sqrt(f / (f.sum() + 1e-6))


def knn(X, y, Q, k=5):
    d = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * Q @ X.T
    near = np.argpartition(d, k, 1)[:, :k]
    votes = np.zeros((len(Q), 28))
    for j in range(k):
        votes[np.arange(len(Q)), y[near[:, j]]] += 1 / (d[np.arange(len(Q)), near[:, j]] + 1e-6)
    return votes.argmax(1)


def build(pretrained=True):
    m = timm.create_model("mobilenetv2_100", pretrained=False, num_classes=28, in_chans=1, drop_rate=0.2)
    if pretrained:
        s = torch.hub.load_state_dict_from_url(URL, map_location="cpu")
        s = {k: v for k, v in s.items() if not k.startswith("classifier")}
        s["conv_stem.weight"] = s["conv_stem.weight"].sum(1, keepdim=True)  # grey input
        m.load_state_dict(s, strict=False)
    return m.to(DEVICE)


def batch(imgs):
    x = torch.from_numpy(np.stack(imgs)).float().div(255)[:, None].to(DEVICE)
    return (nn.functional.interpolate(x, size=SIZE, mode="bilinear", align_corners=False) - 0.2) / 0.35


def jitter(img, rng):
    """Small rotation, scale and shear. No flips: mirrored Arabic is a different letter."""
    a, s, k = rng.uniform(-12, 12), rng.uniform(0.85, 1.1), rng.uniform(-0.15, 0.15)
    M = cv2.getRotationMatrix2D((16, 16), a, s)
    M[0, 1] += k
    M[0, 2] += -16 * k + rng.uniform(-2, 2)
    M[1, 2] += rng.uniform(-2, 2)
    return cv2.warpAffine(img, M, (32, 32))


def train(X, y, epochs=8, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.02)
    steps = epochs * (len(X) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    yt = torch.from_numpy(y).long().to(DEVICE)
    for e in range(epochs):
        m.train()
        tot = 0
        for idx in np.array_split(rng.permutation(len(X))[: len(X) // 128 * 128], len(X) // 128):
            opt.zero_grad()
            l = loss(m(batch([jitter(X[i], rng) for i in idx])), yt[idx])
            l.backward()
            opt.step(); sched.step()
            tot += l.item()
        print(f"epoch {e + 1}/{epochs}  loss {tot / (len(X) // 128):.3f}", flush=True)
    return m.eval()


@torch.inference_mode()
def prob(m, imgs):
    return torch.cat([m(batch(imgs[i:i + 256])).softmax(1).cpu() for i in range(0, len(imgs), 256)]).numpy()


def save(m, path="letters.pt"):
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, path)


def load(path="letters.pt"):
    m = build(False)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(path, map_location="cpu", weights_only=True).items()})
    return m.eval()
