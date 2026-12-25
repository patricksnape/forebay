"""DINOv2's batch as fast as torch and torchvision make it: the workers read with torchvision's JPEG reader and cut the
ten crops from uint8 tensors; the colour changes, blur, solarisation and normalisation run on the GPU over whole
batches, with the draws made per image as in upstream's transforms. The masks are upstream's."""
import itertools
import random

import reference
import torch
import torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def read_rgb(path):
    from torchvision.io import ImageReadMode, decode_jpeg, read_file

    return decode_jpeg(read_file(path), mode=ImageReadMode.RGB)


class Crops:
    """One image's crops as uint8 tensors."""

    def __init__(self):
        from torchvision.transforms import v2

        def crop(size, scale):
            return v2.Compose([v2.RandomResizedCrop(size, scale=scale, interpolation=v2.InterpolationMode.BICUBIC,
                                                    antialias=True), v2.RandomHorizontalFlip()])

        self.big, self.small = (crop(reference.GLOBAL, reference.GLOBAL_SCALE),
                                crop(reference.LOCAL, reference.LOCAL_SCALE))

    def __call__(self, x):
        x = x.permute(1, 2, 0).contiguous().permute(2, 0, 1)  # (torchvision's resize is fastest on this layout)
        return [self.big(x) for _ in range(2)], [self.small(x) for _ in range(reference.LOCALS)]


class Collate:
    """uint8 crops stacked view by view, and upstream's masks."""

    def __init__(self):
        self.masks = reference.mask_generator()

    def __call__(self, samples):
        big = torch.stack([s[0][0][i] for i in range(2) for s in samples])
        small = torch.stack([s[0][1][i] for i in range(reference.LOCALS) for s in samples])
        n, tokens = len(big), reference.GRID**2
        k = int(n * reference.MASK_P)
        edges = torch.linspace(*reference.MASK_RATIO, k + 1).tolist()
        masks = [self.masks(int(tokens * random.uniform(edges[i], edges[i + 1]))) for i in range(k)]
        masks += [self.masks(0) for _ in range(n - k)]
        random.shuffle(masks)
        return big, small, torch.stack([torch.from_numpy(m) for m in masks]).flatten(1)


def grey(x):
    return (0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


@torch.compile(dynamic=True)
def hue(x, f):
    """torchvision's adjust_hue on a batch, with HSV back to RGB in closed form."""
    r, g, b = x.unbind(1)
    v = x.amax(1)
    c = v - x.amin(1)
    d = torch.where(c == 0, 1.0, c)
    h = torch.where(v == r, (g - b) / d, torch.where(v == g, 2 + (b - r) / d, 4 + (r - g) / d))
    h = torch.where(c == 0, 0.0, h) + 6 * f.view(-1, 1, 1)
    k = [(n + h) % 6 for n in (5, 3, 1)]
    return torch.stack([v - c * torch.minimum(t, 4 - t).clamp(0, 1) for t in k], 1)


def jitter(x, order, factors):
    """torchvision's ColorJitter on a batch in [0, 1]: image i applies op `order[i, k]` k-th; ops: brightness,
    contrast, saturation, hue, with `factors[i, op]`. `order` and `factors` are on the CPU: no wait for the GPU."""
    def blend(x, y, f):
        return y.lerp(x, f).clamp_(0, 1)

    ops = (lambda x, f: (x * f).clamp_(0, 1), lambda x, f: blend(x, grey(x).mean((1, 2, 3), keepdim=True), f),
           lambda x, f: blend(x, grey(x), f), lambda x, f: hue(x, f.view(-1)))
    # The images sorted by their order of ops: each op then runs on slices, without gathering its images.
    at = sorted(range(len(x)), key=lambda i: order[i].tolist())
    back = torch.tensor(at).to(x.device, non_blocking=True)
    x, order, f = x[back], order[at], factors[at].to(x.device, non_blocking=True)
    for k in range(4):
        parts, a = [], 0
        for o, run in itertools.groupby(order[:, k].tolist()):
            b = a + len(list(run))
            parts.append(ops[o](x[a:b], f[a:b, o].view(-1, 1, 1, 1)))
            a = b
        x = torch.cat(parts)
    return torch.empty_like(x).index_copy_(0, back, x)


def blur(x, sigma, k=9):
    """torchvision's GaussianBlur on a batch, one sigma per image."""
    t = torch.linspace(-(k - 1) / 2, (k - 1) / 2, k, device=x.device)
    w = torch.exp(-0.5 * (t / sigma.view(-1, 1)) ** 2)
    w = (w / w.sum(1, keepdim=True)).repeat_interleave(x.shape[1], 0)
    n, c, h, wd = x.shape
    y = F.pad(x, [k // 2] * 4, mode="reflect").reshape(1, n * c, h + k - 1, wd + k - 1)
    y = F.conv2d(y, w.view(n * c, 1, 1, k), groups=n * c)
    return F.conv2d(y, w.view(n * c, 1, k, 1), groups=n * c).view(n, c, h, wd)


def solarize(x):
    return torch.where(x >= 128 / 255, 1 - x, x)


class Colours:
    """DINOv2's colour changes on the GPU. `p_blur` and `p_solarize`: one probability per image."""

    def __init__(self, device="cuda"):
        self.g = torch.Generator().manual_seed(random.getrandbits(32))
        self.device = device
        self.m, self.s = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    def __call__(self, x, p_blur, p_solarize):
        n = len(x)

        def u(lo=0.0, hi=1.0):
            return torch.empty(n).uniform_(lo, hi, generator=self.g)

        def chosen(p):
            return (u() < p).nonzero().flatten()

        x = x.to(self.device, non_blocking=True).float().div_(255)
        order = torch.rand(n, 4, generator=self.g).argsort(1)
        factors = torch.stack([u(0.6, 1.4), u(0.6, 1.4), u(0.8, 1.2), u(-0.1, 0.1)], 1)
        sigma = u(0.1, 2.0)
        for rows, op in ((chosen(0.8), lambda x, i: jitter(x, order[i], factors[i])),
                         (chosen(0.2), lambda x, i: grey(x).expand(-1, 3, -1, -1)),
                         (chosen(p_blur), lambda x, i: blur(x, sigma[i].to(x.device, non_blocking=True))),
                         (chosen(p_solarize), lambda x, i: solarize(x))):
            if len(rows):
                at = rows.to(self.device, non_blocking=True)
                x.index_copy_(0, at, op(x[at], rows))
        return x.sub_(self.m).div_(self.s)


def loader(folder, batch, workers, prefetch):
    """Yields (global crops, local crops, masks) on the GPU."""
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(folder, Crops(), loader=read_rgb)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, collate_fn=Collate(), prefetch_factor=prefetch)
    colours = Colours()
    first = torch.arange(2 * batch) < batch
    big_blur, big_solarize = torch.where(first, 0.0, 0.9), torch.where(first, 0.0, 0.2)
    while True:
        for big, small, masks in dl:
            yield colours(big, big_blur, big_solarize), colours(small, 0.5, 0.0), masks.cuda(non_blocking=True)
