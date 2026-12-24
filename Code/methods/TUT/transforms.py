import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as functional
from torchvision.transforms import ColorJitter


class GaussianNoise(torch.nn.Module):
    def __init__(self, mean=0.0, std=1.0):
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, image):
        return image + torch.randn_like(image) * self.std + self.mean


class Clip(torch.nn.Module):
    def __init__(self, minimum=0.0, maximum=1.0):
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum

    def forward(self, image):
        return torch.clip(image, self.minimum, self.maximum)


class ColorJitterPro(ColorJitter):
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, gamma=0):
        super().__init__(brightness, contrast, saturation, hue)
        self.gamma = self._check_input(gamma, "gamma")

    def forward(self, image):
        for operation in torch.randperm(5):
            if operation == 0 and self.brightness is not None:
                factor = torch.empty(1).uniform_(*self.brightness).item()
                image = functional.adjust_brightness(image, factor)
            elif operation == 1 and self.contrast is not None:
                factor = torch.empty(1).uniform_(*self.contrast).item()
                image = functional.adjust_contrast(image, factor)
            elif operation == 2 and self.saturation is not None:
                factor = torch.empty(1).uniform_(*self.saturation).item()
                image = functional.adjust_saturation(image, factor)
            elif operation == 3 and self.hue is not None:
                factor = torch.empty(1).uniform_(*self.hue).item()
                image = functional.adjust_hue(image, factor)
            elif operation == 4 and self.gamma is not None:
                factor = torch.empty(1).uniform_(*self.gamma).item()
                image = functional.adjust_gamma(image.clamp(1e-8, 1.0), factor)
        return image


def get_tta_transforms(cfg, gaussian_std=0.005, soft=False, padding_mode="edge", cotta_augs=True):
    image_size = cfg.INPUT.SIZE[0]
    pipeline = [
        Clip(),
        ColorJitterPro(
            brightness=[0.8, 1.2] if soft else [0.6, 1.4],
            contrast=[0.85, 1.15] if soft else [0.7, 1.3],
            saturation=[0.75, 1.25] if soft else [0.5, 1.5],
            hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
            gamma=[0.85, 1.15] if soft else [0.7, 1.3],
        ),
        transforms.Pad(image_size // 2, padding_mode=padding_mode),
        transforms.RandomAffine(
            degrees=[-8, 8] if soft else [-15, 15],
            translate=(1 / 16, 1 / 16),
            scale=(0.95, 1.05) if soft else (0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        ),
    ]
    if cotta_augs:
        pipeline.append(
            transforms.GaussianBlur(5, sigma=[0.001, 0.25] if soft else [0.001, 0.5])
        )
    pipeline.extend(
        [
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            GaussianNoise(0.0, gaussian_std),
            Clip(),
        ]
    )
    return transforms.Compose(pipeline)
