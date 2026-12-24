import torch.nn as nn

from . import resnet


SUPPORTED_MODELS = {
    "resnet18": resnet.resnet18,
    "resnet34": resnet.resnet34,
    "resnet50": resnet.resnet50,
    "resnet101": resnet.resnet101,
    "resnet152": resnet.resnet152,
}


def build_model(cfg):
    """Build the ImageNet source model used by the original experiments."""
    try:
        constructor = SUPPORTED_MODELS[cfg.MODEL.ARCH]
    except KeyError as exc:
        supported = ", ".join(sorted(SUPPORTED_MODELS))
        raise ValueError(f"Unsupported model {cfg.MODEL.ARCH!r}; choose from {supported}") from exc
    return constructor(pretrained=True, num_classes=cfg.CORRUPTION.NUM_CLASS)


def split_up_model(model: nn.Module, arch_name: str, dataset_name: str):
    """Return the feature encoder and classifier for supported ResNet models."""
    if dataset_name != "imagenet" or arch_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"split_up_model only supports ImageNet ResNets, got {dataset_name}/{arch_name}"
        )
    encoder = nn.Sequential(*list(model.children())[:-1], nn.Flatten())
    return encoder, model.fc
