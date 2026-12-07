"""SAM ViT-B with a convolutional skip decoder for binary nuclear segmentation.

Inputs: float RGB BCHW tensors normalised with ImageNet mean/std. This implements
the manuscript architecture; its historical use requires separate provenance.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from .legacy_model import ConvEncoder, SegmentationNet  # historical imports

SAM_ARCHITECTURE = "sam_vit_b"
LEGACY_ARCHITECTURE = "legacy_conv"
FEATURE_LAYERS = (3, 6, 9, 12)  # one-based ViT block numbers


def _make_sam_vit_b_encoder():
    try:
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise ImportError('Install SAM dependencies with pip install -e ".[sam]"') from exc
    return sam_model_registry["vit_b"](checkpoint=None).image_encoder


def resize_and_pad(x, image_size):
    """Resize the longest edge, preserving aspect ratio; pad right and bottom."""
    h, w = x.shape[-2:]
    if min(h, w) <= 0:
        raise ValueError("Input images must have positive dimensions")
    scale = image_size / max(h, w)
    rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
    x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False,
                      antialias=True)
    return F.pad(x, (0, image_size-rw, 0, image_size-rh)), (rh, rw)


class SAMViTBEncoder(nn.Module):
    """Official 12-block SAM ViT-B, exposing blocks 3, 6, 9 and 12."""
    def __init__(self, pretrained_checkpoint=None, gradient_checkpointing=False):
        super().__init__()
        self.image_encoder = _make_sam_vit_b_encoder()
        self.image_size = self.image_encoder.img_size
        self.gradient_checkpointing = gradient_checkpointing
        if pretrained_checkpoint is not None:
            state = torch.load(pretrained_checkpoint, map_location="cpu", weights_only=True)
            enc = {k[len("image_encoder."):]: v for k, v in state.items()
                   if k.startswith("image_encoder.")}
            if not enc:
                raise ValueError("Expected an original SAM ViT-B checkpoint with image_encoder.* tensors")
            self.image_encoder.load_state_dict(enc, strict=True)

    def forward(self, x):
        enc = self.image_encoder
        x = enc.patch_embed(x)
        if enc.pos_embed is not None:
            x = x + enc.pos_embed
        features = []
        for layer, block in enumerate(enc.blocks, 1):
            if self.gradient_checkpointing and self.training and x.requires_grad:
                x = recompute(block, x, use_reentrant=False)
            else:
                x = block(x)
            if layer in FEATURE_LAYERS:
                f = x.permute(0, 3, 1, 2)
                features.append(enc.neck(f) if layer == 12 else f)
        return features


def _conv(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.ReLU(inplace=True))


class MultiScaleDecoder(nn.Module):
    """Reassemble equal-grid ViT taps into spatial scales 1/4 through 1/32.

    Additive skips and convolutions fuse these scales before upsampling to full
    resolution. A final convolution produces logits, without applying sigmoid.
    """
    def __init__(self, channels=64, num_classes=1):
        super().__init__()
        if channels < 8 or channels % 4:
            raise ValueError("decoder_channels must be a multiple of four and at least eight")
        self.projections = nn.ModuleList(nn.Conv2d(c, channels, 1)
                                         for c in (768, 768, 768, 256))
        self.fusions = nn.ModuleList(_conv(channels, channels) for _ in range(3))
        self.half_resolution = _conv(channels, channels // 2)
        self.full_resolution = _conv(channels // 2, channels // 4)
        self.classifier = nn.Conv2d(channels // 4, num_classes, 1)

    def forward(self, features, output_size):
        if len(features) != 4:
            raise ValueError("The decoder requires all four ViT feature taps")
        h, w = features[0].shape[-2:]
        sizes = [(h*4, w*4), (h*2, w*2), (h, w), (max(1,h//2), max(1,w//2))]
        pyramid = [F.interpolate(proj(f), size=size, mode="bilinear", align_corners=False)
                   for proj, f, size in zip(self.projections, features, sizes)]
        x = pyramid[-1]
        for block, skip in zip(self.fusions, reversed(pyramid[:-1])):
            x = block(F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                    align_corners=False) + skip)
        half = tuple(max(1, s//2) for s in output_size)
        x = self.half_resolution(F.interpolate(x, size=half, mode="bilinear", align_corners=False))
        x = self.full_resolution(F.interpolate(x, size=output_size, mode="bilinear", align_corners=False))
        return self.classifier(x)


class SAMViTBSegmentationNet(nn.Module):
    def __init__(self, pretrained_checkpoint=None, decoder_channels=64,
                 num_classes=1, gradient_checkpointing=False):
        super().__init__()
        self.encoder = SAMViTBEncoder(pretrained_checkpoint, gradient_checkpointing)
        self.decoder = MultiScaleDecoder(decoder_channels, num_classes)
        self.model_config = {"decoder_channels": decoder_channels, "num_classes": num_classes}
        self.set_encoder_trainable(False)

    def set_encoder_trainable(self, trainable):
        for p in self.encoder.parameters():
            p.requires_grad_(trainable)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
            raise ValueError("Expected normalised float RGB input with shape B,3,H,W")
        original = x.shape[-2:]
        x, (rh, rw) = resize_and_pad(x, self.encoder.image_size)
        logits = self.decoder(self.encoder(x), x.shape[-2:])[..., :rh, :rw]
        return F.interpolate(logits, size=original, mode="bilinear", align_corners=False)


def build_model(num_classes=1, architecture=SAM_ARCHITECTURE,
                pretrained_checkpoint=None, decoder_channels=64,
                gradient_checkpointing=False):
    """Build an explicitly named architecture; default to genuine SAM ViT-B."""
    if architecture == SAM_ARCHITECTURE:
        return SAMViTBSegmentationNet(pretrained_checkpoint, decoder_channels,
                                     num_classes, gradient_checkpointing)
    if architecture == LEGACY_ARCHITECTURE:
        if pretrained_checkpoint is not None:
            raise ValueError("A SAM checkpoint cannot initialise the legacy convolutional model")
        return SegmentationNet(ConvEncoder(256), num_classes)
    raise ValueError(f"Unknown architecture: {architecture}")


def load_trained_model(weights, architecture=SAM_ARCHITECTURE, device="cpu"):
    """Load compatible tensors strictly; never disguise convolutional weights as SAM."""
    payload = torch.load(Path(weights), map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    is_legacy = "encoder.conv.0.weight" in state
    detected = LEGACY_ARCHITECTURE if is_legacy else SAM_ARCHITECTURE
    declared = payload.get("architecture", detected)
    if declared != detected or architecture != detected:
        raise ValueError(
            f"Checkpoint architecture is {detected!r}; requested {architecture!r}. "
            "Convolutional checkpoints cannot be converted into SAM ViT-B weights. "
            "Use --architecture legacy_conv for the original network, or provide a trained SAM checkpoint."
        )
    if not is_legacy and "encoder.image_encoder.blocks.0.attn.qkv.weight" not in state:
        raise ValueError("Checkpoint does not contain the SAM ViT-B image encoder")
    config = payload.get("model_config", {})
    model = build_model(architecture=architecture, **config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
