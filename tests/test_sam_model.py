"""Architecture, gradient, checkpoint and training-split regression checks."""
import csv
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segment_anything")
from segment_anything.modeling import ImageEncoderViT
from smc_pipeline import model as models
from smc_pipeline import train


@pytest.fixture
def compact_vit(monkeypatch):
    # Keep actual ViT-B width, depth and heads; reduce only the spatial grid so
    # CPU tests do not allocate full 1024px global-attention activations.
    def encoder():
        return ImageEncoderViT(img_size=64, patch_size=16, embed_dim=768,
                               depth=12, num_heads=12, out_chans=256,
                               use_rel_pos=True, window_size=2,
                               global_attn_indexes=(2, 5, 8, 11))
    monkeypatch.setattr(models, "_make_sam_vit_b_encoder", encoder)
    torch.set_num_threads(2)
    yield
    gc.collect()


def test_default_is_real_sam_vit_b_on_meta_device():
    with torch.device("meta"):
        model = models.build_model()
    encoder = model.encoder.image_encoder
    assert len(encoder.blocks) == 12
    assert encoder.patch_embed.proj.weight.shape == (768, 3, 16, 16)
    assert encoder.blocks[0].attn.num_heads == 12
    assert model.encoder.image_size == 1024
    assert sum(p.numel() for p in model.encoder.parameters()) > 85_000_000
    assert sum(p.numel() for p in model.decoder.parameters()) < 1_000_000
    assert all(not p.requires_grad for p in model.encoder.parameters())


def test_feature_taps_full_resolution_and_freeze_unfreeze(compact_vit):
    model = models.build_model(decoder_channels=8, gradient_checkpointing=True)
    x = torch.randn(1, 3, 48, 64)
    canvas, _ = models.resize_and_pad(x, 64)
    with torch.no_grad():
        taps = model.encoder(canvas)
    assert [f.shape[1] for f in taps] == [768, 768, 768, 256]
    assert len(taps) == 4
    output = model(x)
    assert output.shape == (1, 1, 48, 64)
    output.square().mean().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.weight.grad is not None for p in model.decoder.projections)
    model.zero_grad(set_to_none=True)
    model.set_encoder_trainable(True)
    model(x).square().mean().backward()
    assert model.encoder.image_encoder.blocks[0].attn.qkv.weight.grad is not None
    assert model.encoder.image_encoder.blocks[-1].attn.qkv.weight.grad is not None


def test_legacy_weights_are_rejected_as_sam_and_load_explicitly(tmp_path):
    old = models.build_model(architecture="legacy_conv").eval()
    path = tmp_path/"legacy.pth"
    torch.save(old.state_dict(), path)
    with pytest.raises(ValueError, match="cannot be converted"):
        models.load_trained_model(path)
    loaded = models.load_trained_model(path, architecture="legacy_conv")
    x = torch.randn(1, 3, 33, 49)
    with torch.no_grad():
        assert torch.equal(old(x), loaded(x))


def test_new_checkpoint_round_trip_and_architecture_metadata(tmp_path, compact_vit):
    model = models.build_model(decoder_channels=8).eval()
    path = tmp_path/"sam.pth"
    payload = {"architecture": "sam_vit_b", "model_config": model.model_config,
               "state_dict": model.state_dict()}
    torch.save(payload, path)
    loaded = models.load_trained_model(path)
    x = torch.randn(1, 3, 40, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    payload["architecture"] = "legacy_conv"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Checkpoint architecture"):
        models.load_trained_model(path)


def make_manifest(tmp_path):
    rows = []
    for index, split in enumerate(["train", "validation", "test"]):
        image = np.full((12, 16, 3), 40+index*30, np.uint8)
        mask = np.zeros((12, 16), np.uint8)
        mask[3:8, 4:9] = 255
        imagepath, maskpath = tmp_path/f"{split}.png", tmp_path/f"{split}_mask.png"
        cv2.imwrite(str(imagepath), image); cv2.imwrite(str(maskpath), mask)
        rows.append({"image":imagepath.name, "mask":maskpath.name, "split":split})
    manifest = tmp_path/"split.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "mask", "split"])
        writer.writeheader(); writer.writerows(rows)
    return manifest


def test_manifest_rejects_cross_split_image_leakage(tmp_path):
    manifest = make_manifest(tmp_path)
    records = train.read_manifest(manifest, expected_test_images=1)
    assert [r["split"] for r in records] == ["train", "validation", "test"]
    (tmp_path/"test.png").write_bytes((tmp_path/"train.png").read_bytes())
    with pytest.raises(ValueError, match="across splits"):
        train.read_manifest(manifest, expected_test_images=1)


def test_augmentation_preserves_masks_and_ignores_padding(tmp_path):
    manifest = make_manifest(tmp_path)
    records = train.read_manifest(manifest, expected_test_images=1)
    config = {"noise_probability":1, "noise_alpha_min":0.3, "noise_alpha_max":0.7}
    plain = train.SegmentationDataset(records[:1], 32, config, augment=False)[0]
    noisy = train.SegmentationDataset(records[:1], 32, config, augment=True)[0]
    assert torch.equal(plain[1], noisy[1])
    assert torch.equal(plain[2], noisy[2])
    assert plain[2].sum() == 24*32
    assert plain[2][:,24:,:].sum() == 0


def test_two_stage_training_and_serialised_run_metadata(tmp_path, monkeypatch):
    class TinyNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Conv2d(3, 4, 1)
            self.encoder.image_size = 16
            self.decoder = torch.nn.Conv2d(4, 1, 1)
            self.model_config = {"decoder_channels":8, "num_classes":1}
        def set_encoder_trainable(self, enabled):
            for p in self.encoder.parameters(): p.requires_grad_(enabled)
        def forward(self, x): return self.decoder(self.encoder(x))
    monkeypatch.setattr(train, "build_model", lambda **kwargs: TinyNetwork())
    manifest = make_manifest(tmp_path)
    config = json.loads((Path(__file__).parents[1]/"configs/sam_vit_b.json").read_text())
    config.update(frozen_epochs=1, unfrozen_epochs=1, batch_size=1, num_workers=0,
                  decoder_channels=8, expected_test_images=1)
    cfg = tmp_path/"config.json"; cfg.write_text(json.dumps(config))
    weights = tmp_path/"foundation.pth"; weights.write_bytes(b"test fixture only")
    result = train.train_model(manifest, weights, tmp_path/"run", cfg, "cpu")
    checkpoint = torch.load(result, map_location="cpu", weights_only=True)
    assert checkpoint["architecture"] == "sam_vit_b"
    assert checkpoint["metadata"]["pretrained_sam_sha256"] == train.file_hash(weights)
    with (tmp_path/"run/loss.csv").open() as stream:
        losses = list(csv.DictReader(stream))
    assert [r["encoder_frozen"] for r in losses] == ["True", "False"]
    assert len(checkpoint["metadata"]["records"]) == 3
    with pytest.raises(FileExistsError):
        train.train_model(manifest, weights, tmp_path/"run", cfg, "cpu")
