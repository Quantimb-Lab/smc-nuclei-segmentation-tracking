"""Reproducible two-stage SAM ViT-B training from explicit image/mask splits.

Masks are supplied pseudo-labels for training/validation and manual masks for
the held-out test split. Test records are checked and recorded, never optimised
on or used for checkpoint selection. No paper performance values are assumed.
"""
import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import SAM_ARCHITECTURE, build_model, resize_and_pad
from .segment import IMAGENET_MEAN, IMAGENET_STD


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path, expected_test_images=30):
    """Resolve paths relative to the CSV, reject duplicate paths/content/splits."""
    path = Path(path).resolve()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "mask", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest must have image,mask,split columns")
        rows = list(reader)
    seen_images, content_splits = set(), {}
    records = []
    for row in rows:
        split = row["split"].strip()
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split!r}")
        record = {"split": split}
        for key in ("image", "mask"):
            value = row[key].strip()
            if not value:
                raise ValueError(f"Missing {key} path")
            target = (path.parent / value).resolve()
            if not target.is_file():
                raise FileNotFoundError(target)
            record[key] = str(target)
        if record["image"] in seen_images:
            raise ValueError(f"Duplicate image in manifest: {record['image']}")
        seen_images.add(record["image"])
        digest = file_hash(record["image"])
        if digest in content_splits and content_splits[digest] != split:
            raise ValueError("Identical image bytes occur across splits")
        content_splits[digest] = split
        record["image_sha256"] = digest
        record["mask_sha256"] = file_hash(record["mask"])
        records.append(record)
    counts = {s: sum(r["split"] == s for r in records)
              for s in ("train", "validation", "test")}
    if not counts["train"] or not counts["validation"]:
        raise ValueError("Non-empty train and validation splits are required")
    if counts["test"] != expected_test_images:
        raise ValueError(f"Expected {expected_test_images} held-out test images, found {counts['test']}")
    return records


def add_artifact_noise(rgb, alpha):
    """Image-only translucent ellipses/lines; target masks stay unchanged."""
    overlay = rgb.copy()
    h, w = rgb.shape[:2]
    for _ in range(random.randint(1, 4)):
        colour = tuple(random.randint(0, 255) for _ in range(3))
        centre = (random.randrange(w), random.randrange(h))
        axes = (random.randint(1, max(1, w//25)), random.randint(1, max(1, h//25)))
        cv2.ellipse(overlay, centre, axes, random.randrange(180), 0, 360, colour, -1)
    if random.random() < 0.5:
        cv2.line(overlay, (random.randrange(w), random.randrange(h)),
                 (random.randrange(w), random.randrange(h)), (0, 0, 0), 2)
    return cv2.addWeighted(overlay, alpha, rgb, 1-alpha, 0)


class SegmentationDataset(Dataset):
    def __init__(self, records, image_size, config, augment=False):
        self.records, self.image_size = records, image_size
        self.config, self.augment = config, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.imread(record["image"], cv2.IMREAD_COLOR)
        mask = cv2.imread(record["mask"], cv2.IMREAD_UNCHANGED)
        if image is None or mask is None or mask.ndim != 2:
            raise ValueError("Images must be readable RGB/grayscale and masks must be single-channel")
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask size mismatch: {record['image']}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.augment and random.random() < self.config["noise_probability"]:
            rgb = add_artifact_noise(rgb, random.uniform(self.config["noise_alpha_min"],
                                                        self.config["noise_alpha_max"]))
        normalised = (rgb.astype(np.float32)/255.0-IMAGENET_MEAN)/IMAGENET_STD
        x = torch.from_numpy(normalised.transpose(2, 0, 1)).unsqueeze(0)
        x, (rh, rw) = resize_and_pad(x, self.image_size)
        target = torch.from_numpy((mask > 0).astype(np.float32))[None, None]
        target = F.interpolate(target, size=(rh, rw), mode="nearest")
        valid = F.pad(torch.ones_like(target), (0,self.image_size-rw,0,self.image_size-rh))
        target = F.pad(target, (0,self.image_size-rw,0,self.image_size-rh))
        return x[0], target[0], valid[0]


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def validate_config(config):
    for key in ("frozen_epochs", "unfrozen_epochs", "batch_size", "num_workers",
                "expected_test_images", "seed"):
        if not isinstance(config[key], int) or config[key] < 0:
            raise ValueError(f"Invalid nonnegative integer: {key}")
    if not config["batch_size"] or config["frozen_epochs"]+config["unfrozen_epochs"] == 0:
        raise ValueError("Batch size and total training epochs must be positive")
    if not 0 <= config["noise_probability"] <= 1:
        raise ValueError("Invalid augmentation probability")
    if not 0 <= config["noise_alpha_min"] <= config["noise_alpha_max"] <= 1:
        raise ValueError("Invalid noise transparency range")
    if min(config["decoder_lr"], config["finetune_lr"]) <= 0:
        raise ValueError("Learning rates must be positive")


def run_epoch(model, loader, device, amp, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, pixels = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, targets, valid in loader:
            images, targets, valid = (v.to(device) for v in (images, targets, valid))
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                loss = (losses*valid).sum()/valid.sum()
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            count = int(valid.sum().item())
            total += loss.item()*count
            pixels += count
    return total/pixels


def train_model(manifest, pretrained_sam, output, config_path, device=None):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate_config(config)
    records = read_manifest(manifest, config["expected_test_images"])
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new training output directory: {output}")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(config["amp"] and device.type == "cuda")
    model = build_model(pretrained_checkpoint=pretrained_sam,
                        decoder_channels=config["decoder_channels"],
                        gradient_checkpointing=config["gradient_checkpointing"]).to(device)
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {}
    for split in ("train", "validation"):
        dataset = SegmentationDataset([r for r in records if r["split"] == split],
                                      model.encoder.image_size, config, augment=split == "train")
        loaders[split] = DataLoader(dataset, batch_size=config["batch_size"],
                                   shuffle=split == "train", num_workers=config["num_workers"],
                                   worker_init_fn=seed_worker, generator=generator,
                                   pin_memory=device.type == "cuda")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parents[2], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unavailable"
    metadata = {"config": config, "records": records,
                "manifest_sha256": file_hash(manifest),
                "pretrained_sam_sha256": file_hash(pretrained_sam),
                "source_revision": revision, "torch_version": str(torch.__version__),
                "source_files_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                "purpose": "new_training_run; not evidence of historical model identity"}
    output.mkdir(parents=True)
    (output/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = float("inf")
    with (output/"loss.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "encoder_frozen", "train_bce", "validation_bce"])
        for epoch in range(config["frozen_epochs"]+config["unfrozen_epochs"]):
            frozen = epoch < config["frozen_epochs"]
            if epoch == 0 or epoch == config["frozen_epochs"]:
                model.set_encoder_trainable(not frozen)
                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                    lr=config["decoder_lr"] if frozen else config["finetune_lr"])
            train_loss = run_epoch(model, loaders["train"], device, amp, optimizer, scaler)
            val_loss = run_epoch(model, loaders["validation"], device, amp)
            log.writerow([epoch+1, frozen, train_loss, val_loss]); stream.flush()
            payload = {"format_version": 1, "architecture": SAM_ARCHITECTURE,
                       "model_config": model.model_config, "state_dict": model.state_dict(),
                       "epoch": epoch+1, "validation_bce": val_loss, "metadata": metadata}
            torch.save(payload, output/"last.pth")
            if val_loss < best:
                best = val_loss
                torch.save(payload, output/"best.pth")
            print(f"Epoch {epoch+1}: frozen={frozen}, train={train_loss:.6f}, validation={val_loss:.6f}",
                  flush=True)
    return output/"best.pth"
