"""Separate frozen DINOv2 dual-pass experiment; never a Table S6 replacement.

Only the explicit local loader produces production runs. Injected predictors are
supported for CPU contract tests, and their artifacts are marked test-only.
Run ``python -m reproducibility.table_s6.dual_dino --help`` for the NPY adapter.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Callable, Mapping, Sequence
import uuid

import numpy as np

from prep.model_inputs import STORED_CHANNELS

EXPERIMENT = "dual-dinov2-vits14-dna-agp-mito__dna-er-rna-v1"
TILE_SIZE = 224
FEATURE_DIM = 384
PASS_INDICES = ((1, 0, 3), (1, 2, 4))
PASS_NAMES = ("dna_agp_mito", "dna_er_rna")
EXPECTED_CHANNELS = ("AGP", "DNA", "ER", "Mito", "RNA")
FROZEN = Path(os.environ.get('JUMP_S6_FROZEN_ROOT', Path.home() / '.cache/jump-lite/table-s6')).expanduser()
MODEL_REPO = Path(os.environ.get('JUMP_S6_MODEL_REPOS', FROZEN / 'models')).expanduser()
RUNTIME = FROZEN / 'runtime/model-env-v2'
REPOSITORY = MODEL_REPO / 'dinov2'
CHECKPOINT = Path(os.environ.get('JUMP_S6_DINO_CHECKPOINT', Path.home() / '.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')).expanduser()
CHECKPOINT_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
CHECKPOINT_BYTES = 88_283_115


def _json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _copy_json(value: object):
    return json.loads(_json(value))


def _site_metadata(metadata: Mapping) -> dict:
    result = _copy_json(dict(metadata))
    if not isinstance(result.get("site_id"), str) or not result["site_id"].strip():
        raise ValueError("metadata must include a nonempty string site_id (globally unique within run)")
    return result


def input_contract() -> dict:
    if tuple(STORED_CHANNELS) != EXPECTED_CHANNELS:
        raise ValueError("Canonical stored channel order changed; revise experiment version")
    return {
        "experiment": EXPERIMENT,
        "schema_version": 1,
        "table_s6_baseline_replacement": False,
        "stored_channels": list(EXPECTED_CHANNELS),
        "input_layout": "CYX; exactly one 2D site, no implicit T/Z selection",
        "passes": [
            {"name": name, "indices": list(indices),
             "channels": [EXPECTED_CHANNELS[i] for i in indices], "features": FEATURE_DIM}
            for name, indices in zip(PASS_NAMES, PASS_INDICES)
        ],
        "preprocessing": {
            "standardize": "whole-site per-channel float64 mean/std (ddof=0), then float32",
            "clip_outliers": False, "convert_8bit": False,
            "constant_channel_policy": "reject site", "nonfinite_policy": "reject site",
            "imagenet_normalization": False, "resize": False,
        },
        "tiles": {"size": TILE_SIZE, "order": "row-major: top then left",
                  "edges": "discard incomplete bottom/right tiles"},
        "embedding": "normalized CLS token; frozen pretrained dinov2_vits14; eval/inference_mode; float32",
        "concatenation": "matched tile: dna_agp_mito[0:384], dna_er_rna[384:768]; no pooling",
    }


def standardize_site(image: np.ndarray, *, stored_channels: Sequence[str]) -> tuple[np.ndarray, dict]:
    """Validate explicit CYX order; standardize before cropping, without mutation."""
    input_contract()
    if tuple(stored_channels) != EXPECTED_CHANNELS:
        raise ValueError(f"Expected stored channel order {EXPECTED_CHANNELS}")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] != 5:
        raise ValueError("Expected one CYX array with exactly five channels")
    if image.dtype.kind not in "uif" or not np.isfinite(image).all():
        raise ValueError("Site must contain finite real numeric pixels")
    if min(image.shape[1:]) < TILE_SIZE:
        raise ValueError("Site contains no complete 224x224 tile")
    values = image.astype(np.float64)
    means = values.mean(axis=(-2, -1), keepdims=True)
    stds = values.std(axis=(-2, -1), keepdims=True, ddof=0)
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
        raise ValueError("Nonfinite statistics or constant channel; refusing undefined standardization")
    standardized = ((values - means) / stds).astype(np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError("Nonfinite standardized pixels")
    return standardized, {"means": means.ravel().tolist(), "stds": stds.ravel().tolist(), "ddof": 0}


def _source_identity(repository: Path) -> dict:
    paths = [repository / "hubconf.py", *sorted((repository / "dinov2").rglob("*.py"))]
    files = {str(path.relative_to(repository)): _sha(path.read_bytes()) for path in paths}
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    return {"path": str(repository), "git_commit": commit, "python_files_sha256": files,
            "source_inventory_sha256": _sha(_json(files))}


def _verify_imported_source(repository: Path) -> None:
    # torch.hub's local import can otherwise reuse an unrelated cached package.
    for name, module in tuple(sys.modules.items()):
        if name == "dinov2" or name.startswith("dinov2."):
            location = getattr(module, "__file__", None)
            if not location or not Path(location).resolve().is_relative_to(repository.resolve()):
                raise RuntimeError(f"Cached {name} module is not from the bound DINOv2 repository")


def validate_device(device: str, allocation_reference: str | None) -> None:
    """CUDA requires an externally coordinated single-device allocation, never auto-pick."""
    if device == "cpu":
        return
    if device != "cuda:0":
        raise ValueError("Use cpu or cuda:0 within a single explicitly allocated visible GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or "," in visible or visible == "-1" or not allocation_reference or not allocation_reference.strip():
        raise ValueError("CUDA requires single CUDA_VISIBLE_DEVICES and parent-supplied allocation reference")


class FrozenDino:
    """One strictly loaded model instance shared by both passes. No downloads/tuning."""

    def __init__(self, *, device: str = "cpu", allocation_reference: str | None = None):
        validate_device(device, allocation_reference)
        if Path(sys.prefix).resolve() != RUNTIME.resolve():
            raise RuntimeError(f"Production loader requires fixed runtime: {RUNTIME}/bin/python")
        # Bind the exact bytes subsequently loaded, not a path that can change between reads.
        checkpoint = CHECKPOINT.read_bytes()
        if len(checkpoint) != CHECKPOINT_BYTES or _sha(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Pretrained DINOv2 checkpoint identity mismatch")
        source = _source_identity(REPOSITORY)
        import torch

        self._torch = torch
        self._device = device
        _verify_imported_source(REPOSITORY)
        model = torch.hub.load(str(REPOSITORY), "dinov2_vits14", source="local", pretrained=False)
        _verify_imported_source(REPOSITORY)
        model.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True), strict=True)
        model.requires_grad_(False)
        model.eval()
        if _source_identity(REPOSITORY) != source:
            raise RuntimeError("DINOv2 source changed during load")
        self._model = model.to(device=device, dtype=torch.float32)
        versions = {}
        for name in ("numpy", "torch", "torchvision", "timm", "xformers"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        self.provenance = {
            "model": "dinov2_vits14", "pretrained": True, "frozen": True,
            "checkpoint": {"path": str(CHECKPOINT), "sha256": CHECKPOINT_SHA256, "bytes": len(checkpoint)},
            "source": source,
            "runtime": {"prefix": sys.prefix, "executable": sys.executable,
                        "python": platform.python_version(), "packages": versions,
                        "cuda_version": torch.version.cuda},
            "device": device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "allocation_reference": allocation_reference, "autocast": False,
        }

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        if self._model.training or any(p.requires_grad for p in self._model.parameters()):
            raise RuntimeError("DINOv2 must remain frozen and in eval mode")
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.split(":")[0], enabled=False
        ):
            result = self._model(self._torch.from_numpy(batch).to(self._device))
        return result.detach().to(device="cpu", dtype=self._torch.float32).numpy()


@dataclass(frozen=True)
class SiteFeatures:
    pass1: np.ndarray
    pass2: np.ndarray
    concatenated: np.ndarray
    metadata: dict


class DualDinoExtractor:
    """Small integration API: one predictor, one site, two aligned 384-D outputs."""

    def __init__(self, predictor: Callable, *, test_only: bool = False):
        if not test_only and not isinstance(predictor, FrozenDino):
            raise TypeError("Production extraction requires FrozenDino; fake predictors require test_only=True")
        self._predictor = predictor
        self.test_only = test_only
        self.provenance = _copy_json({
            "contract": input_contract(), "test_only": test_only,
            "model": {"kind": "injected-test-predictor"} if test_only else predictor.provenance,
            "extractor_sha256": _sha(Path(__file__).read_bytes()),
            "numpy_version": np.__version__,
        })
        self.contract_id = _sha(_json(self.provenance))

    def extract_site(self, image: np.ndarray, metadata: Mapping, *,
                     stored_channels: Sequence[str], batch_size: int = 32) -> SiteFeatures:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        site = _site_metadata(metadata)
        image = np.asarray(image)
        standardized, stats = standardize_site(image, stored_channels=stored_channels)
        height, width = image.shape[1:]
        tiles = [
            {"site_id": site["site_id"], "tile_id": index, "row": y // TILE_SIZE,
             "column": x // TILE_SIZE, "y": y, "x": x, "height": TILE_SIZE, "width": TILE_SIZE}
            for index, (y, x) in enumerate(
                (y, x) for y in range(0, height - TILE_SIZE + 1, TILE_SIZE)
                for x in range(0, width - TILE_SIZE + 1, TILE_SIZE)
            )
        ]
        outputs = [[], []]
        for start in range(0, len(tiles), batch_size):
            # Both passes slice the same full, already-standardized tile batch.
            batch = np.stack([
                standardized[:, tile["y"]:tile["y"] + TILE_SIZE, tile["x"]:tile["x"] + TILE_SIZE]
                for tile in tiles[start:start + batch_size]
            ])
            for pass_number, indices in enumerate(PASS_INDICES):
                selected = np.ascontiguousarray(batch[:, indices, :, :])
                features = np.asarray(self._predictor(selected))
                if features.shape != (len(batch), FEATURE_DIM) or features.dtype.kind != "f" or not np.isfinite(features).all():
                    raise ValueError("Predictor must return finite floating (batch, 384) features")
                features = features.astype(np.float32, copy=True)
                if not np.isfinite(features).all():
                    raise ValueError("Predictor features overflow float32")
                outputs[pass_number].append(features)
        pass1, pass2 = (np.concatenate(parts, axis=0) for parts in outputs)
        return SiteFeatures(pass1, pass2, np.concatenate((pass1, pass2), axis=1), {
            "site": site, "tiles": tiles, "contract_id": self.contract_id,
            "test_only": self.test_only, "input": {
                "shape": list(image.shape), "dtype": image.dtype.str,
                "pixels_c_order_sha256": _sha(image.tobytes(order="C")),
                "stored_channels": list(stored_channels),
            },
            "standardization": stats, "batch_size": batch_size,
            "discarded_bottom_pixels": height % TILE_SIZE,
            "discarded_right_pixels": width % TILE_SIZE,
        })


class ExperimentWriter:
    """Exclusive new run, no resume/overwrite/append of historical artifacts.

    One writer per run. Each site is published by directory rename only after its
    complete feature file and metadata exist. A failure leaves an unmistakable
    .partial directory and no complete.json; use a new run directory to retry.
    """

    def __init__(self, output: Path, extractor: DualDinoExtractor, *, run_metadata: Mapping):
        self.output = Path(output)
        self.contract_id = extractor.contract_id
        self.test_only = extractor.test_only
        self._sites: dict[str, str] = {}
        self._finished = False
        if _sha(_json(extractor.provenance)) != self.contract_id:
            raise ValueError("Extractor provenance mutated after initialization")
        receipt = {"run_id": str(uuid.uuid4()), "contract_id": self.contract_id,
                   "provenance": extractor.provenance, "run_metadata": dict(run_metadata)}
        serialized = _json(receipt)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "run.json").write_bytes(serialized)
        (self.output / "sites").mkdir()

    def write_site(self, result: SiteFeatures) -> Path:
        if self._finished:
            raise ValueError("Run already finalized")
        if result.metadata.get("contract_id") != self.contract_id or result.metadata.get("test_only") != self.test_only:
            raise ValueError("Feature provenance differs from run")
        site_id = _site_metadata(result.metadata["site"])["site_id"]
        if site_id in self._sites:
            raise ValueError("Duplicate site_id; refusing overwrite")
        tiles = result.metadata["tiles"]
        count = len(tiles)
        _, height, width = result.metadata["input"]["shape"]
        coordinates = [(y, x) for y in range(0, height - TILE_SIZE + 1, TILE_SIZE)
                       for x in range(0, width - TILE_SIZE + 1, TILE_SIZE)]
        if not count or count != len(coordinates) or any(
            tile != {"site_id": site_id, "tile_id": index, "row": y // TILE_SIZE,
                     "column": x // TILE_SIZE, "y": y, "x": x, "height": TILE_SIZE, "width": TILE_SIZE}
            for index, (tile, (y, x)) in enumerate(zip(tiles, coordinates))
        ):
            raise ValueError("Tile metadata must match the site's full row-major grid")
        for features, dimension in ((result.pass1, 384), (result.pass2, 384), (result.concatenated, 768)):
            if features.shape != (count, dimension) or features.dtype != np.float32 or not np.isfinite(features).all():
                raise ValueError("Invalid output feature shape/dtype/finiteness")
        if not np.array_equal(result.concatenated, np.concatenate((result.pass1, result.pass2), axis=1)):
            raise ValueError("Concatenated features do not match pass outputs")
        key = _sha(site_id.encode())
        pending = self.output / "sites" / (key + ".partial")
        final = self.output / "sites" / key
        if final.exists():
            raise ValueError("Site output already exists")
        pending.mkdir(exist_ok=False)
        feature_path = pending / "features.npz"
        np.savez(feature_path, pass1=result.pass1, pass2=result.pass2, concatenated=result.concatenated)
        metadata = {**result.metadata, "features_sha256": _sha(feature_path.read_bytes())}
        (pending / "metadata.json").write_bytes(_json(metadata))
        pending.rename(final)
        self._sites[site_id] = key
        return final

    def finish(self, *, expected_sites: int) -> Path:
        if self._finished or len(self._sites) != expected_sites or not self._sites:
            raise ValueError("Cannot finalize empty, incomplete or already finalized run")
        if any((self.output / "sites").glob("*.partial")):
            raise ValueError("Cannot finalize run with partial sites")
        path = self.output / "complete.json"
        with path.open("xb") as stream:
            stream.write(_json({"contract_id": self.contract_id, "site_count": len(self._sites),
                                "sites": self._sites, "test_only": self.test_only}))
        self._finished = True
        return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON with stored_channels and sites [{path, metadata}]; paths relative to manifest")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing directories always rejected")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--allocation-reference", help="Parent's coordinated GPU allocation reference (not an automatic authorization)")
    args = parser.parse_args(argv)
    validate_device(args.device, args.allocation_reference)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if tuple(manifest["stored_channels"]) != EXPECTED_CHANNELS or not manifest["sites"]:
        raise ValueError("Manifest requires canonical channels and at least one site")
    identities = [_site_metadata(entry["metadata"])["site_id"] for entry in manifest["sites"]]
    if len(identities) != len(set(identities)):
        raise ValueError("Manifest site_id values must be unique")
    for entry in manifest["sites"]:
        if not (args.manifest.parent / entry["path"]).is_file():
            raise FileNotFoundError(entry["path"])
    extractor = DualDinoExtractor(FrozenDino(device=args.device, allocation_reference=args.allocation_reference))
    writer = ExperimentWriter(args.output, extractor, run_metadata={
        "manifest_path": str(args.manifest.resolve()), "manifest_sha256": _sha(manifest_bytes),
        "manifest": manifest, "batch_size": args.batch_size,
    })
    for entry in manifest["sites"]:
        image = np.load(args.manifest.parent / entry["path"], allow_pickle=False)
        result = extractor.extract_site(image, entry["metadata"], stored_channels=manifest["stored_channels"], batch_size=args.batch_size)
        writer.write_site(result)
    writer.finish(expected_sites=len(manifest["sites"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
