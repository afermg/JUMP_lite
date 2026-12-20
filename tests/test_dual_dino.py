"""CPU-only dual-pass contract tests; no pretrained loads or CUDA calls."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from reproducibility.table_s6 import dual_dino as dual


@pytest.fixture
def image():
    # Spatially distinct stains and non-full bottom/right tails: tail pixels must
    # affect standardization but never become tiles.
    rng = np.random.default_rng(319)
    values = rng.integers(0, 4096, size=(5, 451, 675), dtype=np.uint16)
    values[:, 448:, :] = 50000
    values[:, :, 672:] = 60000
    return values


class RecordingPredictor:
    def __init__(self):
        self.inputs = []

    def __call__(self, batch):
        self.inputs.append(batch.copy())
        # Each channel contributes identifiable per-tile coordinates.
        return np.tile(batch[:, :, 0, 0], (1, 128)).astype(np.float32)


def extract(image, predictor=None, **kwargs):
    return dual.DualDinoExtractor(predictor or RecordingPredictor(), test_only=True).extract_site(
        image, {"site_id": "source/plate/well/site", "plate": "P1", "well": "A01", "site": 7},
        stored_channels=dual.EXPECTED_CHANNELS, **kwargs,
    )


def test_contract_biology_and_dimensions():
    contract = dual.input_contract()
    assert contract["table_s6_baseline_replacement"] is False
    assert contract["passes"] == [
        {"name": "dna_agp_mito", "indices": [1, 0, 3], "channels": ["DNA", "AGP", "Mito"], "features": 384},
        {"name": "dna_er_rna", "indices": [1, 2, 4], "channels": ["DNA", "ER", "RNA"], "features": 384},
    ]
    assert dual.CHECKPOINT_BYTES == 88_283_115
    assert dual.CHECKPOINT_SHA256 == "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def test_whole_site_standardization_alignment_order_and_metadata(image):
    original = image.copy()
    predictor = RecordingPredictor()
    result = extract(image, predictor, batch_size=4)
    assert [len(batch) for batch in predictor.inputs] == [4, 4, 2, 2]
    expected = image.astype(np.float64)
    expected = ((expected - expected.mean(axis=(1, 2), keepdims=True)) /
                expected.std(axis=(1, 2), keepdims=True)).astype(np.float32)
    coordinates = [(0, 0), (0, 224), (0, 448), (224, 0), (224, 224), (224, 448)]
    for pass_number, indices in enumerate(([1, 0, 3], [1, 2, 4])):
        batches = np.concatenate(predictor.inputs[pass_number::2])
        for tile, (y, x) in zip(batches, coordinates):
            np.testing.assert_array_equal(tile, expected[indices, y:y + 224, x:x + 224])
        assert batches.dtype == np.float32
    # DNA is literally identical, not separately rescaled in each pass.
    np.testing.assert_array_equal(np.concatenate(predictor.inputs[::2])[:, 0],
                                  np.concatenate(predictor.inputs[1::2])[:, 0])
    assert result.pass1.shape == result.pass2.shape == (6, 384)
    assert result.concatenated.shape == (6, 768)
    np.testing.assert_array_equal(result.concatenated[:, :384], result.pass1)
    np.testing.assert_array_equal(result.concatenated[:, 384:], result.pass2)
    assert not np.array_equal(result.pass1, result.pass2)
    assert [(tile["y"], tile["x"]) for tile in result.metadata["tiles"]] == coordinates
    assert [tile["tile_id"] for tile in result.metadata["tiles"]] == list(range(6))
    assert [(t["row"], t["column"]) for t in result.metadata["tiles"]] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert result.metadata["site"]["well"] == "A01"
    assert result.metadata["discarded_bottom_pixels"] == result.metadata["discarded_right_pixels"] == 3
    assert result.metadata["input"]["pixels_c_order_sha256"] == hashlib.sha256(image.tobytes()).hexdigest()
    np.testing.assert_array_equal(image, original)


def test_batch_size_does_not_change_tile_pairing(image):
    one = extract(image, batch_size=1)
    many = extract(image, batch_size=100)
    np.testing.assert_array_equal(one.concatenated, many.concatenated)
    assert one.metadata["tiles"] == many.metadata["tiles"]


def test_predictor_reused_buffer_does_not_corrupt_pass1(image):
    class ReusingPredictor:
        output = np.zeros((6, 384), dtype=np.float32)
        calls = 0

        def __call__(self, batch):
            self.calls += 1
            self.output[:] = self.calls
            return self.output

    result = extract(image, ReusingPredictor())
    assert np.all(result.pass1 == 1)
    assert np.all(result.pass2 == 2)


@pytest.mark.parametrize("bad", [
    np.zeros((5, 224, 224)), np.ones((5, 223, 224)), np.ones((4, 224, 224)),
    np.ones((1, 5, 224, 224)), np.full((5, 224, 224), np.nan),
    np.full((5, 224, 224), np.inf), np.ones((5, 224, 224), dtype=complex),
])
def test_invalid_input_rejected_before_inference(bad):
    predictor = RecordingPredictor()
    with pytest.raises(ValueError):
        extract(bad, predictor)
    assert predictor.inputs == []


def test_order_cannot_be_inferred_or_silently_reordered(image):
    with pytest.raises(ValueError, match="channel order"):
        dual.standardize_site(image, stored_channels=("DNA", "AGP", "ER", "Mito", "RNA"))
    with pytest.raises(TypeError):
        dual.standardize_site(image)


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size(image, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        extract(image, batch_size=batch_size)


@pytest.mark.parametrize("output", [np.zeros((6, 768)), np.zeros((6, 384), dtype=int), np.full((6, 384), np.nan)])
def test_invalid_model_output_rejected(image, output):
    with pytest.raises(ValueError, match="Predictor"):
        extract(image, lambda batch: output)


def test_fake_predictor_requires_explicit_test_mode():
    with pytest.raises(TypeError, match="test_only"):
        dual.DualDinoExtractor(RecordingPredictor())


def test_full_output_and_no_historical_mixing(tmp_path, image):
    extractor = dual.DualDinoExtractor(RecordingPredictor(), test_only=True)
    result = extractor.extract_site(image, {"site_id": "../not-a-path", "compound": {"id": "x"}},
                                    stored_channels=dual.EXPECTED_CHANNELS)
    out = tmp_path / "experiment"
    writer = dual.ExperimentWriter(out, extractor, run_metadata={"purpose": "CPU contract test"})
    path = writer.write_site(result)
    assert path.parent == out / "sites"
    assert path.name == hashlib.sha256(b"../not-a-path").hexdigest()
    with np.load(path / "features.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"pass1", "pass2", "concatenated"}
        np.testing.assert_array_equal(arrays["concatenated"], result.concatenated)
    saved = json.loads((path / "metadata.json").read_text())
    assert saved["site"]["compound"] == {"id": "x"}
    assert saved["features_sha256"] == hashlib.sha256((path / "features.npz").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Duplicate"):
        writer.write_site(result)
    with pytest.raises(ValueError, match="incomplete"):
        writer.finish(expected_sites=2)
    completion = writer.finish(expected_sites=1)
    assert json.loads(completion.read_text())["test_only"] is True
    receipt = json.loads((out / "run.json").read_text())
    assert receipt["provenance"]["test_only"] is True
    assert receipt["provenance"]["model"]["kind"] == "injected-test-predictor"
    assert receipt["contract_id"] == result.metadata["contract_id"]
    with pytest.raises(ValueError, match="finalized"):
        writer.write_site(result)
    # Even matching contracts and empty pre-existing directories are refused.
    for existing in (out, tmp_path):
        with pytest.raises(FileExistsError):
            dual.ExperimentWriter(existing, extractor, run_metadata={})


def test_writer_rejects_mismatched_contract_or_concat(tmp_path, image):
    extractor = dual.DualDinoExtractor(RecordingPredictor(), test_only=True)
    writer = dual.ExperimentWriter(tmp_path / "new", extractor, run_metadata={})
    result = extract(image)
    with pytest.raises(ValueError, match="provenance"):
        writer.write_site(replace(result, metadata={**result.metadata, "contract_id": "old-run"}))
    with pytest.raises(ValueError, match="Concatenated"):
        writer.write_site(replace(result, concatenated=np.zeros_like(result.concatenated)))
    assert list((writer.output / "sites").iterdir()) == []


def test_writer_rejects_reordered_tile_metadata(tmp_path, image):
    extractor = dual.DualDinoExtractor(RecordingPredictor(), test_only=True)
    writer = dual.ExperimentWriter(tmp_path / "new", extractor, run_metadata={})
    result = extract(image)
    with pytest.raises(ValueError, match="row-major"):
        writer.write_site(replace(result, metadata={**result.metadata, "tiles": result.metadata["tiles"][::-1]}))


def test_writer_rejects_mutated_provenance(tmp_path):
    extractor = dual.DualDinoExtractor(RecordingPredictor(), test_only=True)
    extractor.provenance["contract"]["experiment"] = "historical"
    with pytest.raises(ValueError, match="mutated"):
        dual.ExperimentWriter(tmp_path / "new", extractor, run_metadata={})
    assert not (tmp_path / "new").exists()


def test_partial_site_blocks_completion(tmp_path, image):
    extractor = dual.DualDinoExtractor(RecordingPredictor(), test_only=True)
    writer = dual.ExperimentWriter(tmp_path / "new", extractor, run_metadata={})
    writer.write_site(extract(image))
    (writer.output / "sites" / "interrupted.partial").mkdir()
    with pytest.raises(ValueError, match="partial"):
        writer.finish(expected_sites=1)
    assert not (writer.output / "complete.json").exists()


@pytest.mark.parametrize("visible,reference", [(None, None), ("0,1", "allocation"), ("-1", "allocation"), ("0", None), ("0", " ")])
def test_cuda_refuses_without_single_coordinated_allocation(monkeypatch, visible, reference):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises(ValueError, match="CUDA requires"):
        dual.validate_device("cuda:0", reference)


def test_device_validation_only_never_initializes_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-parent-supplied-id")
    dual.validate_device("cuda:0", "parent-approved allocation reference")
    dual.validate_device("cpu", None)
    with pytest.raises(ValueError):
        dual.validate_device("cuda:1", "reference")


def test_cached_model_module_must_come_from_bound_source(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "dinov2", SimpleNamespace(__file__=str(tmp_path / "foreign" / "__init__.py")))
    with pytest.raises(RuntimeError, match="Cached dinov2"):
        dual._verify_imported_source(tmp_path / "expected")


def test_loader_rejects_wrong_runtime_before_model_load(monkeypatch, tmp_path):
    monkeypatch.setattr(dual, "RUNTIME", tmp_path / "different-runtime")
    with pytest.raises(RuntimeError, match="fixed runtime"):
        dual.FrozenDino()


def test_loader_rejects_wrong_checkpoint_before_model_load(monkeypatch, tmp_path):
    monkeypatch.setattr(dual, "RUNTIME", Path(sys.prefix))
    checkpoint = tmp_path / "wrong.pth"
    checkpoint.write_bytes(b"not pretrained weights")
    monkeypatch.setattr(dual, "CHECKPOINT", checkpoint)
    with pytest.raises(ValueError, match="checkpoint identity"):
        dual.FrozenDino()


def test_frozen_adapter_eval_and_inference_on_cpu(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")

    class TinyDino(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(384))
            self.calls = []

        def forward(self, batch):
            assert not torch.is_autocast_enabled("cpu")
            self.calls.append((self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled(), batch.device.type))
            return self.weight[None].expand(len(batch), -1) + batch.mean(dim=(1, 2, 3))[:, None]

    checkpoint = tmp_path / "fake-test-only.pth"
    torch.save({"weight": torch.arange(384, dtype=torch.float32)}, checkpoint)
    monkeypatch.setattr(dual, "RUNTIME", Path(sys.prefix))
    monkeypatch.setattr(dual, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(dual, "CHECKPOINT_BYTES", checkpoint.stat().st_size)
    monkeypatch.setattr(dual, "CHECKPOINT_SHA256", hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    monkeypatch.setattr(dual, "_source_identity", lambda path: {"test_only": True})
    model = TinyDino()
    loads = []

    def fake_load(*args, **kwargs):
        loads.append((args, kwargs))
        return model

    monkeypatch.setattr(torch.hub, "load", fake_load)
    adapter = dual.FrozenDino(device="cpu")
    assert len(loads) == 1
    assert loads[0][1] == {"source": "local", "pretrained": False}
    assert not any(parameter.requires_grad for parameter in model.parameters())
    with torch.autocast("cpu", enabled=True):
        result = adapter(np.zeros((2, 3, 224, 224), dtype=np.float32))
    np.testing.assert_array_equal(result[0], np.arange(384, dtype=np.float32))
    assert model.calls == [(False, False, True, "cpu")]
    model.train()
    with pytest.raises(RuntimeError, match="frozen"):
        adapter(np.zeros((1, 3, 224, 224), dtype=np.float32))


def test_cli_end_to_end_with_test_only_cpu_predictor(tmp_path, monkeypatch, image):
    predictor = RecordingPredictor()
    original_extractor = dual.DualDinoExtractor
    monkeypatch.setattr(dual, "FrozenDino", lambda **kwargs: predictor)
    monkeypatch.setattr(dual, "DualDinoExtractor", lambda model: original_extractor(model, test_only=True))
    np.save(tmp_path / "site.npy", image[:, :224, :224])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "stored_channels": list(dual.EXPECTED_CHANNELS),
        "sites": [{"path": "site.npy", "metadata": {"site_id": name, "well": "A01"}}
                  for name in ("site-a", "site-b")],
    }))
    output = tmp_path / "run"
    assert dual.main(["--manifest", str(manifest), "--output", str(output), "--batch-size", "1"]) == 0
    complete = json.loads((output / "complete.json").read_text())
    assert complete["site_count"] == 2
    assert complete["test_only"] is True
    assert set(complete["sites"]) == {"site-a", "site-b"}
    assert len(predictor.inputs) == 4


def test_cli_preflight_refuses_historical_output_without_loading(tmp_path, monkeypatch):
    def forbidden(**kwargs):
        pytest.fail("Must not load a model for an existing output directory")

    monkeypatch.setattr(dual, "FrozenDino", forbidden)
    with pytest.raises(FileExistsError):
        dual.main(["--manifest", str(tmp_path / "absent.json"), "--output", str(tmp_path)])
