"""Regression checks for arXiv:2608.07632 Table S6 (no model servers needed)."""

import ast
from pathlib import Path

import numpy as np
import pytest

from prep.model_inputs import (
    STORED_CHANNELS, crop_parameters, ensure_input_contract, model_group_inputs,
)

ROOT = Path(__file__).resolve().parents[1]

# Independent expectations, including biological order, not just channel counts.
EXPECTED = {
    "dinov2": (224, [1, 0, 3], ("DNA", "AGP", "Mito"), False, False, True),
    "morphem": (224, [0, 1, 2, 3, 4], STORED_CHANNELS, False, False, True),
    "openphenom": (256, [0, 1, 2, 3, 4], STORED_CHANNELS, True, True, True),
    "subcell": (448, [1, 0, 3, 4], ("DNA", "AGP", "Mito", "RNA"), True, False, False),
}


def test_aliby_cli_plans_every_model_and_codec(tmp_path, capsys):
    pytest.importorskip("aliby.pipe")
    from prep import aliby_featurize as driver

    codecs = ["zstd", "jpegxl_lossy_mq", "jpegxl_lossy_hq", "jpegxl_lossy_d20"]
    for codec in codecs:
        (tmp_path / codec).mkdir()
    output = tmp_path / "outputs"
    driver.main(["--input-root", str(tmp_path), "--output-root", str(output),
                 "--codec", *codecs, "--print-plan"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 20
    for model in driver.model_params:
        for codec in codecs:
            assert f"{model}: {tmp_path / codec} -> {output / model / 'jump_lite_updated' / codec}" in lines
    assert not output.exists()


@pytest.mark.parametrize("model", EXPECTED)
def test_table_s6_contract(model):
    size, indices, channels, clip, uint8, standard = EXPECTED[model]
    settings = model_group_inputs()[model]
    assert settings["selected_channels"] == indices
    assert tuple(STORED_CHANNELS[i] for i in indices) == channels
    assert crop_parameters(settings) == {
        "kind": "crop", "calculate_drift": False, "tile_size": size,
        "clip_outliers": clip, "convert_8bit": uint8, "standard_scale": standard,
    }


def test_settings_are_independent_and_missing_flags_fail_closed():
    settings = model_group_inputs()
    settings["dinov2"]["selected_channels"][0] = 4
    assert model_group_inputs()["dinov2"]["selected_channels"] == [1, 0, 3]
    del settings["openphenom"]["convert_8bit"]
    with pytest.raises(KeyError, match="convert_8bit"):
        crop_parameters(settings["openphenom"])


def test_driver_uses_shared_contract():
    path = ROOT / 'prep/aliby_featurize.py'
    tree = ast.parse(path.read_text())
    calls = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert {"model_group_inputs", "crop_parameters", "ensure_input_contract"} <= calls
    assert "minmax_8bit" not in path.read_text()


@pytest.mark.parametrize("model", ["dinov2", "dinov2_random", "morphem", "openphenom", "subcell"])
def test_public_driver_passes_contract_to_aliby(monkeypatch, model):
    pytest.importorskip("aliby.pipe")
    from prep import aliby_featurize as driver

    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return None, None

    monkeypatch.setattr(driver, "run_pipeline_and_post", fake_run)
    settings = driver.model_params[model]
    driver.process_input_path({"key": "synthetic", "store_path": "unused"}, "unused", model, settings)
    steps = captured["pipeline"]["steps"]
    group = "dinov2" if model == "dinov2_random" else model
    size, indices, _, clip, uint8, standard = EXPECTED[group]
    assert steps["tile"]["tile_size"] == size
    assert steps["tile"]["clip_outliers"] is clip
    assert steps["tile"]["convert_8bit"] is uint8
    assert steps["tile"]["standard_scale"] is standard
    embed = steps[f"nahual_embed_{model}"]
    assert embed["selected_channels"] == indices
    assert settings["setup_params"]["device"] == -1  # no cross-site mutation
    if model == "dinov2_random":
        assert embed["setup_params"]["pretrained"] is False


@pytest.mark.parametrize("model", EXPECTED)
def test_installed_aliby_numeric_preprocessing(model):
    """Exercise the actual dependency; catch changed clipping/flag semantics."""
    tiler = pytest.importorskip("aliby.tile.tiler")
    settings = model_group_inputs()[model]
    size = settings["tile_size"]
    # Aliby expects TCZYX. Distinct per-channel patterns detect channel mixing;
    # extremes ensure both clipping tails and the uint8 conversion are tested.
    rng = np.random.default_rng(813)
    image = rng.integers(100, 10000, size=(5, 1, size, size)).astype(np.float64)
    image[:, :, 0, 0] = 0
    image[:, :, -1, -1] = 65535
    original = image.copy()
    expected = image.copy()
    axes = (-3, -2, -1)
    if settings["clip_outliers"]:
        low = np.percentile(expected, 0.5, axis=axes, keepdims=True)
        high = np.percentile(expected, 99.5, axis=axes, keepdims=True)
        expected = np.clip((expected - low) / (high - low), 0, 1)
    if settings["convert_8bit"]:
        expected = (expected * 255).astype(np.uint8)
    if settings["standard_scale"]:
        expected = ((expected - expected.mean(axis=axes, keepdims=True))
                    / expected.std(axis=axes, keepdims=True))
    cropper = tiler.CropTiler(image[None], **crop_parameters(settings))
    actual = cropper.get_fczyx(0, size)
    # One whole-image crop. Channel selection happens in the embedding step.
    np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(image, original)
    indices = settings["selected_channels"]
    from aliby.pipe import slice_channels_process

    selected = slice_channels_process(actual, lambda pixels: pixels, indices)
    np.testing.assert_allclose(selected[0], expected[indices], rtol=1e-6, atol=1e-6)


def _receipt_settings():
    return {
        **model_group_inputs()["dinov2"],
        "model_group": "dinov2", "setup_params": {"pretrained": False},
    }


def test_contract_receipt_allows_matching_resume(tmp_path):
    output = tmp_path / "output"
    settings = _receipt_settings()
    ensure_input_contract(output, "dinov2_random", settings)
    receipt = output / "table_s6_inputs.json"
    before = receipt.read_bytes()
    (output / "profiles").mkdir()
    ensure_input_contract(output, "dinov2_random", settings)
    assert receipt.read_bytes() == before


def test_contract_receipt_rejects_historical_outputs(tmp_path):
    profile = tmp_path / "old.parquet"
    profile.write_bytes(b"untouched")
    with pytest.raises(ValueError, match="historical outputs"):
        ensure_input_contract(tmp_path, "dinov2_random", _receipt_settings())
    assert profile.read_bytes() == b"untouched"
    assert not (tmp_path / "table_s6_inputs.json").exists()


@pytest.mark.parametrize("change", ["channels", "preprocessing", "weights"])
def test_contract_receipt_rejects_changed_inputs(tmp_path, change):
    settings = _receipt_settings()
    ensure_input_contract(tmp_path, "dinov2_random", settings)
    if change == "channels":
        settings["selected_channels"] = [0, 1, 2]
    elif change == "preprocessing":
        settings["standard_scale"] = False
    else:
        settings["setup_params"]["pretrained"] = True
    with pytest.raises(ValueError, match="Input contract changed"):
        ensure_input_contract(tmp_path, "dinov2_random", settings)
