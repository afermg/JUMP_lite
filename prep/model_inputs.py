"""Explicit image-input contract from arXiv:2608.07632, Table S6.

The release stores CYX channels alphabetically: AGP, DNA, ER, Mito, RNA.
The paper's Nuclei channel is named DNA on disk. Never use the first N
channels as a proxy for the biological channels required by a model.

Aliby's CropTiler applies clip_outliers (0.5th/99.5th percentile, rescale to
[0, 1]), then convert_8bit, then standard_scale, per image/channel before
cropping. These flags are explicit to avoid relying on dependency defaults.
"""

import json
from copy import deepcopy
from pathlib import Path

SOURCE = "https://arxiv.org/pdf/2608.07632"
STORED_CHANNELS = ("AGP", "DNA", "ER", "Mito", "RNA")

# CP in Table S6 denotes all five stains, not an alternate on-disk ordering.
# SubCell's sequence below follows the table's listed channels; it is not the
# HPA rybg biological mapping. Changing that mapping is a different protocol.
_MODEL_INPUTS = {
    "dinov2": {
        "channels": ("DNA", "AGP", "Mito"),
        "tile_size": 224,
        "clip_outliers": False,
        "convert_8bit": False,
        "standard_scale": True,
    },
    "morphem": {
        "channels": STORED_CHANNELS,
        "tile_size": 224,
        "clip_outliers": False,
        "convert_8bit": False,
        "standard_scale": True,
    },
    "openphenom": {
        "channels": STORED_CHANNELS,
        "tile_size": 256,
        "clip_outliers": True,
        "convert_8bit": True,
        "standard_scale": True,
    },
    "subcell": {
        "channels": ("DNA", "AGP", "Mito", "RNA"),
        "tile_size": 448,
        "clip_outliers": True,
        "convert_8bit": False,
        "standard_scale": False,
    },
}


def model_group_inputs() -> dict[str, dict]:
    """Return independent Aliby settings; ViT-random shares the dinov2 group."""
    result = deepcopy(_MODEL_INPUTS)
    for settings in result.values():
        settings["selected_channels"] = [
            STORED_CHANNELS.index(channel) for channel in settings.pop("channels")
        ]
    return result


def crop_parameters(settings: dict) -> dict:
    """Build the tiling step without silently defaulting preprocessing flags."""
    return {
        "kind": "crop",
        "calculate_drift": False,
        **{
            key: settings[key]
            for key in ("tile_size", "clip_outliers", "convert_8bit", "standard_scale")
        },
    }


def ensure_input_contract(output_path: Path, model_name: str, settings: dict) -> None:
    """Refuse to silently resume historical profiles under corrected inputs.

    Called once by the parent before launching workers. This receipt records
    requested inputs, not proof of the remote model server's implementation.
    """
    output_path = Path(output_path)
    receipt = output_path / "table_s6_inputs.json"
    expected = {
        "source": SOURCE,
        "stored_channels": list(STORED_CHANNELS),
        "model": model_name,
        "model_group": settings["model_group"],
        "setup_params": settings["setup_params"],
        "selected_channels": settings["selected_channels"],
        "tile": crop_parameters(settings),
    }
    if receipt.exists():
        if json.loads(receipt.read_text()) != expected:
            raise ValueError(f"Input contract changed; use a fresh output directory: {output_path}")
        return
    if output_path.exists() and any(output_path.iterdir()):
        raise ValueError(f"Unverified historical outputs; use a fresh output directory: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    with receipt.open("x") as handle:
        json.dump(expected, handle, indent=2, sort_keys=True)
        handle.write("\n")
