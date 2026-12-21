"""Aliby featurization driver — produces aliby_output/ consumed by `extract-cp-*`.

EXTERNAL DEPENDENCIES (not in pixi env by default):
- `aliby` Python package — see https://gitlab.com/aliby/aliby
- Nahual model-serving GPU servers must be launched before running this script,
  one server per model in ``model_setup_params``. A legacy launcher exists at
  ``archive/analysis/deploy_nahual_featurizers.sh``; adapt to your hardware.

Use --help to select datasets, codec directories, models and worker counts.

Env vars:
    DATA_ROOT        — base directory for input compressed datasets
                       (default: ./data)
    ALIBY_OUTPUT     — base directory for aliby_output/ outputs
                       (default: $DATA_ROOT/aliby_output)

Usage:
    DATA_ROOT=/my/data ALIBY_OUTPUT=/my/aliby_output python prep/aliby_featurize.py
"""

import argparse
import os
import sys
from functools import partial
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from time import strftime

import numcodecs
from aliby.io.dataset import dispatch_dataset
from aliby.pipe import run_pipeline_and_post
from imagecodecs.numcodecs import Jpegxl
from loguru import logger

# Support both `python prep/aliby_featurize.py` and module imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.model_inputs import crop_parameters, ensure_input_contract, model_group_inputs
from src.zarr_completeness import require_complete_position

numcodecs.register_codec(Jpegxl)

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data"))
ALIBY_OUTPUT = Path(os.environ.get("ALIBY_OUTPUT", DATA_ROOT / "aliby_output"))
n_devices = 4
n_addresses = 20

# Table S6: named channels resolved against AGP, DNA, ER, Mito, RNA storage.
model_groups_inputs = model_group_inputs()

model_setup_params = dict(
    openphenom=dict(
        model_group="openphenom",
        model_name="recursionpharma/OpenPhenom",
        device=-1,
    ),
    morphem=dict(
        model_group="morphem",
        model_name="CaicedoLab/MorphEm",
        device=-1,
    ),
    dinov2=dict(
        model_group="dinov2",
        repo_or_dir="facebookresearch/dinov2",
        model_name="dinov2_vits14",
        device=-1,
    ),
    subcell=dict(
        model_group="subcell",
        model_type="mae_contrast_supcon_model",
        model_channels="rybg",
        device=-1,
    ),
    dinov2_random=dict(
        model_group="dinov2",
        repo_or_dir="facebookresearch/dinov2",
        model_name="dinov2_vits14",
        pretrained=False,
        device=-1,
    ),
)
model_params = {
    model_name: {
        **model_groups_inputs[v["model_group"]],
        **{
            "model_group": v["model_group"],
            "setup_params": {key: value for key, value in v.items() if key != "model_group"},
            "address": f"ipc:///tmp/{model_name}{{}}.ipc",
        },
    }
    for model_name, v in model_setup_params.items()
}


def process_input_path(
    input_path: dict[str, str],
    output_path: str,
    model_name: str,
    model_params: dict,
    devices: int = n_devices,
    addresses: int = n_addresses,
):
    ipc_addr = model_params["address"]
    setup_params = model_params["setup_params"].copy()
    if "{}" in ipc_addr:
        hashed_input = hash(str(input_path["key"]))
        hashed_input_int = int(hashed_input)
        address_id = hashed_input_int % addresses
        ipc_addr = ipc_addr.format(f"_{address_id}")
        print(f"Formatted ipc address into {ipc_addr}")
        if setup_params.get("device") == -1:
            device_id = hashed_input_int % devices
            setup_params["device"] = device_id
            print(f"Selected device {device_id}")

    # Fail (do not zero-fill) if the site's Zarr chunk objects are absent.
    require_complete_position(input_path)

    embedding_step_name = f"nahual_embed_{model_name}"
    fluo_base_config = {
        "input_path": input_path,
        "image_kwargs": {"capture_order": "CYX"},
        "ntps": 1,
        "tile": crop_parameters(model_params),
    }
    embed_params = dict(
        address=ipc_addr,
        model_group=model_params["model_group"],
        selected_channels=model_params["selected_channels"],
        setup_params=setup_params,
    )
    base_pipeline = {
        "io": {**fluo_base_config},
        "steps": {
            "tile": dict(
                **fluo_base_config["tile"],
                **dict(
                    image_kwargs=dict(
                        source=input_path,
                        **fluo_base_config["image_kwargs"],
                    )
                ),
            ),
            embedding_step_name: embed_params,
        },
        "passed_data": {embedding_step_name: [("pixels", "tile", "data")]},
        "save": (),
        "save_interval": 1,
    }

    result, _ = run_pipeline_and_post(
        pipeline=base_pipeline,
        img_source=input_path,
        output_path=output_path,
        fov=input_path["key"],
        overwrite=False,
    )


def process_with_timestamp(
    parameters,
    output_basedir: str | Path,
    dataset_name: str,
    workers: int | None = None,
    devices: int = n_devices,
    addresses: int = n_addresses,
):
    (model_name, model_params), (input_paths, compression_dir) = parameters
    if not input_paths:
        raise ValueError(f"No sites found in {compression_dir}")
    output_path = Path(output_basedir) / model_name / dataset_name / compression_dir.name
    ensure_input_contract(output_path, model_name, model_params)
    if __name__ == "__main__":
        timestamp = strftime("%s%m%d%H%M")
        logger.remove()
        logger.add(output_path / f"{timestamp}_{dataset_name}_{model_name}.log")

    print(output_path)
    process_input_path_curried = partial(
        process_input_path,
        output_path=output_path,
        model_name=model_name,
        model_params=model_params,
        devices=devices,
        addresses=addresses,
    )
    with Pool(processes=workers) as p:
        result = p.map(process_input_path_curried, input_paths.values())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="jump_lite_updated")
    parser.add_argument("--input-root", type=Path, help="Directory containing codec stores")
    parser.add_argument("--output-root", type=Path, default=ALIBY_OUTPUT)
    parser.add_argument("--codec", nargs="+", help="Exact codec directory names")
    parser.add_argument("--model", nargs="+", choices=tuple(model_params), default=tuple(model_params))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--devices", type=int, default=n_devices)
    parser.add_argument("--addresses", type=int, default=n_addresses)
    parser.add_argument("--print-plan", action="store_true", help="List combinations without dispatching")
    args = parser.parse_args(argv)
    if min(args.devices, args.addresses, args.workers if args.workers is not None else 1) < 1:
        parser.error("worker, device and address counts must be positive")
    if any(Path(name).name != name or name in {"", ".", ".."} for name in [args.dataset, *(args.codec or [])]):
        parser.error("dataset and codec names must be single directory names")
    input_root = args.input_root or DATA_ROOT / "compressed_test" / args.dataset
    paths = (
        [input_root / name for name in dict.fromkeys(args.codec)] if args.codec
        else sorted(path for path in input_root.glob("jpegxl_lossy_mq*") if path.is_dir())
    )
    if not paths or any(not path.is_dir() for path in paths):
        parser.error(f"Missing codec directories under {input_root}: {paths}")
    models = dict.fromkeys(args.model)
    if args.print_plan:
        for model, path in product(models, paths):
            print(f"{model}: {path} -> {args.output_root / model / args.dataset / path.name}")
        return
    inputs = {
        path: dispatch_dataset(path, is_zarr=True, is_monozarr=True).get_position_ids()
        for path in paths
    }
    for model, path in product(models, paths):
        process_with_timestamp(
            ((model, model_params[model]), (inputs[path], path)),
            args.output_root, args.dataset, args.workers, args.devices, args.addresses,
        )


if __name__ == "__main__":
    main()
