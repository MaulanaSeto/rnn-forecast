"""
Ablation runner script for IDX Stock Forecasting.
Allows running a single specified ablation experiment (full, no_attention, or no_static).
Saves the checkpoint and predictions with the corresponding suffix.
"""

from __future__ import annotations

import os
import json
import argparse
from datetime import datetime
from typing import Any

import yaml  # type: ignore
import torch

from src.preprocessing import preprocess_data
from src.dataset import create_dataloaders
from src.model import LSTMAttention, LSTMAttention_NoAttention, LSTMAttention_NoStatic
from src.train import train_model, plot_training_history
from src.inference import run_inference


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load configuration from a YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {
        "d_model": 64,
        "n_lstm_layers": 1,
        "dropout": 0.1,
        "lookback": 60,
        "horizon": 1,
        "batch_size": 256,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 30,
        "patience": 5,
        "grad_clip": 1.0,
        "val_split": 0.8,
        "data_dir": "dataset",
        "save_dir": "checkpoints",
        "submission_path": "submission.csv",
        "num_workers": 0,
        "max_gpus": 1,
        "use_checkpoint": False,
        "results_dir": "results",
    }


def setup_device(config: dict[str, Any] | None = None) -> torch.device:
    """Setup and return the best available device (CUDA/CPU)."""
    local_rank = config.get("local_rank", 0) if config else 0
    is_distributed = config.get("is_distributed", False) if config else False

    if torch.cuda.is_available():
        if is_distributed:
            device = torch.device("cuda", local_rank)
            name = torch.cuda.get_device_name(local_rank)
        else:
            device = torch.device("cuda")
            name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        name = "CPU"

    if not is_distributed or local_rank == 0:
        print(f"  Device: {device} ({name})")
    return device


def make_debug_subset(
    data_dict: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    """Slice data_dict arrays for rapid debug verification."""
    subset_dict = data_dict.copy()
    n_train_total, n_test_total = (
        data_dict["train_past"].shape[0],
        data_dict["test_past"].shape[0],
    )
    pct = config.get("debug_data_pct", 0.01)

    train_size = max(int(n_train_total * pct), config["lookback"] * 5)
    test_size = max(int(n_test_total * pct), 10)

    subset_dict["train_past"] = data_dict["train_past"][-train_size:]
    subset_dict["train_future"] = data_dict["train_future"][-train_size:]
    subset_dict["train_targets"] = data_dict["train_targets"][-train_size:, :2]
    subset_dict["test_past"] = data_dict["test_past"][:test_size]
    subset_dict["test_future"] = data_dict["test_future"][:test_size]
    subset_dict["test_timestamps"] = data_dict["test_timestamps"][:test_size]
    subset_dict["static_matrix"] = data_dict["static_matrix"][:2]
    subset_dict["target_tickers"] = data_dict["target_tickers"][:2]
    subset_dict["n_train"], subset_dict["n_test"] = train_size, test_size

    local_rank = config.get("local_rank", 0)
    is_main_process = not config.get("is_distributed", False) or local_rank == 0
    if is_main_process:
        print(
            f"  [DEBUG] Subset created: {train_size} train, {test_size} test, 2 tickers"
        )
    return subset_dict


def run_experiment(config: dict[str, Any], method: str) -> dict[str, Any]:
    """Run training and inference for a specific ablation method."""
    local_rank = config.get("local_rank", 0)
    is_main_process = not config.get("is_distributed", False) or local_rank == 0

    if is_main_process:
        print(f"\n>>> STARTING ABLATION EXPERIMENT: {method.upper()}")
    device = setup_device(config)

    # 1. Map method to model class
    model_mapping = {
        "full": LSTMAttention,
        "no_attention": LSTMAttention_NoAttention,
        "no_static": LSTMAttention_NoStatic,
    }

    if method not in model_mapping:
        raise ValueError(
            f"Unknown ablation method: {method}. Choices are: {list(model_mapping.keys())}"
        )

    model_class = model_mapping[method]

    # 2. Adjust configs for debug mode if enabled
    if config.get("debug", False):
        config.update(
            {
                "lookback": config.get("debug_lookback", 10),
                "batch_size": config.get("debug_batch_size", 16),
                "max_epochs": config.get("debug_max_epochs", 2),
                "patience": config.get("debug_max_epochs", 2),
            }
        )

    # 3. Load & Preprocess Data
    data_dict = preprocess_data(config["data_dir"], config["lookback"])
    if config.get("debug", False):
        data_dict = make_debug_subset(data_dict, config)

    # 4. Create Dataloaders
    loaders = create_dataloaders(
        data_dict,
        config["lookback"],
        config["batch_size"],
        config["val_split"],
        config.get("num_workers", 0),
        config.get("is_distributed", False),
    )

    # 5. Initialize Model
    model_kwargs = {
        "n_static": data_dict["static_matrix"].shape[1],
        "n_past": len(data_dict["past_cols"]),
        "n_future": len(data_dict["future_cols"]),
        "d_model": config["d_model"],
        "n_lstm_layers": config["n_lstm_layers"],
        "dropout": config["dropout"],
        "lookback": config["lookback"],
        "horizon": config["horizon"],
        "use_checkpoint": config.get("use_checkpoint", False),
    }

    model = model_class(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if is_main_process:
        print(f"  Model: {model_class.__name__} ({n_params:,} params)")

    # 6. Train the Model
    # Save the model and logs with method suffix
    model_name = f"lstm_attn_{method}"
    history = train_model(
        model=model,
        train_loader=loaders["train_loader"],
        val_loader=loaders["val_loader"],
        config=config,
        device=device,
        save_dir=config["save_dir"],
        model_name=model_name,
    )

    # 7. Post-training Steps (Plotting & Inference)
    if is_main_process:
        # Plot and save history with method suffix
        plot_path = os.path.join(config["save_dir"], f"{model_name}_history.png")
        plot_training_history(history, plot_path)

        # Rename metrics.csv to {method}_metrics.csv to prevent overwriting
        default_metrics_path = os.path.join(config["save_dir"], "metrics.csv")
        named_metrics_path = os.path.join(config["save_dir"], f"{method}_metrics.csv")
        if os.path.exists(default_metrics_path):
            if os.path.exists(named_metrics_path):
                os.remove(named_metrics_path)
            os.rename(default_metrics_path, named_metrics_path)

        # Load best model for inference
        best_model_path = os.path.join(config["save_dir"], f"{model_name}_best.pt")
        model.load_state_dict(torch.load(best_model_path, map_location="cpu"))
        model = model.to(device)

        # Output prediction path with method suffix
        submission_filename = f"submission_{method}.csv"
        if config["debug"]:
            submission_filename = f"debug_submission_{method}.csv"
        submission_path = os.path.join(config["results_dir"], submission_filename)

        print(f"  Running inference, saving predictions to: {submission_path}")
        run_inference(model, data_dict, config, device, submission_path)

        msg = (
            f"\n>>> EXPERIMENT COMPLETE | Best Val RMSE: {history['best_val_rmse']:.6f} | "
            f"Checkpoint: {os.path.basename(best_model_path)} | Submisi: {submission_filename}"
        )
        print(msg)

        # Save config for reproducibility
        config_path = os.path.join(config["save_dir"], f"{method}_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    return history


def ddp_worker(
    local_rank: int, world_size: int, config: dict[str, Any], method: str
) -> None:
    """Worker function for PyTorch DistributedDataParallel (DDP) processes."""
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"  # different port than main.py

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=local_rank, world_size=world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    config_worker = config.copy()
    config_worker["local_rank"] = local_rank
    config_worker["world_size"] = world_size
    config_worker["is_distributed"] = True

    try:
        run_experiment(config_worker, method)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run single ablation experiment for IDX Stock Forecasting",
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["full", "no_attention", "no_static"],
        help="Ablation method to run: 'full', 'no_attention', or 'no_static'",
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config YAML file"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="Path to dataset directory"
    )
    parser.add_argument(
        "--save-dir", type=str, default=None, help="Path to save checkpoints"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument(
        "--workers", type=int, default=None, help="Number of DataLoader workers"
    )
    parser.add_argument(
        "--max-gpus", type=int, default=None, help="Maximum number of GPUs to use"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode with subsetted data for quick verification",
    )

    args = parser.parse_args()

    # 1. Load configuration
    config = load_config(args.config)

    # Normalize method argument
    method = args.method.strip().lower().replace("-", "_")

    # 2. Apply CLI overrides
    cli_map = {
        "data_dir": args.data_dir,
        "save_dir": args.save_dir,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_workers": args.workers,
        "max_gpus": args.max_gpus,
    }

    for k, v in cli_map.items():
        if v is not None:
            config[k] = v

    config["debug"] = args.debug

    # 3. Handle session save directories
    # Use a fixed run session name if running multiple ablations, but by default dynamic timestamp folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"run_{timestamp}"
    if config["debug"]:
        session_name = f"debug_{timestamp}"

    # If save_dir is already a timestamped session, reuse it, otherwise create a new one
    # We check if the last folder in path starts with 'run_' or 'debug_'
    last_folder = os.path.basename(os.path.normpath(config["save_dir"]))
    if not (last_folder.startswith("run_") or last_folder.startswith("debug_")):
        config["save_dir"] = os.path.join(config["save_dir"], session_name)

    os.makedirs(config["save_dir"], exist_ok=True)
    os.makedirs(config["results_dir"], exist_ok=True)

    # 4. Multi-GPU Spawn or Single-Process Run
    max_gpus = config.get("max_gpus", 1)
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_gpus = min(available_gpus, max_gpus)

    if num_gpus > 1:
        import torch.multiprocessing as mp

        mp.spawn(
            ddp_worker, args=(num_gpus, config, method), nprocs=num_gpus, join=True
        )
    else:
        run_experiment(config, method)


if __name__ == "__main__":
    main()
