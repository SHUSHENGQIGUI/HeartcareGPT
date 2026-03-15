import os
from typing import List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import utils.my_ecg_process as ecg
from utils.my_config import *
from utils.my_tokenizer import Tokenizer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TRAIN_IDX = 5
VALID_IDX = 6
BATCH_SIZE = 32
NUM_EPOCHS = 50
LAMBDA_RECON = 1.0
LAMBDA_PRED = 0.5
LAMBDA_VQ = 0.25


def split_data(data: np.ndarray, train_ratio: float = 0.8, random_seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    n = data.shape[0]
    indices = np.arange(n)
    rng = np.random.default_rng(random_seed)
    rng.shuffle(indices)

    split_idx = int(n * train_ratio)
    train_indices = indices[:split_idx]
    valid_indices = indices[split_idx:]

    return data[train_indices], data[valid_indices]


def compute_codebook_utility(indices: np.ndarray, residual_levels: int, codebook_size: int) -> List[float]:
    codebook_utility = np.zeros((residual_levels, codebook_size), dtype=np.float32)
    for level in range(residual_levels):
        used = indices[:, :, level].reshape(-1)
        codebook_utility[level, np.unique(used)] = 1

    return [float(np.sum(codebook_utility[i]) / codebook_size * 100.0) for i in range(residual_levels)]


def prepare_data() -> np.ndarray:
    if not os.path.exists(processed_data_path):
        dataset = np.load(full_data_path)
        processed_data = ecg.process_loaded_data(dataset, seq_length, total_length, target_rate)
        np.save(processed_data_path, processed_data)
        return processed_data

    return np.load(processed_data_path)


def build_dataloaders(processed_data: np.ndarray) -> Tuple[TensorDataset, TensorDataset, DataLoader, DataLoader]:
    train, valid = split_data(processed_data, train_ratio=0.8, random_seed=42)

    train_dataset = TensorDataset(torch.tensor(train, dtype=torch.float32))
    valid_dataset = TensorDataset(torch.tensor(valid, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    return train_dataset, valid_dataset, train_loader, valid_loader


def plot_one_figure(
    x: torch.Tensor,
    recon: torch.Tensor,
    pred: torch.Tensor,
    epoch: int,
    plot_type: int,
) -> None:
    x_np = x.detach().cpu().numpy()[0]
    recon_np = recon.detach().cpu().numpy()[0]
    pred_np = pred.detach().cpu().numpy()[0]
    ecg_data = np.hstack([x_np, recon_np, pred_np])

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Helvetica", "DejaVu Serif"],
            "font.weight": "medium",
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "lines.linewidth": 1.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.formatter.use_mathtext": True,
        }
    )

    colors = {
        "original": "#FF8C00",
        "reconstructed": "#00D0A8",
        "predicted": "#9C6ADE",
        "divider": "#2A5DFF",
    }

    def plot_channel(ax: plt.Axes, channel_idx: int) -> None:
        channel_x = x_np[channel_idx]
        channel_recon = recon_np[channel_idx]
        channel_pred = pred_np[channel_idx]

        total_len = len(channel_recon) + len(channel_pred)
        time_axis = np.arange(total_len)

        ax.plot(
            time_axis[: len(channel_x)],
            channel_x[:total_len],
            label="Original",
            color=colors["original"],
            alpha=0.8,
        )
        ax.plot(
            time_axis[: len(channel_recon)],
            channel_recon,
            label="Reconstructed",
            color=colors["reconstructed"],
            alpha=0.8,
        )
        ax.plot(
            time_axis[len(channel_recon) :],
            channel_pred,
            label="Predicted",
            color=colors["predicted"],
            alpha=0.8,
        )

        ax.axvline(x=seq_length, color=colors["divider"], linestyle="--", linewidth=2.5, alpha=0.9)
        ax.text(
            0.02,
            0.9,
            LEAD_NAMES[channel_idx],
            fontsize=16,
            weight="medium",
            transform=ax.transAxes,
            bbox=dict(edgecolor="none", alpha=0),
        )

        if channel_idx == 0:
            ax.legend(loc="lower left", frameon=False, fontsize="small")

        ax.set_ylim(np.min(ecg_data), np.max(ecg_data))
        xticks = np.arange(0, total_len + 1, target_rate)
        ax.set_xticks(xticks)
        ax.set_yticks(np.linspace(np.min(ecg_data), np.max(ecg_data), 8))
        ax.set_yticklabels([])

        if channel_idx % 6 == 5:
            labels = [f"{tick / 250:.2f}" if i % 2 == 0 else "" for i, tick in enumerate(xticks)]
            ax.set_xticklabels(labels)
            ax.set_xlabel("Time (s)", fontweight="medium")
        else:
            ax.set_xticklabels([])

        ax.grid(True, linestyle="-", linewidth=0.8, alpha=0.8)
        ax.set_facecolor("#fdfdfd")

    fig = plt.gcf()
    if plot_type == 1:
        fig.text(0.25, 0.96, f"Train Sample {TRAIN_IDX} (Epoch {epoch})", ha="center", va="center", fontsize=20)
    else:
        fig.text(0.75, 0.96, f"Valid Sample {VALID_IDX} (Epoch {epoch})", ha="center", va="center", fontsize=20)

    for i in range(12):
        row = i % 6
        col = i // 6
        ax = plt.subplot(6, 4, row * 4 + col + plot_type * 2 - 1)
        plot_channel(ax, i)


def plot_signal(
    tokenizer: Tokenizer,
    epoch: int,
    train_dataset: TensorDataset,
    valid_dataset: TensorDataset,
    device: torch.device,
    writer: SummaryWriter,
) -> None:
    x_train = train_dataset[TRAIN_IDX][0].unsqueeze(0).to(device)
    x_valid = valid_dataset[VALID_IDX][0].unsqueeze(0).to(device)

    with torch.no_grad():
        _, _, recon_train, pred_train, _ = tokenizer(x_train[:, :, :seq_length])
        _, _, recon_valid, pred_valid, _ = tokenizer(x_valid[:, :, :seq_length])

    plt.figure(figsize=(24, 18))
    plot_one_figure(x_train, recon_train, pred_train, epoch, plot_type=1)
    plot_one_figure(x_valid, recon_valid, pred_valid, epoch, plot_type=2)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    writer.add_figure(f"ECG/epoch_{epoch + 1}", plt.gcf(), epoch)
    plt.close()


def load_checkpoint_if_exists(
    beat: Tokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
) -> int:
    os.makedirs(beat_ckpt_dir, exist_ok=True)
    ckpt_files = [f for f in os.listdir(beat_ckpt_dir) if f.endswith(".pth")]

    if not ckpt_files:
        print("No checkpoint found, start training from scratch")
        return 0

    ckpt_files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
    latest_ckpt = os.path.join(beat_ckpt_dir, ckpt_files[-1])
    checkpoint = torch.load(latest_ckpt, map_location=device)

    beat.load_state_dict(checkpoint["model_state_dict"], strict=False)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = int(checkpoint["epoch"])
    print(f"Resuming from Epoch {start_epoch + 1}")
    return start_epoch


def train() -> None:
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"PyTorch sees {torch.cuda.device_count()} GPU(s)")

    if torch.cuda.is_available():
        print(f"Current device index: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    processed_data = prepare_data()
    train_dataset, valid_dataset, train_loader, valid_loader = build_dataloaders(processed_data)

    beat = Tokenizer(**signal_cfg).to(device)
    optimizer = torch.optim.AdamW(beat.parameters(), lr=1e-4, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    writer = SummaryWriter(log_dir=f"runs/{beat_dir}")

    start_epoch = load_checkpoint_if_exists(beat, optimizer, scheduler, device)

    for epoch in range(start_epoch, NUM_EPOCHS):
        beat.train()
        train_loss = 0.0
        train_indices = None

        with tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{NUM_EPOCHS}]", unit="batch", dynamic_ncols=True) as tepoch:
            for batch in tepoch:
                x = batch[0].to(device)
                optimizer.zero_grad()

                r_loss, vq_loss, _, pred_sequence, indices = beat(x[:, :, :seq_length])
                p_loss = F.mse_loss(pred_sequence, x[:, :, seq_length : seq_length + pred_sequence.shape[2]])
                loss = LAMBDA_RECON * r_loss + LAMBDA_PRED * p_loss + LAMBDA_VQ * vq_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(beat.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += float(loss.detach().item())
                train_indices = indices.detach().cpu().numpy()
                tepoch.set_postfix(total_loss=float(loss.item()))

        avg_train_loss = train_loss / len(train_loader)
        avg_train_codebook_utility = compute_codebook_utility(train_indices, residual_levels, codebook_size)
        scheduler.step()

        beat.eval()
        valid_loss = 0.0
        valid_indices = None

        with torch.no_grad():
            for batch in valid_loader:
                x = batch[0].to(device)
                r_loss, vq_loss, _, pred_sequence, indices = beat(x[:, :, :seq_length])
                p_loss = F.mse_loss(pred_sequence, x[:, :, seq_length : seq_length + pred_sequence.shape[2]])
                loss = LAMBDA_RECON * r_loss + LAMBDA_PRED * p_loss + LAMBDA_VQ * vq_loss

                valid_loss += float(loss.detach().item())
                valid_indices = indices.detach().cpu().numpy()

        avg_valid_loss = valid_loss / len(valid_loader)
        avg_valid_codebook_utility = compute_codebook_utility(valid_indices, residual_levels, codebook_size)

        writer.add_scalars("Loss/Total", {"Train": avg_train_loss, "Valid": avg_valid_loss}, epoch + 1)
        for i in range(residual_levels):
            writer.add_scalars(
                f"Codebook_Utility/Level_{i + 1}",
                {"Train": avg_train_codebook_utility[i], "Valid": avg_valid_codebook_utility[i]},
                epoch + 1,
            )

        if (epoch + 1) % 5 == 0:
            plot_signal(beat, epoch, train_dataset, valid_dataset, device, writer)
            model = {
                "model_state_dict": beat.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
            }
            torch.save(model, f"{beat_ckpt_dir}/epoch_{epoch + 1}.pth")

    final_model = {
        "model_state_dict": beat.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": NUM_EPOCHS + 1,
    }
    torch.save(final_model, tokenizer_path)
    writer.close()


if __name__ == "__main__":
    train()
