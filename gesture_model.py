"""
Multimodal EMG + IMU Gesture Classification Model & Exact Training Preprocessing.

Preserves the exact trained MultimodalGestureClassifier architecture and weights
from multimodal_gesture_model/multimodal_gesture_model.pth and reproduces the exact
preprocessing pipeline from Untitled54.ipynb:

  EMG preprocessing (Cell 29):
    1. 4th-order Butterworth high-pass filter at 40 Hz (fs = 2000 Hz) via sosfiltfilt
    2. Divide each channel by its training REST noise std:
       [18.2054, 18.9982, 33.1238]

  IMU preprocessing (Cells 63-65 & Cell 86):
    1. Physical units from ESP32 packet (AX..AZ in m/s^2, GX..GZ in rad/s)
    2. Stage 1 dataset normalization (Cells 63-64):
       mean = [-6.8991, 4.6316, 0.0580, -0.0888, 0.0398, 0.0058]
       std  = [ 3.2664, 1.1988, 3.4335,  0.0615, 0.0327, 0.0295]
    3. Stage 2 training-window normalization (Cell 86, loaded from checkpoint):
       (imu_stage1 - ckpt["imu_mean"]) / ckpt["imu_std"]
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.signal import butter, sosfiltfilt

# Add EMG2Pose source code (matches main.py)
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_EMG2POSE_DIR = os.path.join(_PROJECT_DIR, "emg2pose")
if _EMG2POSE_DIR not in sys.path:
    sys.path.insert(0, _EMG2POSE_DIR)

# Exact training preprocessing constants from Untitled54.ipynb
FS = 2000
EMG_HIGHPASS_HZ = 40.0
EMG_HIGHPASS_ORDER = 4

# Cell 29: REST std before normalization for Clean_EMG1, Clean_EMG2, Clean_EMG3
EMG_REST_STD = np.array([18.2054, 18.9982, 33.1238], dtype=np.float64).reshape(3, 1)

# Cells 63-64: Dataset-level IMU normalization applied before windowing
IMU_STAGE1_MEAN = np.array(
    [-6.8991, 4.6316, 0.0580, -0.0888, 0.0398, 0.0058], dtype=np.float64
).reshape(6, 1)
IMU_STAGE1_STD = np.array(
    [3.2664, 1.1988, 3.4335, 0.0615, 0.0327, 0.0295], dtype=np.float64
).reshape(6, 1)


class MultimodalGestureClassifier(nn.Module):
    """Exact trained model architecture (must remain unchanged to match checkpoint)."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()

        self.adapter = nn.Conv1d(3, 16, kernel_size=1)
        self.emg_encoder = encoder

        self.imu_encoder = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.fusion_classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 6),
        )

    def forward(self, emg: torch.Tensor, imu: torch.Tensor) -> torch.Tensor:
        emg = self.adapter(emg)
        emg_features = self.emg_encoder(emg).mean(dim=2)

        imu_features = self.imu_encoder(imu)

        combined = torch.cat([emg_features, imu_features], dim=1)
        return self.fusion_classifier(combined)


class GestureInferenceEngine:
    """Loads the trained checkpoint and runs exact preprocessing + PyTorch inference."""

    def __init__(
        self,
        config_path: str = os.path.join(_PROJECT_DIR, "multimodal_gesture_model", "tds_config.yaml"),
        checkpoint_path: str = os.path.join(_PROJECT_DIR, "multimodal_gesture_model", "multimodal_gesture_model_rest_normalized.pth"),
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_name = os.path.basename(checkpoint_path)

        config = OmegaConf.load(config_path)
        emg_encoder = instantiate(config)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model = MultimodalGestureClassifier(emg_encoder)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Stage-2 IMU normalization from checkpoint (shape (1, 6, 1) -> (6, 1))
        imu_mean = np.asarray(checkpoint["imu_mean"], dtype=np.float64).reshape(6, 1)
        imu_std = np.asarray(checkpoint["imu_std"], dtype=np.float64).reshape(6, 1)
        imu_std = np.where(imu_std == 0, 1.0, imu_std)
        self.ckpt_imu_mean = imu_mean
        self.ckpt_imu_std = imu_std

        self.label_names = list(checkpoint["label_names"])
        self.window_size = int(checkpoint["window_size"])
        self.emg_normalization = checkpoint.get("emg_normalization", "global_rest_std")
        self.imu_direct_norm = bool(checkpoint.get("imu_direct_norm", False))
        self.emg_only = bool(checkpoint.get("emg_only", False))

        if "global_emg_rest_std" in checkpoint:
            self.global_emg_rest_std = np.asarray(
                checkpoint["global_emg_rest_std"], dtype=np.float64
            ).reshape(3, 1)
        else:
            self.global_emg_rest_std = EMG_REST_STD

        # Per-session REST scale for per_trial_rest_std models (matching training floor)
        self.rest_std_floor = float(checkpoint.get("rest_std_floor", 0.5))
        self.emg_rest_scale = np.ones((3, 1), dtype=np.float64)
        self.rest_calibrated = False

        # Exact 4th-order 40 Hz high-pass Butterworth filter (Cell 29)
        self._emg_sos = butter(
            EMG_HIGHPASS_ORDER,
            EMG_HIGHPASS_HZ,
            btype="highpass",
            fs=FS,
            output="sos",
        )

    def _clean_emg_base(self, raw_emg: np.ndarray) -> np.ndarray:
        """Apply 40 Hz high-pass sosfiltfilt + global training REST std division."""
        emg_clean = np.empty_like(raw_emg, dtype=np.float64)
        for ch in range(3):
            filtered = sosfiltfilt(self._emg_sos, raw_emg[ch])
            emg_clean[ch] = filtered / self.global_emg_rest_std[ch, 0]
        return np.nan_to_num(emg_clean, nan=0.0, posinf=0.0, neginf=0.0)

    def calibrate_rest(self, raw_emg: np.ndarray) -> list[float]:
        """Measure per-channel REST std (clamped at >= self.rest_std_floor) to match per_trial_rest_std."""
        if raw_emg.shape != (3, self.window_size):
            raise ValueError(f"Expected EMG shape (3, {self.window_size}), got {raw_emg.shape}")
        base_clean = self._clean_emg_base(raw_emg)
        stds = np.std(base_clean, axis=1, keepdims=True)
        stds = np.where(np.isfinite(stds), stds, 1.0)
        self.emg_rest_scale = np.maximum(stds, self.rest_std_floor)
        self.rest_calibrated = True
        return [round(float(v), 4) for v in self.emg_rest_scale.ravel()]

    def preprocess(
        self,
        raw_emg: np.ndarray,
        phys_imu: np.ndarray,
        imu_valid: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """
        Preprocess synchronized (3, window_size) raw EMG and (6, window_size) physical IMU.
        Returns (emg_tensor, imu_tensor, clean_emg_rms_per_channel).
        """
        if raw_emg.shape != (3, self.window_size):
            raise ValueError(f"Expected EMG shape (3, {self.window_size}), got {raw_emg.shape}")
        if phys_imu.shape != (6, self.window_size):
            raise ValueError(f"Expected IMU shape (6, {self.window_size}), got {phys_imu.shape}")

        # 1. EMG: 40 Hz high-pass sosfiltfilt + REST std normalization (+ per-session REST scale)
        emg_clean = self._clean_emg_base(raw_emg)
        if self.emg_normalization == "per_trial_rest_std":
            emg_clean = emg_clean / self.emg_rest_scale

        emg_rms = np.sqrt(np.mean(emg_clean ** 2, axis=1))

        # 2. IMU normalization (ignored/zeroed when emg_only=True)
        if self.emg_only or not imu_valid:
            imu_norm = np.zeros((6, self.window_size), dtype=np.float64)
        else:
            if self.imu_direct_norm:
                imu_norm = (phys_imu - self.ckpt_imu_mean) / self.ckpt_imu_std
            else:
                imu_stage1 = (phys_imu - IMU_STAGE1_MEAN) / IMU_STAGE1_STD
                imu_norm = (imu_stage1 - self.ckpt_imu_mean) / self.ckpt_imu_std
            imu_norm = np.nan_to_num(imu_norm, nan=0.0, posinf=0.0, neginf=0.0)

        emg_tensor = torch.from_numpy(emg_clean.astype(np.float32)).unsqueeze(0).to(self.device)
        imu_tensor = torch.from_numpy(imu_norm.astype(np.float32)).unsqueeze(0).to(self.device)
        return emg_tensor, imu_tensor, emg_rms

    def predict(
        self,
        raw_emg: np.ndarray,
        phys_imu: np.ndarray,
        imu_valid: bool = True,
    ) -> Dict[str, Any]:
        """Run inference under model.eval() and torch.no_grad()."""
        emg_tensor, imu_tensor, emg_rms = self.preprocess(raw_emg, phys_imu, imu_valid=imu_valid)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(emg_tensor, imu_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs))
        return {
            "gesture": self.label_names[pred_idx],
            "confidence": round(float(probs[pred_idx] * 100.0), 1),
            "probabilities": {
                name: round(float(probs[i] * 100.0), 1)
                for i, name in enumerate(self.label_names)
            },
            "emg_rms": [round(float(v), 3) for v in emg_rms],
        }


if __name__ == "__main__":
    engine = GestureInferenceEngine()
    print(f"Loaded MultimodalGestureClassifier on {engine.device}")
    print(f"Classes ({len(engine.label_names)}): {engine.label_names}")
    print(f"Window size: {engine.window_size}")

    # Smoke test on synthetic flat/noise input
    dummy_emg = np.full((3, engine.window_size), 1720.0, dtype=np.float64) + np.random.normal(0, 15, (3, engine.window_size))
    dummy_imu = np.tile(IMU_STAGE1_MEAN, (1, engine.window_size))
    out = engine.predict(dummy_emg, dummy_imu, imu_valid=True)
    print("Smoke test prediction:", out["gesture"], f"({out['confidence']}%)")
    print("Class probabilities:", out["probabilities"])
