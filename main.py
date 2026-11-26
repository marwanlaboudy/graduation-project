import torch
import torch.nn as nn
import sys
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Add EMG2Pose source code
sys.path.insert(0, "./emg2pose")

# Load configuration
config = OmegaConf.load("multimodal_gesture_model/tds_config.yaml")
emg_encoder = instantiate(config)

# Recreate model architecture
class MultimodalGestureClassifier(nn.Module):
    def __init__(self, encoder):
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
            nn.ReLU()
        )

        self.fusion_classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, emg, imu):
        emg = self.adapter(emg)
        emg_features = self.emg_encoder(emg).mean(dim=2)

        imu_features = self.imu_encoder(imu)

        combined = torch.cat(
            [emg_features, imu_features], dim=1
        )

        return self.fusion_classifier(combined)


# Load saved checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "multimodal_gesture_model/multimodal_gesture_model_rest_normalized.pth",
    map_location=device,
    weights_only=False
)

model = MultimodalGestureClassifier(emg_encoder)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Restore preprocessing information
imu_mean = checkpoint["imu_mean"]
imu_std = checkpoint["imu_std"]
label_names = checkpoint["label_names"]
window_size = checkpoint["window_size"]

print("Model loaded successfully!")
print("Gestures:", label_names)
print("Window size:", window_size)