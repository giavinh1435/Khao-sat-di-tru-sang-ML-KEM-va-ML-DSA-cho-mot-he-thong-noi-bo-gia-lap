import torch
import torch.nn as nn
from xgboost import XGBClassifier


def build_xgboost_baseline(seed: int = 42):
  return XGBClassifier(
      n_estimators=200,
      max_depth=4,
      learning_rate=0.05,
      subsample=0.8,
      colsample_bytree=0.8,
      eval_metric="logloss",
      random_state=seed,
      n_jobs=-1,
  )


class CNNTransformerDetector(nn.Module):
  """Kiến trúc lai 1D-CNN + Transformer Encoder phát hiện bất thường kênh kề PQC."""

  def __init__(
      self,
      input_dim: int,
      d_model: int = 64,
      nhead: int = 4,
      num_layers: int = 2,
      dropout: float = 0.2,
  ):
    super().__init__()
    self.conv = nn.Sequential(
        nn.Conv1d(in_channels=1, out_channels=d_model, kernel_size=3, padding=1),
        nn.BatchNorm1d(d_model),
        nn.GELU(),
        nn.Dropout(dropout),
    )
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=d_model * 2,
        dropout=dropout,
        batch_first=True,
    )
    self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    self.head = nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model // 2, 1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (batch, seq_len) -> (batch, 1, seq_len)
    x = x.unsqueeze(1)
    h = self.conv(x)  # (batch, d_model, seq_len)
    h = h.transpose(1, 2)  # (batch, seq_len, d_model)
    h = self.transformer(h)  # (batch, seq_len, d_model)
    pooled = h.mean(dim=1)  # Global average pooling
    logits = self.head(pooled).squeeze(-1)
    return logits
