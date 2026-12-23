from pathlib import Path
import sys

# Thêm thư mục gốc vào sys.path để import ổn định
sys.path.append(str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics_and_stats import (
    compute_core_metrics,
    compute_ece,
    decision_curve_analysis,
    fit_temperature_scaling,
    occlusion_sensitivity,
    paired_bootstrap_delta,
    sigmoid,
)
from src.models.architectures import CNNTransformerDetector, build_xgboost_baseline
from src.preprocessing.data_pipeline import (
    fit_transform_zscore,
    generate_synthetic_pqc_dataset,
    split_train_test_by_session,
)


def train_cnn_transformer(
    X_train, y_train, X_val, y_val, epochs=15, batch_size=64, lr=1e-3, seed=42
):
  torch.manual_seed(seed)
  np.random.seed(seed)
  device = "cuda" if torch.cuda.is_available() else "cpu"

  model = CNNTransformerDetector(input_dim=X_train.shape[1]).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
  criterion = nn.BCEWithLogitsLoss()

  ds = TensorDataset(
      torch.tensor(X_train, dtype=torch.float32),
      torch.tensor(y_train, dtype=torch.float32),
  )
  loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

  for _ in range(epochs):
    model.train()
    for bx, by in loader:
      bx, by = bx.to(device), by.to(device)
      optimizer.zero_grad()
      loss = criterion(model(bx), by)
      loss.backward()
      optimizer.step()

  model.eval()
  with torch.no_grad():
    val_logits = (
        model(torch.tensor(X_val, dtype=torch.float32, device=device))
        .cpu()
        .numpy()
    )
  return model, val_logits, device


def main():
  out_fig = Path("results/figures")
  out_tab = Path("results/tables")
  out_fig.mkdir(parents=True, exist_ok=True)
  out_tab.mkdir(parents=True, exist_ok=True)

  # 1. Dữ liệu & chống rò rỉ
  df, features = generate_synthetic_pqc_dataset(
      n_samples=10000, n_features=32, seed=42
  )
  train_df, test_df = split_train_test_by_session(
      df, features, test_size=3000, seed=42
  )

  # Chia train/val nội bộ (80/20)
  cut = int(len(train_df) * 0.8)
  X_tr, y_tr = train_df[features].values[:cut], train_df["label"].values[:cut]
  X_val, y_val = train_df[features].values[cut:], train_df["label"].values[cut:]
  X_te, y_te = test_df[features].values, test_df["label"].values

  X_tr_s, X_val_s, X_te_s, _ = fit_transform_zscore(X_tr, X_val, X_te)

  # 2. Chạy baseline XGBoost
  xgb = build_xgboost_baseline(seed=42)
  xgb.fit(X_tr_s, y_tr)
  xgb_prob = xgb.predict_proba(X_te_s)[:, 1]
  xgb_metrics = compute_core_metrics(y_te, xgb_prob)

  # 3. Huấn luyện CNN-Transformer
  model, val_logits, device = train_cnn_transformer(
      X_tr_s, y_tr, X_val_s, y_val, epochs=15, seed=42
  )
  with torch.no_grad():
    test_logits = (
        model(torch.tensor(X_te_s, dtype=torch.float32, device=device))
        .cpu()
        .numpy()
    )

  raw_prob = sigmoid(test_logits)
  ece_before = compute_ece(y_te, raw_prob)

  # 4. Hiệu chuẩn nhiệt độ (Temperature Scaling)
  T = fit_temperature_scaling(val_logits, y_val)
  cal_prob = sigmoid(test_logits / T)
  ece_after = compute_ece(y_te, cal_prob)
  dl_metrics = compute_core_metrics(y_te, cal_prob)

  # 5. Bootstrap ghép cặp
  boot = paired_bootstrap_delta(
      y_te, cal_prob, xgb_prob, metric_fn=roc_auc_score, n_boot=500, seed=42
  )

  # 6. Lưu bảng kết quả
  summary = pd.DataFrame([
      {
          "Model": "XGBoost (Baseline)",
          "AUROC": xgb_metrics["AUROC"],
          "AUPRC": xgb_metrics["AUPRC"],
          "ACC@0.5": xgb_metrics["ACC@0.5"],
          "ECE": compute_ece(y_te, xgb_prob),
      },
      {
          "Model": "CNN-Transformer (Calibrated)",
          "AUROC": dl_metrics["AUROC"],
          "AUPRC": dl_metrics["AUPRC"],
          "ACC@0.5": dl_metrics["ACC@0.5"],
          "ECE": ece_after,
      },
  ])
  summary.to_csv(out_tab / "model_comparison.csv", index=False)

  print("\n=== KẾT QUẢ SO SÁNH ===")
  print(summary.to_string(index=False))
  print(
      f"\nTemperature T = {T:.3f} | ECE trước: {ece_before:.4f} -> sau:"
      f" {ece_after:.4f}"
  )
  print(
      f"Paired Bootstrap ΔAUROC: {boot['mean_delta']:.4f} | 95% CI:"
      f" {boot['ci_95']} | p = {boot['p_value']:.4f}"
  )

  # 7. Xuất biểu đồ ROC & Ma trận nhầm lẫn
  fpr_x, tpr_x, _ = roc_curve(y_te, xgb_prob)
  fpr_d, tpr_d, _ = roc_curve(y_te, cal_prob)
  plt.figure(figsize=(6, 5))
  plt.plot(fpr_x, tpr_x, label=f"XGBoost (AUROC={xgb_metrics['AUROC']:.3f})")
  plt.plot(
      fpr_d, tpr_d, label=f"CNN-Transformer (AUROC={dl_metrics['AUROC']:.3f})"
  )
  plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
  plt.xlabel("False Positive Rate")
  plt.ylabel("True Positive Rate")
  plt.title("ROC Curve — PQC Side-Channel Anomaly Detection")
  plt.legend()
  plt.tight_layout()
  plt.savefig(out_fig / "roc_curve.png", dpi=200)
  plt.close()

  disp = ConfusionMatrixDisplay(confusion_matrix=dl_metrics["ConfusionMatrix"])
  disp.plot(cmap="Blues")
  plt.title("Confusion Matrix — CNN-Transformer")
  plt.tight_layout()
  plt.savefig(out_fig / "confusion_matrix.png", dpi=200)
  plt.close()

  # 8. Xuất biểu đồ DCA
  ths = np.linspace(0.05, 0.85, 40)
  nb_xgb = decision_curve_analysis(y_te, xgb_prob, ths)
  nb_dl = decision_curve_analysis(y_te, cal_prob, ths)
  prev = np.mean(y_te)
  nb_all = prev - (1 - prev) * (ths / (1 - ths))
  plt.figure(figsize=(6, 5))
  plt.plot(ths, nb_dl, label="CNN-Transformer")
  plt.plot(ths, nb_xgb, label="XGBoost")
  plt.plot(ths, nb_all, "--", label="Treat All")
  plt.plot(ths, np.zeros_like(ths), ":", label="Treat None")
  plt.ylim(-0.05, prev + 0.05)
  plt.xlabel("Threshold Probability ($p_t$)")
  plt.ylabel("Net Benefit")
  plt.title("Decision-Curve Analysis (DCA)")
  plt.legend()
  plt.tight_layout()
  plt.savefig(out_fig / "dca_curve.png", dpi=200)
  plt.close()

  # 9. Xuất biểu đồ Occlusion
  occ = occlusion_sensitivity(model, X_te_s, y_te, window_size=2, device=device)
  labels, drops = zip(*occ)
  plt.figure(figsize=(10, 4))
  plt.bar(labels, drops, color="steelblue")
  plt.xticks(rotation=45, ha="right")
  plt.ylabel("ΔAUROC Drop")
  plt.title("Occlusion Sensitivity Analysis")
  plt.tight_layout()
  plt.savefig(out_fig / "occlusion_sensitivity.png", dpi=200)
  plt.close()

  print(
      "\nĐã xuất đầy đủ bảng biểu vào results/tables/ và hình ảnh vào"
      " results/figures/!"
  )


if __name__ == "__main__":
  main()
