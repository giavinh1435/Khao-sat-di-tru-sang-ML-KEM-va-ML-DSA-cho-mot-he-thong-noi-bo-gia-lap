import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import torch


def sigmoid(z: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def compute_core_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    target_fpr: float = 0.01,
):
  auroc = roc_auc_score(y_true, y_prob)
  auprc = average_precision_score(y_true, y_prob)
  y_pred = (y_prob >= threshold).astype(int)
  acc_default = accuracy_score(y_true, y_pred)

  fpr, tpr, ths = roc_curve(y_true, y_prob)
  idx = np.where(fpr <= target_fpr)[0][-1]
  th_fpr = ths[idx]
  acc_at_fpr = accuracy_score(y_true, (y_prob >= th_fpr).astype(int))
  cm = confusion_matrix(y_true, y_pred)

  return {
      "AUROC": float(auroc),
      "AUPRC": float(auprc),
      "ACC@0.5": float(acc_default),
      f"ACC@FPR={int(target_fpr*100)}%": float(acc_at_fpr),
      "Brier": float(brier_score_loss(y_true, y_prob)),
      "ConfusionMatrix": cm,
  }


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
  bins = np.linspace(0.0, 1.0, n_bins + 1)
  ece = 0.0
  n = len(y_true)
  for i in range(n_bins):
    mask = (y_prob >= bins[i]) & (
        y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1]
    )
    if np.any(mask):
      ece += (np.sum(mask) / n) * abs(
          np.mean(y_true[mask]) - np.mean(y_prob[mask])
      )
  return float(ece)


def fit_temperature_scaling(
    val_logits: np.ndarray, val_labels: np.ndarray
) -> float:
  """Tối ưu tham số T > 0 trên tập kiểm định để hiệu chuẩn xác suất."""

  def nll(T):
    t = max(T[0], 1e-3)
    p = np.clip(sigmoid(val_logits / t), 1e-7, 1 - 1e-7)
    return -np.mean(val_labels * np.log(p) + (1 - val_labels) * np.log(1 - p))

  res = minimize(nll, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B")
  return float(res.x[0])


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric_fn=roc_auc_score,
    n_boot: int = 1000,
    seed: int = 42,
):
  """Kiểm định Bootstrap ghép cặp: delta = metric(A) - metric(B)."""
  rng = np.random.default_rng(seed)
  n = len(y_true)
  deltas = []
  for _ in range(n_boot):
    idx = rng.integers(0, n, size=n)
    if len(np.unique(y_true[idx])) < 2:
      continue
    deltas.append(metric_fn(y_true[idx], prob_a[idx]) - metric_fn(y_true[idx], prob_b[idx]))
  deltas = np.array(deltas)
  ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
  p_value = 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
  return {
      "mean_delta": float(np.mean(deltas)),
      "ci_95": (float(ci_low), float(ci_high)),
      "p_value": float(min(p_value, 1.0)),
  }


def decision_curve_analysis(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
):
  """Tính đường cong Lợi ích ròng (Net Benefit) cho DCA."""
  n = len(y_true)
  net_benefits = []
  for pt in thresholds:
    pred = (y_prob >= pt).astype(int)
    tp = np.sum((pred == 1) & (y_true == 1))
    fp = np.sum((pred == 1) & (y_true == 0))
    nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
    net_benefits.append(nb)
  return np.array(net_benefits)


def occlusion_sensitivity(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    window_size: int = 2,
    device: str = "cpu",
):
  """Đánh giá mức sụt giảm AUROC khi che khuất từng nhóm đặc trưng."""
  model.eval()
  with torch.no_grad():
    base_logits = (
        model(torch.tensor(X_test, dtype=torch.float32, device=device))
        .cpu()
        .numpy()
    )
  base_auroc = roc_auc_score(y_test, sigmoid(base_logits))

  drops = []
  n_features = X_test.shape[1]
  for start in range(0, n_features, window_size):
    end = min(start + window_size, n_features)
    X_occ = X_test.copy()
    X_occ[:, start:end] = 0.0
    with torch.no_grad():
      occ_logits = (
          model(torch.tensor(X_occ, dtype=torch.float32, device=device))
          .cpu()
          .numpy()
      )
    occ_auroc = roc_auc_score(y_test, sigmoid(occ_logits))
    drops.append((f"f{start:02d}-f{end-1:02d}", float(base_auroc - occ_auroc)))
  return drops
