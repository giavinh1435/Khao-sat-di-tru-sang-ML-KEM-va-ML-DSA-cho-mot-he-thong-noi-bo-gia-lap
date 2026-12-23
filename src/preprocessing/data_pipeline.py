import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def generate_synthetic_pqc_dataset(
    n_samples: int = 10000, n_features: int = 32, seed: int = 42
):
  """Sinh dữ liệu mô phỏng dấu vết kênh kề & độ trễ Hybrid TLS 1.3 (ML-KEM, ML-DSA, Falcon)."""
  rng = np.random.default_rng(seed)
  n_sessions = n_samples // 5
  session_ids = np.repeat(np.arange(n_sessions), 5)
  rng.shuffle(session_ids)

  # Tỷ lệ phiên bất thường ~12%
  y = rng.binomial(1, 0.12, size=n_samples)
  X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))

  # Tạo tín hiệu đặc trưng (giả lập biến thiên NTT / độ trễ Encaps-Decaps)
  signal_idx = [2, 3, 4, 10, 11, 15]
  X[y == 1][:, signal_idx] += rng.normal(1.2, 0.4, size=(y.sum(), len(signal_idx)))
  # Hiệu ứng tương tác phi tuyến cho chuỗi kênh kề
  X[y == 1, 5] += np.sin(X[y == 1, 2]) * 0.9

  feature_names = [f"trace_f{i:02d}" for i in range(n_features)]
  df = pd.DataFrame(X, columns=feature_names)
  df["session_id"] = session_ids
  df["label"] = y
  return df, feature_names


def split_train_test_by_session(
    df: pd.DataFrame, feature_names: list, test_size: int = 3000, seed: int = 42
):
  """Phân tách độc lập theo cấp độ phiên để tránh rò rỉ dữ liệu."""
  sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
  train_idx, test_idx = next(
      sgkf.split(df[feature_names], df["label"], groups=df["session_id"])
  )

  train_df = df.iloc[train_idx].reset_index(drop=True)
  test_df = df.iloc[test_idx].reset_index(drop=True)
  if len(test_df) > test_size:
    test_df = test_df.iloc[:test_size].reset_index(drop=True)
  return train_df, test_df


def fit_transform_zscore(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray = None
):
  """Chỉ fit StandardScaler trên tập huấn luyện (ngăn data leakage)."""
  scaler = StandardScaler()
  X_train_s = scaler.fit_transform(X_train)
  X_val_s = scaler.transform(X_val)
  if X_test is not None:
    return X_train_s, X_val_s, scaler.transform(X_test), scaler
  return X_train_s, X_val_s, scaler
