"""白名单算子与 numpy 基线模型（最小运行依赖：numpy + pandas）。

设计原则：
- 算子全部"只在训练折上拟合"，再 transform 测试折，杜绝泄漏；
- 执行后若仍有非数值列 / 缺失值，直接抛 ValidationError —— 这本身就是可归因的失败信号；
- numpy 模型保证最小依赖即可跑通；scikit-learn 树模型是可选"重型执行内核"，
  只在真实表格任务需要升级模型容量时启用（见 whitelist_ops.json 的 random_forest）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..schemas import ValidationError

try:  # scikit-learn 为可选依赖：缺失时依赖 sklearn 的模型不可用，demo 仍可零依赖运行
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.ensemble import RandomForestRegressor as _SklearnRandomForestRegressor
    from sklearn.ensemble import (
        ExtraTreesClassifier as _SkExtraTreesClassifier,
        ExtraTreesRegressor as _SkExtraTreesRegressor,
        GradientBoostingClassifier as _SkGradientBoostingClassifier,
        GradientBoostingRegressor as _SkGradientBoostingRegressor,
    )
    from sklearn.neighbors import (
        KNeighborsClassifier as _SkKNeighborsClassifier,
        KNeighborsRegressor as _SkKNeighborsRegressor,
    )
except ImportError:  # pragma: no cover - 只可能出现在最小依赖环境
    RandomForestClassifier = None
    _SklearnRandomForestRegressor = None
    _SkExtraTreesClassifier = None
    _SkExtraTreesRegressor = None
    _SkGradientBoostingClassifier = None
    _SkGradientBoostingRegressor = None
    _SkKNeighborsClassifier = None
    _SkKNeighborsRegressor = None

# 由评测协议在切折后处理（需要同时裁剪 X 与 y），Pipeline 中跳过
SKIP_OPS = {"drop_missing_rows"}


def _numeric_cols(frame: pd.DataFrame) -> list[str]:
    return [str(c) for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]


def _non_numeric_cols(frame: pd.DataFrame) -> list[str]:
    return [str(c) for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]


class Pipeline:
    """把方案里的算子列表变成可 fit/transform 的预处理管线。"""

    def __init__(self, ops: list | None):
        self.ops = list(ops or [])
        self.state: dict = {}
        self._fitted_cols: list[str] = []

    # ------------------------------------------------------------------ #
    def fit(self, X) -> "Pipeline":
        frame = pd.DataFrame(X).copy()
        for idx, spec in enumerate(self.ops):
            op = str(spec.get("op", ""))
            if op in SKIP_OPS:
                continue
            frame = self._apply(idx, op, spec.get("params") or {}, frame, fit=True)
        self._fitted_cols = [str(c) for c in frame.columns]
        return self

    def transform(self, X) -> np.ndarray:
        frame = pd.DataFrame(X).copy()
        for idx, spec in enumerate(self.ops):
            op = str(spec.get("op", ""))
            if op in SKIP_OPS:
                continue
            frame = self._apply(idx, op, spec.get("params") or {}, frame, fit=False)
        frame = frame.reindex(columns=self._fitted_cols, fill_value=0.0)
        if frame.isna().any().any():
            bad = [str(c) for c in frame.columns if frame[c].isna().any()][:5]
            raise ValidationError(
                f"算子执行后仍有缺失值（列: {bad}），方案需要补 impute_* 算子"
            )
        return frame.to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------ #
    def _apply(self, idx: int, op: str, params: dict, frame: pd.DataFrame, fit: bool) -> pd.DataFrame:
        key = f"{idx}:{op}"

        if op == "impute_mean":
            cols = _numeric_cols(frame)
            if fit:
                self.state[key] = frame[cols].mean()
            frame[cols] = frame[cols].fillna(self.state[key])
            return frame

        if op == "impute_median":
            cols = _numeric_cols(frame)
            if fit:
                self.state[key] = frame[cols].median()
            frame[cols] = frame[cols].fillna(self.state[key])
            return frame

        if op == "impute_zero":
            frame[_numeric_cols(frame)] = frame[_numeric_cols(frame)].fillna(0.0)
            return frame

        if op == "scale_standard":
            cols = _numeric_cols(frame)
            if fit:
                mean = frame[cols].mean()
                std = frame[cols].std(ddof=0).replace(0.0, 1.0)
                self.state[key] = (mean, std)
            mean, std = self.state[key]
            frame[cols] = (frame[cols] - mean) / std
            return frame

        if op == "onehot":
            max_categories = int(params.get("max_categories", 20))
            if fit:
                mapping: dict[str, list[str]] = {}
                for col in _non_numeric_cols(frame):
                    values = frame[col].astype("object").where(frame[col].notna(), "__nan__").astype(str)
                    mapping[col] = list(values.value_counts().index[:max_categories])
                self.state[key] = mapping
            for col, keep in self.state.get(key, {}).items():
                if col not in frame.columns:
                    continue
                values = frame[col].astype("object").where(frame[col].notna(), "__nan__").astype(str)
                for cat in keep:
                    frame[f"{col}={cat}"] = (values == cat).astype(float)
                frame = frame.drop(columns=[col])
            return frame

        if op == "variance_filter":
            cols = _numeric_cols(frame)
            if fit:
                variances = frame[cols].var(ddof=0)
                threshold = float(params.get("threshold", 0.0))
                self.state[key] = [c for c in cols if float(variances[c]) > threshold]
            frame = frame[self.state[key]]
            return frame

        if op == "log1p":
            for col in _numeric_cols(frame):
                frame[col] = np.log1p(frame[col].clip(lower=0.0))
            return frame

        raise ValidationError(f"未知算子: {op!r}")


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class NearestCentroid:
    """最近质心分类器（刻意设计的弱 baseline）。"""

    def __init__(self, params: dict | None = None):
        self.params = params or {}
        self.classes_: np.ndarray = np.array([])
        self.centroids_: np.ndarray = np.empty((0, 0))

    def fit(self, X, y) -> "NearestCentroid":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        dist = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(dist, axis=1)]


class LogisticGD:
    """numpy 实现的 softmax 逻辑回归（梯度下降 + L2 + balanced 类权重）。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.lr = float(p.get("lr", 0.1))
        self.epochs = int(p.get("epochs", 300))
        self.l2 = float(p.get("l2", 0.001))
        self.class_weight = str(p.get("class_weight", "none"))
        self.classes_: np.ndarray = np.array([])
        self.W_: np.ndarray = np.empty((0, 0))

    def fit(self, X, y) -> "LogisticGD":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        n = len(X)
        self.classes_ = np.unique(y)
        Xb = np.hstack([X, np.ones((n, 1))])
        self.W_ = np.zeros((Xb.shape[1], len(self.classes_)))

        sample_weight = np.ones(n)
        if self.class_weight == "balanced":
            for cls in self.classes_:
                mask = y == cls
                sample_weight[mask] = n / (len(self.classes_) * max(1, int(mask.sum())))

        onehot = (y[:, None] == self.classes_[None, :]).astype(np.float64)
        for _ in range(self.epochs):
            probs = _softmax(Xb @ self.W_)
            grad = Xb.T @ ((probs - onehot) * sample_weight[:, None]) / n
            grad[:-1] += self.l2 * self.W_[:-1]
            self.W_ -= self.lr * grad
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return self.classes_[np.argmax(Xb @ self.W_, axis=1)]

    def predict_proba(self, X) -> np.ndarray:
        """返回每个类别的 softmax 概率（列顺序与 classes_ 一致）。"""
        X = np.asarray(X, dtype=np.float64)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return _softmax(Xb @ self.W_)


class LinearGD:
    """numpy 实现的线性回归（梯度下降 + L2）。
    """

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.lr = float(p.get("lr", 0.05))
        self.epochs = int(p.get("epochs", 300))
        self.l2 = float(p.get("l2", 0.001))
        self.w_: np.ndarray = np.empty(0)
        self.mean_: np.ndarray = np.empty(0)
        self.std_: np.ndarray = np.empty(0)

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit(self, X, y) -> "LinearGD":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        Xs = self._standardize(X)
        Xb = np.hstack([Xs, np.ones((n, 1))])
        self.w_ = np.zeros(Xb.shape[1])
        for _ in range(self.epochs):
            grad = Xb.T @ (Xb @ self.w_ - y) / n
            grad[:-1] += self.l2 * self.w_[:-1]
            self.w_ -= self.lr * grad
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xb = np.hstack([self._standardize(X), np.ones((len(X), 1))])
        return Xb @ self.w_


class RandomForest:
    """sklearn 随机森林分类器（可选依赖 scikit-learn）。

    用途：UCI Adult 这类真实表格任务里，numpy 线性模型上限约 0.845，
    达不到 0.85 阈值；浅层随机森林可稳定到 0.85+，因此把它作为"升级模型容量"动作。
    n_jobs 固定为 1（顺序执行），避免在沙箱子进程/受限环境里创建线程池或管道。
    """

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 300))
        self.max_depth = int(p.get("max_depth", 8))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.class_weight = str(p.get("class_weight", "none"))
        self.model_ = None

    def fit(self, X, y) -> "RandomForest":
        if RandomForestClassifier is None:
            raise ValidationError(
                "random_forest 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced" if self.class_weight == "balanced" else None,
            random_state=42,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("random_forest 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X) -> np.ndarray:
        """返回 sklearn 随机森林的类别概率（列顺序与 classes_ 一致）。"""
        if self.model_ is None:
            raise ValidationError("random_forest 模型尚未训练")
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))


class RandomForestRegressor:
    """sklearn 随机森林回归器（可选依赖 scikit-learn）。

    用途：回归任务里 numpy 线性回归（linear_gd）只能拟合线性关系，遇到非线性/
    特征交互时欠拟合；随机森林回归器可显著降低 MAE/RMSE，作为回归侧"升级模型容量"动作。
    n_jobs 固定为 1（顺序执行），避免在沙箱子进程/受限环境里创建线程池或管道。
    """

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 300))
        self.max_depth = int(p.get("max_depth", 8))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.model_ = None

    def fit(self, X, y) -> "RandomForestRegressor":
        if _SklearnRandomForestRegressor is None:
            raise ValidationError(
                "random_forest_regressor 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SklearnRandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=42,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("random_forest_regressor 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))


class ExtraTrees:
    """sklearn 极端随机树分类器（ExtraTreesClassifier，可选依赖 scikit-learn）。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 300))
        self.max_depth = int(p.get("max_depth", 10))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.class_weight = str(p.get("class_weight", "none"))
        self.model_ = None

    def fit(self, X, y) -> "ExtraTrees":
        if _SkExtraTreesClassifier is None:
            raise ValidationError(
                "extra_trees 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced" if self.class_weight == "balanced" else None,
            random_state=42,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("extra_trees 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("extra_trees 模型尚未训练")
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))


class ExtraTreesRegressor:
    """sklearn 极端随机树回归器（ExtraTreesRegressor，可选依赖 scikit-learn）。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 300))
        self.max_depth = int(p.get("max_depth", 12))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.model_ = None

    def fit(self, X, y) -> "ExtraTreesRegressor":
        if _SkExtraTreesRegressor is None:
            raise ValidationError(
                "extra_trees_regressor 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=42,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("extra_trees_regressor 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))


class GradientBoosting:
    """sklearn 梯度提升分类器（GradientBoostingClassifier，可选依赖 scikit-learn）。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 150))
        self.learning_rate = float(p.get("learning_rate", 0.1))
        self.max_depth = int(p.get("max_depth", 3))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.model_ = None

    def fit(self, X, y) -> "GradientBoosting":
        if _SkGradientBoostingClassifier is None:
            raise ValidationError(
                "gradient_boosting 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkGradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=42,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("gradient_boosting 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("gradient_boosting 模型尚未训练")
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))


class GradientBoostingRegressor:
    """sklearn 梯度提升回归器（GradientBoostingRegressor，可选依赖 scikit-learn）。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_estimators = int(p.get("n_estimators", 150))
        self.learning_rate = float(p.get("learning_rate", 0.1))
        self.max_depth = int(p.get("max_depth", 3))
        self.min_samples_leaf = int(p.get("min_samples_leaf", 1))
        self.model_ = None

    def fit(self, X, y) -> "GradientBoostingRegressor":
        if _SkGradientBoostingRegressor is None:
            raise ValidationError(
                "gradient_boosting_regressor 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkGradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=42,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("gradient_boosting_regressor 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))


class KNN:
    """sklearn K 近邻分类器（KNeighborsClassifier）；对特征量纲敏感，通常配合标准化。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_neighbors = int(p.get("n_neighbors", 5))
        self.weights = str(p.get("weights", "uniform"))
        self.model_ = None

    def fit(self, X, y) -> "KNN":
        if _SkKNeighborsClassifier is None:
            raise ValidationError(
                "knn 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkKNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("knn 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("knn 模型尚未训练")
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))


class KNNRegressor:
    """sklearn K 近邻回归器（KNeighborsRegressor）；对特征量纲敏感，通常配合标准化。"""

    def __init__(self, params: dict | None = None):
        p = params or {}
        self.n_neighbors = int(p.get("n_neighbors", 5))
        self.weights = str(p.get("weights", "uniform"))
        self.model_ = None

    def fit(self, X, y) -> "KNNRegressor":
        if _SkKNeighborsRegressor is None:
            raise ValidationError(
                "knn_regressor 模型依赖 scikit-learn，请先执行 pip install -r requirements.txt"
            )
        self.model_ = _SkKNeighborsRegressor(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            n_jobs=1,
        )
        self.model_.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValidationError("knn_regressor 模型尚未训练")
        return self.model_.predict(np.asarray(X, dtype=np.float64))


MODEL_REGISTRY = {
    "nearest_centroid": NearestCentroid,
    "logistic_gd": LogisticGD,
    "linear_gd": LinearGD,
    "random_forest": RandomForest,
    "random_forest_regressor": RandomForestRegressor,
    "extra_trees": ExtraTrees,
    "extra_trees_regressor": ExtraTreesRegressor,
    "gradient_boosting": GradientBoosting,
    "gradient_boosting_regressor": GradientBoostingRegressor,
    "knn": KNN,
    "knn_regressor": KNNRegressor,
}


def build_model(spec: dict):
    """按方案里的 model 字段实例化模型。"""
    kind = str((spec or {}).get("kind", ""))
    factory = MODEL_REGISTRY.get(kind)
    if factory is None:
        raise ValidationError(f"未知模型: {kind!r}，可用: {list(MODEL_REGISTRY)}")
    return factory((spec or {}).get("params") or {})
