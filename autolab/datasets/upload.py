"""用户上传 CSV -> 生成可实验的任务配置。

不引入新的 Web 依赖（没有 python-multipart）：前端把文件文本读出来，作为 JSON
字符串 POST 给 /api/tasks/upload。这里用 pandas 解析并做基本校验，成功后在
data/uploads 保存规范化后的 CSV，在 configs/tasks_uploaded 写任务 JSON。
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from .. import config
from ..schemas import TaskSpec, ValidationError, new_id

#: 上传文本上限（字符数，防止超大 JSON 把内存打满）。
MAX_CSV_CHARS = 5_000_000
#: 上传数据的最小行数：5 折交叉验证每折至少 2 行。
MIN_UPLOAD_ROWS = 10
#: 分类任务最多允许的类别数（避免把自由文本高基数列误当成标签）。
MAX_CLASSES = 50


def safe_filename(filename: str) -> str:
    """把用户文件名裁成可展示的短名（不用于落盘路径，落盘名由 task_id 生成）。"""
    base = Path(str(filename or "upload.csv")).name
    base = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base).strip("._")
    return (base or "upload.csv")[:80]


def _read_csv(content: str) -> pd.DataFrame:
    if not isinstance(content, str) or not content.strip():
        raise ValidationError("CSV 内容为空")
    if len(content) > MAX_CSV_CHARS:
        raise ValidationError(f"CSV 文件过大（上限 {MAX_CSV_CHARS // 1000} 千字符）")
    text = content.lstrip("\ufeff")
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:  # noqa: BLE001 - pandas 的解析异常类型很多
        raise ValidationError(f"CSV 解析失败：{exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValidationError("CSV 存在重名列，请先改为唯一列名后重试")
    if any(not c for c in df.columns):
        raise ValidationError("CSV 存在空列名，请补上列名后重试")
    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) < MIN_UPLOAD_ROWS:
        raise ValidationError(f"CSV 至少需要 {MIN_UPLOAD_ROWS} 行有效数据（当前 {len(df)} 行）")
    return df


def _infer_task_type(y: pd.Series, requested: str = "") -> str:
    if requested:
        if requested not in config.SUPPORTED_TASK_TYPES:
            raise ValidationError(
                f"不支持的 task_type: {requested}；可选 {list(config.SUPPORTED_TASK_TYPES)}"
            )
        return requested

    n_unique = int(y.nunique(dropna=True))
    n = max(1, int(y.notna().sum()))
    if pd.api.types.is_numeric_dtype(y):
        if n_unique == 2:
            return "binary_classification"
        if n_unique <= 10 and n_unique <= n * 0.2:
            return "multiclass_classification"
        return "regression"
    return "binary_classification" if n_unique == 2 else "multiclass_classification"


def _default_threshold(metric: str) -> float:
    return {
        "accuracy": 0.85,
        "f1_macro": 0.75,
        "mae": 0.5,
        "rmse": 0.5,
        "r2": 0.5,
    }.get(metric, 0.85)


def create_task_from_upload(
    filename: str,
    content: str,
    *,
    target: str = "",
    task_type: str = "",
    metric: str = "",
    threshold: float | None = None,
) -> dict:
    """解析上传的 CSV，保存数据与任务配置，返回新任务及画像摘要。

    失败抛 `ValidationError`（中文消息，直接给前端展示）。写入的路径由生成的
    `task_id` 决定，用户文件名只用于展示，因此不存在文件名路径穿越。
    """
    clean_name = safe_filename(filename)
    if Path(clean_name).suffix.lower() != ".csv":
        raise ValidationError("目前只支持 .csv 文件")

    df = _read_csv(content)
    columns = [str(c) for c in df.columns]
    target = str(target or "").strip() or columns[-1]
    if target not in columns:
        raise ValidationError(f"目标列 {target!r} 不存在；可用列: {columns[:20]}")
    y = df[target].dropna()
    if len(y) < MIN_UPLOAD_ROWS:
        raise ValidationError(f"目标列 {target!r} 至少需要 {MIN_UPLOAD_ROWS} 个非空值（当前 {len(y)} 个）")
    if int(y.nunique()) < 2:
        raise ValidationError(f"目标列 {target!r} 只有一个取值，无法训练")

    task_type = _infer_task_type(y, str(task_type or "").strip())
    is_classification = task_type != "regression"
    if is_classification:
        n_classes = int(y.nunique())
        if n_classes > MAX_CLASSES:
            raise ValidationError(
                f"目标列类别过多（{n_classes} 类），分类任务最多支持 {MAX_CLASSES} 类；"
                "如果这是回归目标，请把任务类型改为 regression"
            )
        if not pd.api.types.is_numeric_dtype(y) and y.dtype.kind in "OSU":
            # 字符串标签可以训练（分类编码会转成类别 id）；无需额外转换。
            pass
        counts = y.value_counts()
        min_count = int(counts.min())
        if min_count < 2:
            raise ValidationError(
                f"类别 {counts.idxmin()!r} 只有 {min_count} 行，每个类别至少需要 2 行才能做交叉验证"
            )
        n_splits = min(5, min_count)
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValidationError("回归任务的目标列必须是数值类型")
        n_splits = 5 if len(y) >= 10 else max(2, len(y) // 2)

    metric = str(metric or "").strip() or ("accuracy" if is_classification else "mae")
    allowed = config.SUPPORTED_METRICS[task_type]
    if metric not in allowed:
        raise ValidationError(f"{task_type} 只支持指标 {allowed}，收到 {metric!r}")
    higher_is_better = metric not in config.LOWER_IS_BETTER_METRICS
    if threshold is None:
        threshold = _default_threshold(metric)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"threshold 必须是数字，收到 {threshold!r}") from exc

    task_id = new_id("csv")
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    config.UPLOAD_TASK_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.UPLOAD_DIR / f"{task_id}.csv"
    task_path = config.UPLOAD_TASK_DIR / f"{task_id}.json"
    try:
        rel = csv_path.relative_to(config.ROOT).as_posix()
    except ValueError:  # 环境变量把上传目录指到了仓库外
        rel = str(csv_path)

    n = len(df)
    n_features = len(columns) - 1
    task = TaskSpec(
        task_id=task_id,
        name=f"上传数据：{clean_name}（{n} 行 · {n_features} 特征）",
        task_type=task_type,
        data_path=rel,
        target=target,
        metric=metric,
        threshold=threshold,
        higher_is_better=higher_is_better,
        n_splits=n_splits,
        seed=42,
        budget_seconds=120,
        max_rounds=3,
        holdout_ratio=0.0,
        notes=(
            f"来自上传的 CSV（{clean_name}）；自动识别目标列 {target}、任务类型 {task_type}、"
            f"指标 {metric}。默认阈值 {threshold:g}，可在「实验目标」里改阈值/预算/轮数。"
        ),
    ).validate()

    try:
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(df.to_csv(index=False))
        payload = task.to_dict()
        payload["uploaded"] = True
        payload["original_filename"] = clean_name
        with open(task_path, "w", encoding="utf-8") as fh:
            import json

            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except Exception:
        csv_path.unlink(missing_ok=True)
        task_path.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "task": payload,
        "profile": {
            "n_rows": n,
            "n_cols": len(columns),
            "n_features": n_features,
            "target": target,
            "task_type": task_type,
            "metric": metric,
            "threshold": threshold,
            "columns": columns,
        },
    }
