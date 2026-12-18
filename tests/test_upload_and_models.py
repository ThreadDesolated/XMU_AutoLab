"""新增模型与 CSV 上传的回归测试。"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from autolab import config
from autolab.agent import attributor
from autolab.agent.planner import _MODEL_RATIONALE
from autolab.datasets.upload import create_task_from_upload, safe_filename
from autolab.evaluation.protocol import run_cv
from autolab.sandbox.operators import MODEL_REGISTRY
from autolab.sandbox.validate import validate_plan
from autolab.schemas import ExperimentPlan, TaskSpec, ValidationError

NEW_CLASSIFIERS = ("extra_trees", "gradient_boosting", "knn")
NEW_REGRESSORS = ("extra_trees_regressor", "gradient_boosting_regressor", "knn_regressor")
NEW_MODELS = NEW_CLASSIFIERS + NEW_REGRESSORS


def _classification_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] + 0.3 * rng.normal(size=n) > 0).astype(int)
    df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"])
    df["label"] = np.where(y == 1, "yes", "no")
    return df


def _regression_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(n, 3))
    y = 1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.4 * x[:, 2] + rng.normal(scale=0.2, size=n)
    df = pd.DataFrame(x, columns=["x1", "x2", "x3"])
    df["y"] = np.round(y, 4)
    return df


class NewModelWhitelistTest(unittest.TestCase):
    def setUp(self) -> None:
        self.whitelist = config.load_whitelist()
        self.task = TaskSpec.from_dict(config.load_task_config("t1_demo")).validate()
        self.reg_task = TaskSpec.from_dict(config.load_task_config("t3_timeseries")).validate()

    def test_registry_and_planner_expose_all_new_models(self) -> None:
        self.assertEqual(len(self.whitelist["models"]), 11)
        for kind in NEW_MODELS:
            self.assertIn(kind, MODEL_REGISTRY)
            self.assertIn(kind, self.whitelist["models"])
            self.assertIn(kind, _MODEL_RATIONALE)

    def test_each_new_model_plan_passes_whitelist(self) -> None:
        for kind in NEW_CLASSIFIERS:
            plan = ExperimentPlan(ops=[{"op": "scale_standard", "params": {}}],
                                  model={"kind": kind, "params": {}},
                                  eval={"n_splits": 5, "seed": 42})
            self.assertEqual(validate_plan(plan, self.task, self.whitelist), [], kind)
        for kind in NEW_REGRESSORS:
            plan = ExperimentPlan(ops=[{"op": "scale_standard", "params": {}}],
                                  model={"kind": kind, "params": {}},
                                  eval={"n_splits": 5, "seed": 42})
            self.assertEqual(validate_plan(plan, self.reg_task, self.whitelist), [], kind)

    def test_bad_params_rejected(self) -> None:
        bad = {
            "extra_trees": {"max_depth": 99},
            "gradient_boosting": {"learning_rate": 2.0},
            "knn": {"weights": "triangular"},
        }
        for kind, params in bad.items():
            plan = ExperimentPlan(ops=[], model={"kind": kind, "params": params},
                                  eval={"n_splits": 5, "seed": 42})
            self.assertTrue(validate_plan(plan, self.task, self.whitelist), kind)

    def test_attribute_escalation_recognises_tree_families(self) -> None:
        fix = attributor._capacity_fix("extra_trees", {"max_depth": 10, "n_estimators": 300})
        self.assertEqual(fix["set_model_params"], {"max_depth": 12, "n_estimators": 400})
        fix = attributor._capacity_fix("gradient_boosting_regressor", {"max_depth": 3, "n_estimators": 150},
                                       task_type="regression")
        self.assertEqual(fix["set_model_params"]["max_depth"], 5)
        self.assertEqual(fix["set_model_params"]["n_estimators"], 200)
        self.assertEqual(attributor._regularize_fix("gradient_boosting", {"max_depth": 3})["set_model_params"],
                         {"max_depth": 2})
        self.assertEqual(attributor._timeout_fix("extra_trees_regressor", {"n_estimators": 300})["set_model_params"],
                         {"n_estimators": 150})
        self.assertEqual(attributor._CAPACITY_RANK["extra_trees"], 3)
        self.assertEqual(attributor._CAPACITY_RANK["gradient_boosting"], 4)

    def test_all_new_models_train_and_score(self) -> None:
        clf = _classification_df()
        reg = _regression_df()
        for kind in NEW_CLASSIFIERS:
            plan = ExperimentPlan(ops=[{"op": "scale_standard", "params": {}}],
                                  model={"kind": kind, "params": {}},
                                  eval={"n_splits": 2, "seed": 42})
            result = run_cv(plan, clf, task_type="binary_classification", target="label",
                            metric="accuracy", n_splits=2, seed=42)
            self.assertIn("accuracy", result["metrics"], kind)
            self.assertTrue(0.0 <= result["metrics"]["accuracy"]["mean"] <= 1.0, kind)
        for kind in NEW_REGRESSORS:
            plan = ExperimentPlan(ops=[{"op": "scale_standard", "params": {}}],
                                  model={"kind": kind, "params": {}},
                                  eval={"n_splits": 2, "seed": 42})
            result = run_cv(plan, reg, task_type="regression", target="y", metric="mae",
                            n_splits=2, seed=42)
            self.assertIn("mae", result["metrics"], kind)
            self.assertTrue(result["metrics"]["mae"]["mean"] >= 0.0, kind)


class UploadCsvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autolab_upload_"))
        self.stack = [
            mock.patch.object(config, "UPLOAD_DIR", self.tmp / "uploads"),
            mock.patch.object(config, "UPLOAD_TASK_DIR", self.tmp / "tasks"),
        ]
        for patcher in self.stack:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in self.stack:
            patcher.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_binary_label_inferred_and_saved(self) -> None:
        df = _classification_df()
        res = create_task_from_upload("my data.csv", df.to_csv(index=False))
        task = res["task"]
        self.assertTrue(res["ok"])
        self.assertEqual(task["task_type"], "binary_classification")
        self.assertEqual(task["target"], "label")
        self.assertEqual(task["metric"], "accuracy")
        self.assertTrue(task["higher_is_better"])
        self.assertEqual(task["threshold"], 0.85)
        self.assertTrue(task["uploaded"])
        self.assertTrue((self.tmp / "uploads" / f"{task['task_id']}.csv").is_file())
        saved = json.loads((self.tmp / "tasks" / f"{task['task_id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["task_id"], task["task_id"])
        # 从配置加载时也能找回上传任务
        loaded = TaskSpec.from_dict(config.load_task_config(task["task_id"])).validate()
        self.assertEqual(loaded.target, "label")

    def test_regression_inferred(self) -> None:
        df = _regression_df()
        res = create_task_from_upload("house.csv", df.to_csv(index=False))
        task = res["task"]
        self.assertEqual(task["task_type"], "regression")
        self.assertEqual(task["metric"], "mae")
        self.assertFalse(task["higher_is_better"])
        self.assertEqual(task["n_splits"], 5)

    def test_explicit_target_metric_threshold(self) -> None:
        df = _classification_df()
        df = df.rename(columns={"label": "answer", "x1": "first"})
        res = create_task_from_upload("x.csv", df.to_csv(index=False), target="answer",
                                      metric="f1_macro", threshold=0.6)
        task = res["task"]
        self.assertEqual(task["target"], "answer")
        self.assertEqual(task["metric"], "f1_macro")
        self.assertEqual(task["threshold"], 0.6)

    def test_multiclass_inferred_and_n_splits_capped_by_smallest_class(self) -> None:
        df = pd.DataFrame({"x": np.arange(30, dtype=float), "kind": ["a"] * 15 + ["b"] * 13 + ["c"] * 2})
        res = create_task_from_upload("multi.csv", df.to_csv(index=False))
        task = res["task"]
        self.assertEqual(task["task_type"], "multiclass_classification")
        self.assertEqual(task["n_splits"], 2)

    def test_bad_uploads_raise_chinese_validation_error(self) -> None:
        df = _classification_df()
        cases = [
            ("", "空"),
            ("a,b\n1,2\n3,4\n", "至少需要"),
            (df.to_csv(index=False), "目标列"),
        ]
        for content, keyword in cases:
            with self.assertRaises(ValidationError) as ctx:
                create_task_from_upload("x.csv", content, target="不存在的列" if keyword == "目标列" else "")
            self.assertIn(keyword, str(ctx.exception))
        one_class = pd.DataFrame({"x": range(20), "y": [1] * 20}).to_csv(index=False)
        with self.assertRaises(ValidationError):
            create_task_from_upload("x.csv", one_class)
        reg = pd.DataFrame({"x": range(20), "y": ["a", "b"] * 10}).to_csv(index=False)
        with self.assertRaises(ValidationError):
            create_task_from_upload("x.csv", reg, task_type="regression")
        with self.assertRaises(ValidationError):
            create_task_from_upload("x.txt", df.to_csv(index=False))

    def test_safe_filename_strips_paths(self) -> None:
        self.assertEqual(safe_filename("../../secret.csv"), "secret.csv")
        self.assertTrue(safe_filename("C:\\Users\\me\\我的 数据.csv").endswith(".csv"))
        self.assertNotIn("/", safe_filename("../../a/b.csv"))
        self.assertNotIn("\\", safe_filename("../../a/b.csv"))


class UploadApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            from autolab.serving.server import create_app
            from fastapi.testclient import TestClient
        except ImportError as exc:  # 未安装 Web 依赖时跳过
            raise unittest.SkipTest(str(exc))
        cls._cls_tmp = Path(tempfile.mkdtemp(prefix="autolab_upload_api_"))
        cls._cls_stack = [
            mock.patch.object(config, "UPLOAD_DIR", cls._cls_tmp / "uploads"),
            mock.patch.object(config, "UPLOAD_TASK_DIR", cls._cls_tmp / "tasks"),
            mock.patch.object(config, "DB_PATH", cls._cls_tmp / "test.sqlite3"),
        ]
        for p in cls._cls_stack:
            p.start()
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        for p in cls._cls_stack:
            p.stop()
        shutil.rmtree(cls._cls_tmp, ignore_errors=True)

    def test_openapi_registers_upload_path(self) -> None:
        spec = self.app.openapi()
        self.assertIn("/api/tasks/upload", spec["paths"])
        self.assertIn("CsvUploadRequest", spec["components"]["schemas"])

    def test_upload_then_list_tasks_and_preview(self) -> None:
        df = _classification_df()
        response = self.client.post("/api/tasks/upload", json={"filename": "demo.csv", "content": df.to_csv(index=False)})
        self.assertEqual(response.status_code, 200, response.text[:300])
        body = response.json()
        task_id = body["task"]["task_id"]
        self.assertTrue(task_id.startswith("csv_"))
        names = {t["task_id"] for t in self.client.get("/api/tasks").json()}
        self.assertIn(task_id, names)
        preview = self.client.post("/api/plan/preview", json={"task_id": task_id})
        self.assertEqual(preview.status_code, 200, preview.text[:300])
        plan = preview.json()["plan"]
        self.assertIn("model", plan)
        self.assertEqual(plan.get("source"), "template")

    def test_bad_upload_returns_400(self) -> None:
        response = self.client.post("/api/tasks/upload", json={"filename": "x.csv", "content": "a,b\n1,2\n"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("detail", response.json())


if __name__ == "__main__":
    unittest.main()
