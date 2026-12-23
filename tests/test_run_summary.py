"""run 汇总语义：交付"搜索过程中最好的一轮"，而非末轮。

复现并锁定两个修复：
1. summary["plan"] 取 best_plan（之前三元表达式恒为 final_plan，best_plan 是死代码）；
2. db.save_run 的 best_metric 列存真正的最佳指标（之前误存 final_metric）。
"""
from __future__ import annotations

import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from autolab import config
from autolab.agent import graph
from autolab.schemas import TaskSpec


def _result(mean: float, train: float) -> dict:
    return {
        "status": "ok",
        "metrics": {"accuracy": {"name": "accuracy", "mean": mean, "std": 0.01, "values": [mean], "n": 5}},
        "train_metric": train,
        "holdout": None,
        "seconds": 0.1,
        "error": "",
    }


class BestRoundDeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="autolab_best_"))
        cls._patches = [
            mock.patch.object(config, "TRACE_DIR", cls.tmpdir / "traces"),
            mock.patch.object(config, "REPORT_DIR", cls.tmpdir / "reports"),
            mock.patch.object(config, "DB_PATH", cls.tmpdir / "autolab_test.sqlite3"),
        ]
        for patch in cls._patches:
            patch.start()
        raw = config.load_task_config("t1_demo")  # 合成数据，无需预先下载 data/
        raw["threshold"] = 0.99  # 抬高阈值，保证没有一轮达标，逼出"最佳轮≠末轮"
        cls.task = TaskSpec.from_dict(raw).validate()

    @classmethod
    def tearDownClass(cls) -> None:
        for patch in cls._patches:
            patch.stop()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_best_round_is_delivered_when_it_is_not_the_last(self) -> None:
        # 第 2 轮最好（0.86），第 3 轮回退到 0.82；都未达 0.99 阈值
        scores = [0.80, 0.86, 0.82]
        seen_plan_ids: list[str] = []

        def fake_execute(plan, task, run_id, round_idx):
            seen_plan_ids.append(plan.plan_id)
            return _result(scores[round_idx - 1], scores[round_idx - 1] + 0.05)

        saved_runs: list[dict] = []

        with mock.patch.object(graph, "execute_plan", side_effect=fake_execute), mock.patch.object(
            graph.db, "save_run", side_effect=lambda run: saved_runs.append(run)
        ), mock.patch.object(graph, "export_bundle", return_value={}), mock.patch.object(
            graph, "env_info", return_value={}
        ):
            summary = graph.run_agent(
                self.task,
                use_llm=False,
                max_rounds=3,
                recipe_lookup=False,
                transfer_lookup=False,
            )

        self.assertEqual(summary["best_metric"], 0.86)
        self.assertEqual(summary["final_metric"], 0.82)
        # 交付的是第 2 轮（最佳轮）的方案，而不是第 3 轮
        self.assertEqual(summary["plan"]["plan_id"], seen_plan_ids[1])
        self.assertTrue(saved_runs, "应落库一次 run 记录")
        self.assertEqual(saved_runs[-1]["best_metric"], 0.86)
        self.assertEqual(saved_runs[-1]["plan"]["plan_id"], seen_plan_ids[1])


if __name__ == "__main__":
    unittest.main()
