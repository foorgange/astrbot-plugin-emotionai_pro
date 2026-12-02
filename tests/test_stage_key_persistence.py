# tests/test_stage_key_persistence.py
"""关系阶段「存 key 而不是显示名」的回归测试（v4.3.0）

## 背景（线上实测）

存档过去只存中文显示名。用户第二次自定义阶段名之后，上一轮用的自定义名
（例如某个早已不存在的旧名字）既不是「当前生效名」也不是「出厂默认名」，
`normalize_stage_name()` 认不出来 → 每次从磁盘加载都按 favor 重定阶段并
逐条告警。

更糟的是启动预热（`RankingManager.warm_cache` 会取 5/10/20 × 升降序共 6 次
排行）把全部存档**重复解析 6 次**，每条都同步写一行日志；线上 watchdog
抓到的 30 秒事件循环阻塞就卡在 `models.py` 的 logger 调用里。

## 本文件锁死的事

A. `to_dict` 写 `relationship_stage_key`；`from_dict` **优先按 key 还原**，
   显示名只作旧存档兜底；
B. 旧存档在首次加载时被一次性补写 key，且迁移幂等（第二次加载不再写盘）；
C. 修复日志打印**原始脏值**，不是修复后的目标值。
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.astrbot_stub  # noqa: F401
import tests.bootstrap  # noqa: F401

from astrbot.api import logger as stub_logger  # noqa: E402

from emotionai_pro.models import EnhancedEmotionalState  # noqa: E402
from emotionai_pro.stage_names import (  # noqa: E402
    configure_stage_names,
    reset_stage_names,
)
from emotionai_pro.storage import UserStateRepository  # noqa: E402

CUSTOM_NAMES = {
    "初识期": "初见", "深化期": "熟络",
    "承诺期": "知己", "共生期": "同行",
    "冷淡期": "有点冷", "反感期": "看不顺眼", "敌对期": "翻脸",
}


def _state(favor=0, intimacy=0, stage="知己"):
    state = EnhancedEmotionalState(user_key="u1", favor=favor, intimacy=intimacy)
    state.relationship_stage = stage
    return state


class _StageCase(unittest.TestCase):
    def setUp(self):
        configure_stage_names(dict(CUSTOM_NAMES))
        stub_logger.clear()

    def tearDown(self):
        reset_stage_names()


class TestKeyRoundTrip(_StageCase):
    """A：写入 key / 按 key 还原"""

    def test_to_dict_writes_key_matching_display_name(self):
        payload = _state(120, 60, "知己").to_dict()
        self.assertEqual(payload["relationship_stage"], "知己")
        self.assertEqual(payload["relationship_stage_key"], "COMMITMENT")

    def test_from_dict_restores_by_key_not_display_name(self):
        """显示名是上一轮的自定义名（已不可识别）时，仍按 key 还原

        这是线上「二次改名把用户阶段弄丢」的直接复现：没有 key 时
        `normalize_stage_name` 返回 None，阶段会被按 favor 重定。
        """
        payload = {
            "user_key": "u1", "favor": 120, "intimacy": 60,
            "relationship_stage": "上一轮的旧名",
            "relationship_stage_key": "COMMITMENT",
        }
        loaded = EnhancedEmotionalState.from_dict(payload)
        self.assertEqual(loaded.relationship_stage, "知己")

    def test_legacy_record_without_key_still_normalizes(self):
        """旧存档没有 key 时，出厂默认名仍能被归一化到当前生效名"""
        payload = {
            "user_key": "u1", "favor": 120, "intimacy": 60,
            "relationship_stage": "承诺期",
        }
        loaded = EnhancedEmotionalState.from_dict(payload)
        self.assertEqual(loaded.relationship_stage, "知己")

    def test_key_wins_over_conflicting_display_name(self):
        """key 与显示名冲突时以 key 为准，且不产生告警"""
        payload = {
            "user_key": "u1", "favor": 120, "intimacy": 60,
            "relationship_stage": "初见",
            "relationship_stage_key": "COMMITMENT",
        }
        loaded = EnhancedEmotionalState.from_dict(payload)
        self.assertEqual(loaded.relationship_stage, "知己")
        self.assertEqual(stub_logger.texts("warning"), [])


class TestRepairLogMessage(_StageCase):
    """C：修复日志必须打印原始脏值"""

    def test_repair_log_prints_original_value(self):
        EnhancedEmotionalState.from_dict({
            "user_key": "u9", "favor": -5, "intimacy": 0,
            "relationship_stage": "老名字",
        })
        warnings = stub_logger.texts("warning")
        self.assertEqual(len(warnings), 1, f"期望一条告警，实际: {warnings}")
        self.assertIn("老名字", warnings[0], "日志没打印原始脏值")
        self.assertIn("有点冷", warnings[0], "日志没打印修复目标")

    def test_rename_sync_log_prints_original_value(self):
        EnhancedEmotionalState.from_dict({
            "user_key": "u9", "favor": 10, "intimacy": 5,
            "relationship_stage": "初识期",   # 出厂默认名，改过名后要同步
        })
        infos = [t for t in stub_logger.texts("info") if "同步为新名称" in t]
        self.assertEqual(len(infos), 1, f"期望一条同步日志，实际: {stub_logger.texts()}")
        self.assertIn("初识期", infos[0])
        self.assertIn("初见", infos[0])


class TestRepairPreservesStageKey(_StageCase):
    """损坏修复必须优先保留原始合法 key，不能被显示名覆盖。"""

    def test_valid_key_survives_bad_display_name_and_other_damage(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        repo = UserStateRepository(Path(self._tmp.name))
        payload = _state(120, 60, "知己").to_dict()
        payload["relationship_stage"] = "损坏的显示名"
        payload["stats"] = None
        repo._user_data = {"u1": payload}
        repo._loaded = True

        loaded = asyncio.run(repo.get_user_state("u1"))

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.relationship_stage, "知己")
        self.assertEqual(loaded.to_dict()["relationship_stage_key"], "COMMITMENT")


class TestLegacyMigration(_StageCase):
    """B：旧存档一次性补 key，且幂等"""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()
        super().tearDown()

    def _seed(self, records):
        (self.dir / "user_emotion_data.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _read(self):
        return json.loads(
            (self.dir / "user_emotion_data.json").read_text(encoding="utf-8")
        )

    def test_load_backfills_key_for_legacy_records(self):
        self._seed({
            "u1": {"user_key": "u1", "favor": 120, "intimacy": 60,
                   "relationship_stage": "承诺期"},
            "u2": {"user_key": "u2", "favor": -5, "intimacy": 0,
                   "relationship_stage": "老名字"},
        })

        repo = UserStateRepository(self.dir)
        asyncio.run(repo.load_all_data())

        data = self._read()
        self.assertEqual(data["u1"]["relationship_stage_key"], "COMMITMENT")
        self.assertEqual(data["u1"]["relationship_stage"], "知己")
        # 无法识别的旧名按 favor 修复（负好感落在冷淡期），并写入 key
        self.assertEqual(data["u2"]["relationship_stage_key"], "COLD")
        self.assertEqual(data["u2"]["relationship_stage"], "有点冷")

    def test_migration_is_idempotent(self):
        self._seed({
            "u1": {"user_key": "u1", "favor": 120, "intimacy": 60,
                   "relationship_stage": "承诺期"},
        })
        asyncio.run(UserStateRepository(self.dir).load_all_data())
        first = self._read()

        # 新进程（新 repo）再加载：全部都有 key 了，不应再改写文件
        before = (self.dir / "user_emotion_data.json").read_bytes()
        stub_logger.clear()
        asyncio.run(UserStateRepository(self.dir).load_all_data())
        after = (self.dir / "user_emotion_data.json").read_bytes()

        self.assertEqual(first, json.loads(before.decode("utf-8")))
        self.assertEqual(before, after, "第二次加载不应再写盘")
        self.assertFalse(
            any("阶段键迁移" in t for t in stub_logger.texts()),
            "没有可迁移记录时不该再打迁移日志",
        )


if __name__ == "__main__":
    unittest.main()
