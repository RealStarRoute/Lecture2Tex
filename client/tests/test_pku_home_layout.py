# -*- coding: utf-8 -*-
"""教学网首页课程自动分类、自定义分类增删、手动拖拽移动与回放状态缓存单元测试。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLIENT_DIR = Path(__file__).resolve().parents[1]
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

from app import pku_sync, summarize  # noqa: E402
from app.routes import pku_routes  # noqa: E402


class PkuHomeLayoutTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.vault_root = Path(self.td.name) / "data"
        self.vault_root.mkdir(parents=True)
        self._old_env = os.environ.get("LECTURE_VAULT_DIR")
        os.environ["LECTURE_VAULT_DIR"] = str(self.vault_root)

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("LECTURE_VAULT_DIR", None)
        else:
            os.environ["LECTURE_VAULT_DIR"] = self._old_env
        self.td.cleanup()

    def test_llm_classify_caches_and_respects_manual_override(self):
        courses = [
            {"pku_course_id": "_1_1", "name": "习近平新时代中国特色社会主义思想概论 (26-27学年第1学期)"},
            {"pku_course_id": "_2_1", "name": "信息科学中的物理学（上）"},
            {"pku_course_id": "_3_1", "name": "西方音乐史通识"},
            {"pku_course_id": "_4_1", "name": "网球（初级）"},
        ]
        llm_reply = json.dumps({
            "_1_1": "思政课",
            "_2_1": "专业课",
            "_3_1": "通识课",
            "_4_1": "体育课",
        }, ensure_ascii=False)

        with mock.patch.object(summarize, "resolve_summary_llm", return_value={"api_url": "http://mock"}), \
             mock.patch.object(summarize, "_chat", return_value=llm_reply) as m_chat:
            v1 = pku_sync.classify_home_courses(courses)
            self.assertEqual(m_chat.call_count, 1)
            self.assertTrue(v1["used_llm"])
            self.assertEqual(v1["classified_count"], 4)
            self.assertEqual(v1["course_category"]["_1_1"], "思政课")
            self.assertEqual(v1["course_category"]["_2_1"], "专业课")
            self.assertEqual(v1["course_category"]["_3_1"], "通识课")
            self.assertEqual(v1["course_category"]["_4_1"], "体育课")

            # 第二次直接命中缓存，不再调 LLM
            v2 = pku_sync.classify_home_courses(courses)
            self.assertEqual(m_chat.call_count, 1)
            self.assertEqual(v2["classified_count"], 0)

            # 手动拖拽移动后写入 manual_overrides，即使 force=True 也不覆盖
            pku_sync.add_home_category("双学位")
            moved = pku_sync.move_home_course("_2_1", "双学位")
            self.assertEqual(moved["course_category"]["_2_1"], "双学位")
            self.assertIn("_2_1", moved["manual_overrides"])

            v3 = pku_sync.classify_home_courses(courses, force=True)
            self.assertEqual(v3["course_category"]["_2_1"], "双学位")

    def test_public_courses_correct_old_cache_without_overriding_manual_moves(self):
        names = ["形势与政策（上）", "国家安全学概论", "北京大学本科生军训视频课程",
                 "军事理论", "大学生思想文化素养", "中国近现代史纲要", "马克思主义基本原理",
                 "习概", "思想道德与法治", "毛泽东思想和中国特色社会主义理论体系概论"]
        courses = [{"pku_course_id": str(i), "name": name} for i, name in enumerate(names)]
        pku_sync.save_home_layout({"course_category": {"0": "专业课", "1": "通识课"},
                                   "manual_overrides": ["1"]})
        with mock.patch.object(summarize, "_chat") as chat:
            view = pku_sync.classify_home_courses(courses)
            chat.assert_not_called()
        for i in range(len(names)):
            self.assertEqual(view["course_category"][str(i)], "通识课" if i == 1 else "思政课")
        self.assertFalse(pku_sync._public_politics("中国近现代史专题研究"))

    def test_classification_keeps_replays_and_moves_made_during_request(self):
        def reply(*args):
            pku_sync.update_replay_status({"abc": {"video_count": 3}})
            pku_sync.move_home_course("abc", "通识课")
            return '{"abc":"专业课"}'
        with mock.patch.object(summarize, "resolve_summary_llm", return_value={}), \
                mock.patch.object(summarize, "_chat", side_effect=reply):
            view = pku_sync.classify_home_courses([{"id": "abc", "name": "专题课程"}])
        self.assertTrue(view["replay_status"]["abc"]["has_replay"])
        self.assertEqual(view["course_category"]["abc"], "通识课")

    def test_rule_fallback_when_llm_unavailable(self):
        courses = [
            {"pku_course_id": "_10_1", "name": "马克思主义基本原理"},
            {"pku_course_id": "_11_1", "name": "游泳"},
            {"pku_course_id": "_12_1", "name": "大学英语（四级）"},
            {"pku_course_id": "_13_1", "name": "高等代数（上）"},
        ]
        with mock.patch.object(summarize, "resolve_summary_llm", side_effect=RuntimeError("offline")):
            res = pku_sync.classify_home_courses(courses)
        self.assertFalse(res["used_llm"])
        self.assertEqual(res["course_category"]["_10_1"], "思政课")
        self.assertEqual(res["course_category"]["_11_1"], "体育课")
        self.assertEqual(res["course_category"]["_12_1"], "外语课")
        self.assertEqual(res["course_category"]["_13_1"], "专业课")

    def test_clean_course_name_strips_pku_hyphenated_prefix(self):
        self.assertEqual(
            pku_sync.clean_course_name("26271-00001-00132301-200****100-00-1: 数学分析 (I)"),
            "数学分析 (I)",
        )
        self.assertEqual(
            pku_sync.clean_course_name("26271-s-00607-20260701-2006195036-11: 北京大学本科生军训视频课程"),
            "北京大学本科生军训视频课程",
        )
        self.assertEqual(
            pku_sync.clean_course_name("26271-00041-04130030-w20****109-00-1: 太极拳"),
            "太极拳",
        )

    def test_verified_empty_overrides_old_video_count(self):
        pku_sync.merge_course_payload("_77_1", {
            "videos": [{"video_id": "v1", "title": "旧记录", "play_url": "https://example.com/1"}],
        })
        pku_sync.update_replay_status({"_77_1": {"verified": True, "confirmed_empty": True}})
        status = pku_sync.get_home_layout_view()["replay_status"]["_77_1"]
        self.assertTrue(status["verified"])
        self.assertTrue(status["confirmed_empty"])
        self.assertFalse(status["has_replay"])

    def test_category_add_delete_and_replay_status_merge(self):
        layout = pku_sync.add_home_category("实验课")
        self.assertIn("实验课", layout["categories"])
        # 插入在「其他」之前
        self.assertLess(layout["categories"].index("实验课"), layout["categories"].index("其他"))

        pku_sync.move_home_course("_99_1", "实验课")
        # 默认分类不可删除
        with self.assertRaises(ValueError):
            pku_sync.delete_home_category("专业课")

        # 删除自定义分类后课程安全移回「其他」
        after = pku_sync.delete_home_category("实验课")
        self.assertNotIn("实验课", after["categories"])
        self.assertEqual(after["course_category"]["_99_1"], "其他")

        # 探测回放状态持久化 & 自动融合已同步的 index.json video_count
        pku_sync.update_replay_status({
            "_99_1": {"has_replay": True, "video_count": 6},
            "_98_1": {"has_replay": False, "video_count": 0},
        })
        pku_sync.merge_course_payload("_77_1", {
            "raw_name": "数学分析",
            "videos": [{"video_id": "v1", "title": "第1讲", "play_url": "https://example.com/1"}],
        })
        view = pku_sync.get_home_layout_view()
        self.assertTrue(view["replay_status"]["_99_1"]["has_replay"])
        self.assertFalse(view["replay_status"]["_98_1"]["has_replay"])
        self.assertTrue(view["replay_status"]["_77_1"]["has_replay"])
        self.assertEqual(view["replay_status"]["_77_1"]["video_count"], 1)

    def test_local_home_layout_includes_synced_replays_without_cloud(self):
        pku_sync.merge_course_payload("_77_1", {
            "raw_name": "数学分析",
            "videos": [{"video_id": "v1", "title": "第1讲"}],
        })
        handler = mock.Mock()
        with mock.patch.object(pku_sync.cloud_sync, "cloud_settings") as cloud_settings:
            self.assertTrue(pku_routes.dispatch(
                None, handler, "GET", "/api/pku/home/layout/local", {}, {}, "", True,
            ))
        cloud_settings.assert_not_called()
        handler._json.assert_called_once()
        view = handler._json.call_args.args[0]
        self.assertTrue(view["replay_status"]["_77_1"]["has_replay"])
        self.assertNotIn("cloud_notes", view)


if __name__ == "__main__":
    unittest.main()
