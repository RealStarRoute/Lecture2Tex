"""只移动时序材料的章节边界，不根据成稿里的重合词删段。"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as cw


def sample():
    packets = []
    for n in range(16):
        row = dict(src=f"ocr:B{n:03d}L001", text="一、定义", kind="text", t=n*60)
        speech = dict(src=f"asr:u{n:04d}", text="授课说明"*50, kind="speech", t=n*60+1)
        packets.append(dict(blocks=[row, speech], title="时间", boards=["相同的路径也不能替代原页行号"]))
    # 结论时间偏早，题干、图和追问稍后才出现。中间有一包只有旁白和图。
    packets[7]["blocks"][0].update(src="ocr:B008L003", text="所以结论成立")
    packets[8]["blocks"][0] = dict(src="figure:fig_0007", text="坐标轴", t=480,
                                 kind="figure", image="pictures/graph.png")
    packets[9]["blocks"][0].update(src="ocr:B008L001", text="例2. 设连续函数")
    packets[9]["blocks"].append(dict(src="ocr:B008L004", text="条件改为单调呢？", kind="text", t=549))
    packets[6]["blocks"][0]["text"] = "续前题"
    for n in (8, 9):
        packets[n]["blocks"][1]["text"] = "补充说明"*18
    return packets


RANGES = [(0, 8), (8, 16)]


class PageBoundaryTests(unittest.TestCase):
    def test_move_whole_packets_only(self):
        packets = sample()
        original = deepcopy(packets)
        ranges, owners = cw.align_page_boundaries(packets, RANGES)
        self.assertEqual(ranges, [(0, 10), (10, 16)])
        self.assertEqual(owners, {"B008": 1})
        self.assertEqual(packets, original)
        self.assertEqual("\n".join(cw.packet(packets, a, b) for a,b in ranges),
                         cw.packet(original, 0, 16))
        self.assertEqual(cw.allocate_figures(packets, [dict(image="pictures/graph.png")])[0][0], 8)
        self.assertEqual(cw.align_page_boundaries(packets, ranges)[0], ranges)
        instructions = list(cw._page_instructions(2, owners, cw.packet(packets, 9, 10), ""))
        self.assertIn("B008", instructions[0])
        self.assertEqual(list(cw._page_instructions(2, owners, "", "")), [])

    def test_no_reliable_new_topic_or_unbounded_cost(self):
        for reason in ("answer", "later question", "no heading", "no OCR", "other page", "long"):
            packets = sample()
            first, speech = packets[10]["blocks"]
            if reason == "answer":
                first["text"] = "解：对原方程求导"
                speech["text"] = "接下来" + speech["text"]
            elif reason == "later question":
                packets[8]["blocks"][1]["text"] += "我们看下一道题。"
            elif reason == "no heading":
                first["text"] = "P(x)"
            elif reason == "no OCR":
                first["src"] = "asr:u0060"
            elif reason == "other page":
                first["src"] = "ocr:B008L002"
            else:
                packets[9]["blocks"][1]["text"] *= 8
            with self.subTest(reason=reason):
                self.assertEqual(cw.align_page_boundaries(packets, RANGES), (RANGES, {}))

    def test_left_shift_requires_a_fresh_page(self):
        packets = sample()
        packets[7]["blocks"][0].update(src="ocr:B007L001", text="二、局部极值")
        packets[9]["blocks"][0].update(text="由此可得")
        packets[8]["blocks"].append(dict(src="ocr:B007L002", t=482, kind="text", text="命题"))
        self.assertEqual(cw.align_page_boundaries(packets, RANGES),
                         ([(0, 7), (7, 16)], {"B007": 2}))

    def test_do_not_trust_headings_without_shared_source(self):
        packets = sample()
        packets[7]["blocks"][0].update(src="ocr:B007L001")
        self.assertEqual(cw.align_page_boundaries(packets, RANGES), (RANGES, {}))


class TopicHeadTests(unittest.TestCase):
    def setUp(self):
        self.sections = sample()
        self.sections[7]["blocks"][0]["src"] = "ocr:B007L007"
        self.sections[7]["blocks"].extend([
            dict(src="figure:x", image="x.png", kind="figure", text="轨迹", t=465,
                 anchor_src="ocr:B034L001"),
            dict(src="asr:u01", kind="speech", text="接下来看例题", t=467),
            dict(src="ocr:B034L001", kind="text", text="例：动能变化", t=467),
            dict(src="ocr:B034L002", kind="formula", text=r"$E=\frac{1}{2}mv^2$", t=468),
        ])
        self.sections[8]["blocks"].insert(
            0, dict(src="ocr:B034L003", kind="formula", text="所以有结论", t=480))
        self.report = dict(verified=[dict(section=7, block=5, t=468), dict(section=8, block=0, t=480)],
                           pending=[dict(section=7, block=3, t=467)],
                           references=[dict(section=7, t=467, path="check.png")])

    def run_join(self):
        return cw.join_topic_heads(self.sections, self.report, RANGES, {})

    def test_preserves_anchor_time_order_and_figure(self):
        original = deepcopy((self.sections, self.report))
        out, moved, owners = self.run_join()
        self.assertEqual(owners, {"B034": 2})
        self.assertEqual((self.sections, self.report), original)
        self.assertEqual([id(b) for s in out for b in s["blocks"]],
                         [id(b) for s in self.sections for b in s["blocks"]])
        self.assertEqual(out[8]["blocks"][0]["image"], "x.png")
        self.assertEqual(moved["references"][0]["section"], 8)
        for key in ("verified", "pending"):
            for src, dst in zip(self.report[key], moved[key]):
                self.assertIs(self.sections[src["section"]]["blocks"][src["block"]],
                              out[dst["section"]]["blocks"][dst["block"]])
        self.assertIn("B034", next(cw._page_instructions(1, owners, "", cw.packet(out,8,9))))

    def test_new_page_reuses_whole_equation_not_just_symbol(self):
        row = self.sections[8]["blocks"][0]
        row.update(src="ocr:B035L002", text="$E=mv$")
        self.assertIs(self.run_join()[0], self.sections)
        row["text"] = r"$ E = \frac{1}{2}mv^2 \quad m>0 $"
        self.assertEqual(self.run_join()[2], {"B034": 2})
        # 早先独立出现的定性说明不被移动或标为后章专属。
        self.sections[6]["blocks"].append(dict(src="ocr:B034L004", text="保持运动", kind="text", t=380))
        out, _, owners = self.run_join()
        self.assertEqual(owners, {})
        self.assertIs(out[6], self.sections[6])
        self.assertEqual(out[8]["blocks"][0]["image"], "x.png")

    def test_ambiguous_boundaries_leave_evidence_unchanged(self):
        base = deepcopy((self.sections, self.report))
        for case in ("oversized", "other page", "stale reference", "bad block", "same time", "no title"):
            self.sections, self.report = deepcopy(base)
            last = self.sections[7]["blocks"][-1]
            if case == "oversized":
                last["text"] *= 100
            elif case == "other page":
                last["src"] = "ocr:B001L007"
            elif case == "stale reference":
                self.report["references"][0]["t"] = -1
            elif case == "bad block":
                self.report["pending"][0]["block"] = 77
            elif case == "same time":
                last["t"] = 480
            else:
                self.sections[7]["blocks"][-2]["text"] = "接上题"
            with self.subTest(case=case):
                self.assertEqual(self.run_join(), (self.sections, self.report, {}))
