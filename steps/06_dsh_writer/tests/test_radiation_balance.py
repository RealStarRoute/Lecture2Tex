"""太阳辐射收支只使用原段给出的入射、反射和发射信息。"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import verify_radiation_balance


class RadiationBalanceTest(unittest.TestCase):
    coarse = (r"\tsmarkcopy{1:07:45}{太阳光到达地面的热流密度约为 \(1\,\mathrm{kW/m^2}\)。}"
              r"\tsmarkcopy{1:08:21}{若表面反射率达到 \(99.9\%\)，则被吸收的部分约为 \(10\,\mathrm{W/m^2}\)；"
              r"若该表面的发射率接近 \(1\)，它向外发射的功率可达数百瓦每平方米。}"
              r"\tsmarkcopy{1:08:32}{两者相减，可得到约 \(90\,\mathrm{W/m^2}\) 的净向外散热功率。}")
    exact = (r"入射辐射为 \(750\ \mathrm{W/m^{2}}\)。若不透明表面的反射率为 \(99.6\%\)，"
             r"则吸收约 \(0.03\,\mathrm{kW/m^2}\)，发射功率密度约为 \(180\,\text{W/m^2}\)。"
             r"两者相减，净制冷约为 \(0.15\,\mathrm{kW/m^2}\)。")

    def test_power_scale_alone_does_not_fix_net_flux(self):
        raw = "辐射往往不是主要手段。" + self.coarse + "可见光波段和红外波段的性质不同。"
        fixed = verify_radiation_balance(raw)
        self.assertIn(r"至多约为 \(1\,\mathrm{W/m^2}\)（不透光时取此值）", fixed)
        self.assertIn(r"反射率达到 \(99.9\%\)", fixed)
        self.assertIn(r"发射率接近 \(1\)", fixed)
        self.assertIn("功率密度可达数百瓦每平方米", fixed)
        self.assertIn(r"无法推出约 \(90\,\mathrm{W/m^2}\) 这一净值", fixed)
        self.assertNotIn("100", fixed)
        self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}", raw), re.findall(r"\\tsmarkcopy\{[\d:]+\}", fixed))
        self.assertEqual(fixed.count("{"), fixed.count("}"))
        self.assertEqual(verify_radiation_balance(fixed), fixed)

    def test_rounded_net_is_valid_over_entire_absorption_interval(self):
        raw = (r"入射辐射为 \(2\,\mathrm{kW/m^2}\)，若反射率做到 \(99.99\%\)，"
               r"则被吸收的只有约 \(2\,\mathrm{W/m^2}\)；发射功率约为 \(160\,\mathrm{W/m^2}\)，"
               r"于是可得到约 \(160\,\mathrm{W/m^2}\) 的净制冷功率。")
        fixed = verify_radiation_balance(raw)
        self.assertIn(r"至多约为 \(0.2\,\mathrm{W/m^2}\)", fixed)
        self.assertEqual(fixed.count("160"), 2)
        self.assertEqual(verify_radiation_balance(fixed), fixed)
        for other in (raw.replace("99.99", "99.97").replace("约 \\(2", "约 \\(6"),
                      raw.replace("160", "160.00"), raw.replace("约 \\(160", "约 \\(158", 1),
                      raw.replace("入射", "实测入射"), raw.replace("净制冷", "对流散热")):
            self.assertEqual(verify_radiation_balance(other), other)

    def test_no_timestamp_and_other_irradiance(self):
        raw = (r"太阳辐射为 \(2\,\mathrm{kW/m^2}\)。若不透光材料反射率可达 \(99.99\%\)，"
               r"则吸收约 \(20\,\mathrm{W/m^2}\)，发射功率密度约为数百瓦每平方米。"
               r"二者相减，可得约 \(80\,\mathrm{W/m^2}\) 的净制冷功率密度。")
        fixed = verify_radiation_balance(raw)
        self.assertIn(r"则吸收约 \(0.2\,\mathrm{W/m^2}\)", fixed)
        self.assertIn(r"无法推出约 \(80\,\mathrm{W/m^2}\)", fixed)
        self.assertNotIn("至多", fixed)

    def test_correct_difference_only_for_explicit_opaque_two_term_model(self):
        expected = self.exact.replace("0.03", "0.003").replace("0.15", "0.177")
        self.assertEqual(verify_radiation_balance(self.exact), expected)
        self.assertEqual(verify_radiation_balance(expected), expected)
        for raw in (self.exact.replace("不透明", ""), self.exact.replace("0.15", "0.145"),
                    self.exact.replace("功率密度", "率"), self.exact.replace("相减", "相加"),
                    self.exact.replace("发射功率密度", "吸收功率密度"),
                    self.exact.replace("0.03", "-0.03"), self.exact.replace("750", "150+750"),
                    self.exact.replace("0.15", "0.12~0.15"), self.exact.replace("W/m^2", "W/cm^2")):
            with self.subTest(raw=raw):
                self.assertEqual(verify_radiation_balance(raw), raw)

    def test_preserve_independent_evidence_and_correct_only_absorption(self):
        raw = self.exact.replace("不透明", "").replace("0.15", "0.177")
        self.assertEqual(verify_radiation_balance(raw), raw.replace("0.03", "0.003"))

    def test_unknown_transmittance_requires_bounds_for_both_fluxes(self):
        raw = (r"太阳辐射为 \(800\ \mathrm{W/m^2}\)，若表面反射率做到 \(99.95\%\)，"
               r"则被吸收的功率约为 \(4\ \mathrm{W/m^2}\)；向外发射功率约为 \(70\ \mathrm{W/m^2}\)。"
               r"两者相减，净制冷功率约为 \(66\ \mathrm{W/m^2}\)。")
        fixed = verify_radiation_balance(raw)
        self.assertIn(r"至多约为 \(0.4\ ", fixed)
        self.assertIn(r"至少约为 \(69.6\ ", fixed)
        self.assertEqual(verify_radiation_balance(fixed), fixed)
        for other in (raw.replace("66", "60"), raw.replace("发射功率", "反射功率"),
                      "若有透射。" + raw, raw.replace("两者相减", "另有热源")):
            self.assertEqual(verify_radiation_balance(other), other)

    def test_skip_noncomparable_or_ambiguous_quantities(self):
        for text in ("实测值。", "反例。", "下列说法是否正确？", "需要考虑透射。", "还有对流。",
                     "不同波段。", "仅在可见光下。", r"反射率为 \(85\%\)。", "原文照录。"):
            with self.subTest(lead=text):
                raw = text + self.coarse
                self.assertEqual(verify_radiation_balance(raw), raw)
        for raw in (self.coarse.replace("太阳光", "反射光"), self.coarse.replace("99.9", "99"),
                    self.coarse.replace("数百瓦", "数百千瓦"), self.coarse.replace("数百瓦", "一百瓦"),
                    self.coarse.replace("99.9", "100"), self.coarse.replace("99.9", "98.8"),
                    self.coarse.replace("两者相减", "测得"), self.coarse.replace("相减", "相减\n"),
                    self.coarse.replace("数百瓦每平方米", "数百瓦每平方米，另取热源加热"),
                    self.coarse.replace("90", "-90"), self.coarse.replace("90", "50~90")):
            with self.subTest(raw=raw):
                self.assertEqual(verify_radiation_balance(raw), raw)
