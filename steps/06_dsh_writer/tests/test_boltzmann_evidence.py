"""按本章 OCR 原式保留单态权重和计入简并度的能级占据数。"""
from decimal import localcontext
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import preserve_boltzmann_ratios as preserve


SHEET = r"""本章完整证据（不读取题名和前文摘录）
10.5 formula ocr:B023L002 $\frac{n_2}{n_1} = \frac{Ae^{-E_2/k_{\text{B}}T}}{Ae^{-E_1/k_{\text{B}}T}} = e^{(E_1-E_2)/k_{\text{B}}T}$
10.5 formula ocr:B023L003 $= \exp\{(-10.2 \text{ eV})/(8.617 \times 10^{-5} \text{ eV/K})(300 \text{ K})\}$
10.5 formula ocr:B023L004 $= e^{-395} \approx 0$
11.5 speech asr:u50 千分之三。
12.0 formula ocr:B024L012 $T = 20,000 \text{ K}, k_{\text{B}} T = 1.72 \text{ eV}$
12.0 formula ocr:B024L013 $\frac{n_2}{n_1} = e^{(E_1 - E_2)/k_{\text{B}} T}$
12.0 formula ocr:B024L014 $= e^{-10.2/1.72} \approx 0.003$
END"""
DRAFT = r"""\section{玻尔兹曼分布}
\\[2pt]{\small 图注}
\subsection{能级的相对粒子数}
\[
\frac{n_2}{n_1}=\frac{g_2}{g_1}e^{\frac{E_1-E_2}{k_BT}}.
\]
\tsmarkcopy{1:03}{能级简并度 \(g_1=2\)，\(g_2=8\)，故 \(g_2/g_1=4\)。}

\paragraph{室温 \(T=300\,\mathrm{K}\)。}
\[
\frac{n_2}{n_1}=4e^{-395}\approx 0.
\]
\paragraph{高温 \(T=20000\,\mathrm{K}\)。}
\[
\frac{n_2}{n_1}
=4e^{-\frac{10.2}{1.72}}
\approx 4e^{-5.93}
\approx 0.011.
\]
结论保持不变。
% END-CHAPTER"""
OTHER = r"""本章完整证据
35 式 B107L003 $N_{7}/N_{5}=e^{(E_{5}-E_{7})/(kT)}=e^{-2.586/0.862}\simeq0.050$
34 式 B107L002 $T=10000\,\mathrm{K}，kT=0.862\,\mathrm{eV}$
END"""
OTHER_BODY = r"""由玻尔兹曼分布，
\[
N_{7}/N_{5}=\dfrac{g_{7}}{g_{5}}e^{(E_{5}-E_{7})/kT}.
\]
简并度 \(g_{5}=3\)、\(g_{7}=9\)，\(\frac{g_{7}}{g_{5}}=3\)。
温度 \(T=10000\,\mathrm{K}\) 时有
\[
N_{7}/N_{5}=3e^{-2.586/0.862}\simeq 0.149.
\]"""


class BoltzmannEvidenceTest(unittest.TestCase):
    def test_annotates_only_once_without_replacing_the_reviewed_answer(self):
        for nl in ("\n", "\r\n"):
            raw = DRAFT.replace("\n", nl)
            with localcontext() as ctx:
                ctx.prec = 3
                out = preserve(SHEET.replace("\n",nl), raw)
            notes = [l for l in out.splitlines() if "未乘简并" in l]
            self.assertEqual(len(notes), 1)
            note = notes[0]
            self.assertIn(r"e^{-395}\approx 0", note)
            self.assertIn(r"e^{-10.2/1.72}\approx 0.003", note)
            self.assertIn(r"未舍入的权重比乘以 \(g_2/g_1=4\)", note)
            self.assertEqual(out.replace(nl+note+nl,""), raw)
            self.assertEqual(preserve(SHEET, out), out)

    def test_other_levels_temperature_factor_and_normalized_notation(self):
        out = preserve(OTHER, OTHER_BODY)
        self.assertIn(r"e^{-2.586/0.862}\approx 0.050", out)
        self.assertIn(r"g_7/g_5=3", out)
        self.assertIn(r"\simeq 0.149", out)
        self.assertNotIn("300", out)

    def test_ambiguous_or_incomplete_source_does_not_authorize_a_claim(self):
        for wrong in (
            SHEET.replace("本章完整证据","上章摘录"), SHEET.replace("END",""),
            SHEET.replace("formula ocr:", "speech asr:"), SHEET.replace("B024L014","B025L001"),
            SHEET.replace("B024L014","B024L013"), SHEET.replace("0.003","0.004"),
            SHEET.replace("1.72","1.60"), SHEET.replace("20,000","10,000"),
            SHEET.replace("E_1 - E_2","E_2 - E_1"), SHEET.replace("10.2/","-10.2/"),
            SHEET.replace("e^{-10.2/", r"4e^{-10.2/"), SHEET.replace("0.003",r"0.003\input{x}"),
            "本章完整证据\nEND\n"+SHEET, SHEET.replace("END", OTHER.split("\n",1)[1]),
        ):
            with self.subTest(source=wrong[-180:]):
                self.assertEqual(preserve(wrong,DRAFT),DRAFT)

    def test_conflicting_or_already_preserved_body_is_untouched(self):
        for a,b in (("8\\)", "9\\)"), ("g_2/g_1=4","g_2/g_1=5"),
                    ("0.011","0.012"), ("=4e^{-\\frac", "=5e^{-\\frac"),
                    ("20000","22000"), ("-5.93","-6.02"), ("10.2","9.20"),
                    ("高温",r"\subsection{其他例题}"+"\n高温"),
                    ("相对粒子数","反例"), ("能级简并度","不计简并度"),
                    ("结论保持不变","课堂另算为 0.003")):
            raw = DRAFT.replace(a,b,1)
            self.assertNotEqual(raw, DRAFT)
            with self.subTest(change=b):
                self.assertEqual(preserve(SHEET,raw), raw)

    def test_incomplete_cold_reference_never_becomes_an_inferred_number(self):
        for bad in [SHEET.replace("-395", "-394"), SHEET.replace("B023L003", "B022L003")]:
            out = preserve(bad, DRAFT)
            note, = [x for x in out.splitlines() if "未乘简并" in x]
            self.assertNotIn("300", note)
            self.assertNotIn("395", note)
            self.assertIn("0.003", note)


if __name__ == "__main__":
    unittest.main()
