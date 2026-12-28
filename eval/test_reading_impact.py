import unittest
import tempfile
import hashlib
from pathlib import Path
from reading_impact import measure, height

try:
    import pymupdf
except ImportError:
    pymupdf = None


class ImpactTest(unittest.TestCase):
    def test_union(self):
        self.assertEqual(height([(4, 9), (1, 6), (5, 6), (12, 15)]), 11)

    @unittest.skipUnless(pymupdf, "requires pymupdf")
    def test_actual_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp)/"example.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                for y in range(100, 700, 20):
                    page.insert_text((80, y), "test line")
                doc.save(pdf)
            review = dict(issues=["formula"], reviewed_pages=[1],
                          pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                          areas=[[1, 85, 103, 0]]*2, omissions=[], serious_errors=[],
                          coverage_verified=True)
            result = measure(pdf, review)
            self.assertTrue(result["reading_ok"])
            self.assertAlmostEqual(result["reading_impact_pct"], 3.333)
            from reading_impact import annotate
            output = Path(tmp)/"marked.pdf"
            self.assertEqual(annotate(pdf,review,output),result)
            self.assertEqual(result["affected_pages"],[1])
            self.assertEqual(result["issue_impact"],[dict(issue="formula",pct=3.333)])
            with pymupdf.open(output) as marked:
                self.assertEqual([a.info["content"] for a in marked[0].annots()],["formula"])
            with self.assertRaises(FileExistsError):
                annotate(pdf,review,pdf)
            for key in ("omissions", "serious_errors"):
                self.assertFalse(measure(pdf, dict(review, **{key:["missing"]}))["reading_ok"])
            for change in (dict(pdf_sha256="old"), dict(reviewed_pages=[]), dict(areas=[]),
                           dict(areas=[[1, 5, 12, 0]])):
                with self.assertRaises(ValueError):
                    measure(pdf, {**review, **change})


@unittest.skipUnless(pymupdf, "requires pymupdf")
class VisualImpactTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pdf = Path(tmp.name)/"reader.pdf"

    def make(self, pages, **changes):
        with pymupdf.open() as doc:
            for rows in pages:
                page = doc.new_page()
                for row in rows:
                    if isinstance(row[0], tuple):
                        page.draw_line(*row, width=.5)
                    else:
                        x,y,content = row
                        page.insert_text((x,y), content, fontsize=10)
            doc.save(self.pdf)
        return dict(dict(issues=["mistake"],reviewed_pages=list(range(1,len(pages)+1)),
                         pdf_sha256=hashlib.sha256(self.pdf.read_bytes()).hexdigest(),
                         coverage_verified=True,serious_errors=[],omissions=[]), **changes)

    def test_fraction_bar_and_both_halves_mark_the_same_formula(self):
        rows = [(90,80,"normal text"),(281,120,"12"),(281,139,"34"),
                ((275,124),(300,124)),(90,171,"normal text")]
        review = self.make([rows],areas=[[1,110,120,0]])
        top = measure(self.pdf, review)
        bottom = measure(self.pdf,dict(review,areas=[[1,131,139,0]]))
        bar = measure(self.pdf,dict(review,areas=[[1,123,125,0]]))
        self.assertEqual(top["reading_impact_pct"],50)
        self.assertEqual(bottom["reading_impact_pct"],50)
        self.assertEqual(bar["reading_impact_pct"],50)
        self.assertEqual(top["line_center_impact_pct"],25)
        self.assertFalse(top["reading_ok"])

    def test_continued_formula_and_two_issues_union_across_pages(self):
        r = self.make([[(82,80,"text"), (240,110,"a = b + c"), (258,129,"= d"), (82,160,"next")],
                       [(82,80,"step 2"),(82,120,"next")]],
                      issues=["wrong formula","bad substitution"],
                      areas=[[1,122,131,0],[1,101,111,1],[2,69,82,0],[2,69,82,0]])
        result = measure(self.pdf,r)
        self.assertEqual(result["reading_impact_pct"],50)
        self.assertEqual(result["affected_pages"],[1,2])
        self.assertEqual([x["pct"] for x in result["issue_impact"]],[50,33.333])
        from reading_impact import annotate
        marked = self.pdf.with_name("copy.pdf")
        self.assertEqual(annotate(self.pdf,r,marked),result)
        with pymupdf.open(marked) as doc:
            first = doc[0]
            marks = [a.rect for a in first.annots() if a.info["content"]=="wrong formula"]
            self.assertTrue(any(m.y0<108<m.y1 for m in marks))
            self.assertTrue(any(m.y0<127<m.y1 for m in marks))

    def test_partial_line_band_does_not_spill_into_neighboring_prose(self):
        r = self.make([[(80,80,"first"),(80,100,"second"),(80,120,"third")]],
                      areas=[[1,90,92,0]])
        self.assertEqual(measure(self.pdf,r)["reading_impact_pct"],33.333)

    def test_tall_formula_does_not_absorb_overlapping_prose(self):
        from reading_impact import _reading_units
        # As in a TeX fraction with tall limits, the numerator starts above
        # the previous line's bottom and overlaps only part of the equal sign.
        lines = [(40, 92, 125, 104, "再看集体"),
                 (272, 113, 292, 124, "F ="), (296, 98, 318, 118, "∑fi"),
                 (304, 113, 323, 132, "A"), (40, 134, 555, 147, "接下来")]
        with pymupdf.open() as doc:
            units = _reading_units(doc.new_page(),lines)
        self.assertEqual([height(unit) for unit in units], [12,34,13])

    def test_adjacent_equations_and_decorative_rule_are_not_a_fraction(self):
        rows = [(282,120,"Title"),(280,139,"Value"),((275,124),(310,124)),
                (231,170,"x = 3"),(231,189,"y = 4")]
        r = self.make([rows],areas=[[1,110,120,0]])
        self.assertEqual(measure(self.pdf,r)["reading_impact_pct"],25)
        self.assertEqual(measure(self.pdf,dict(r,areas=[[1,160,170,0]]))["reading_impact_pct"],25)
        with self.assertRaises(ValueError):
            measure(self.pdf,dict(r,areas=[[1,123,125,0]]))

    def test_omissions_coverage_and_severity_must_all_be_explicit(self):
        review = self.make([[(80,80,"text")]],issues=[],areas=[])
        self.assertTrue(measure(self.pdf,review)["reading_ok"])
        for key in ("omissions","coverage_verified","serious_errors"):
            partial = review.copy()
            del partial[key]
            self.assertFalse(measure(self.pdf,partial)["reading_ok"])
        serious = measure(self.pdf,dict(review,serious_errors=["wrong answer"]))
        self.assertEqual(serious["reading_serious_errors"],1)
        self.assertFalse(serious["reading_ok"])

    def test_omitted_exercise_and_unextractable_page_cannot_pass(self):
        r = self.make([[(80,80,"text")]],issues=[],areas=[],omissions=["question 3"])
        result = measure(self.pdf,r)
        self.assertFalse(result["reading_ok"])
        self.assertEqual(result["reading_omissions"],1)
        self.assertFalse(result["reading_impact_complete"])
        self.assertEqual(result["reading_impact_pct"],0)
        self.pdf = self.pdf.with_name("no_body.pdf")
        r = self.make([[(80,80,"text")],[(80,80,"[12:34]")]],issues=[],areas=[])
        result = measure(self.pdf,r)
        self.assertFalse(result["reading_ok"])
        self.assertEqual(result["unmeasurable_pages"],[2])

    def test_reject_malformed_pages_areas_and_threshold_tie(self):
        r = self.make([[(90,100+20*i,"line") for i in range(20)]],areas=[[1,89,102,0]])
        result = measure(self.pdf,r)
        self.assertEqual(result["reading_impact_pct"],5)
        self.assertFalse(result["reading_ok"])
        for change in (dict(reviewed_pages=[True]),dict(areas=[[1,True,102,0]]),
                       dict(areas=[[1,89,None,0]]),dict(areas=[[1,89,102,False]])):
            with self.assertRaises(ValueError):
                measure(self.pdf,dict(r,**change))

    def test_gpu_reader_limit_strictly_below_three_percent(self):
        rows = [(90,100+20*i,"line") for i in range(25)]
        review = self.make([rows]*4, areas=[[1,89,142,0]])
        result = measure(self.pdf, review, gpu_local=True)
        self.assertEqual(result["reading_impact_pct"], 3)
        self.assertEqual(result["reading_limit_pct"], 3)
        self.assertFalse(result["reading_ok"])
        self.assertTrue(measure(self.pdf, review)["reading_ok"])
        review["areas"] = [[1,89,122,0]]
        self.assertTrue(measure(self.pdf, review, gpu_local=True)["reading_ok"])
        for change in (dict(omissions=["omission"]), dict(serious_errors=["error"]),
                       dict(coverage_verified=False)):
            self.assertFalse(measure(self.pdf, dict(review, **change), gpu_local=True)["reading_ok"])
