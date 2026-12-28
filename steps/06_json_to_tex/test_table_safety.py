import unittest
from table_safety import repair_tabular_columns as repair

class TableSafetyTest(unittest.TestCase):
    def test_restore_commented_cells_and_expand_spec(self):
        src = '\\begin{tabular}{cc}\n% [autoheal] A & B & C \\\\\n% [autoheal] D & E & F \\\\\n\\end{tabular}'
        out = repair(src)
        self.assertIn('{ccc}', out)
        self.assertNotIn('[autoheal]', out)
        self.assertIn('D & E & F', out)
        self.assertEqual(repair(out), out)

    def test_do_not_guess_from_one_bad_row(self):
        src = r'\begin{tabular}{cc} A & B & C \\ \end{tabular}'
        self.assertEqual(repair(src), src)

    def test_offline_merged_cells(self):
        raw = r"\begin{tabular}{cc}A & \multirow{2}{*}{4}\\ B & \\ \end{tabular}"
        fixed = repair(raw)
        self.assertIn(r"\raisebox",fixed)
        self.assertIn(r"{4}\\ B &", fixed)
        self.assertEqual(repair(fixed),fixed)
        for skip in (r"\usepackage{booktabs,multirow}"+raw, raw.replace("{*}","{2cm}")):
            self.assertEqual(repair(skip),skip)

    def test_preserve_complex_tables(self):
        src = r'\begin{tabular}{cc}\multicolumn{2}{c}{A} & B \\ C & D & E \\ \end{tabular}'
        self.assertEqual(repair(src), src)

if __name__ == '__main__':
    unittest.main()
