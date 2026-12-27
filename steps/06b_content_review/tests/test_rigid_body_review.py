import unittest

from review_policy import _rigid_body_rebuttal


class RigidBodyTests(unittest.TestCase):
    def test_bottom_velocity(self):
        row = r"v_C+\omega R=0"
        lines = [r"取质心初速度方向（水平向右）为正方向。初始角速度 \(\omega_0\) 为逆时针方向。球与桌面接触。",
                 r"v_C=v_{c0}-\mu gt,\quad \omega=\omega_0-\alpha t",
                 "纯滚动时接触点相对桌面的速度为零。", row]
        issue = dict(quote=row, reason="速度合成时符号应相反")
        self.assertTrue(_rigid_body_rebuttal(issue, lines, 4))
        for old, new in [("逆时针", "顺时针"), ("水平向右", "水平向左"),
                         ("球与桌面", "球与传送带"), ("+", "-")]:
            changed = [s.replace(old, new) for s in lines]
            self.assertFalse(_rigid_body_rebuttal(dict(issue, quote=changed[-1]), changed, 4))
        self.assertFalse(_rigid_body_rebuttal(issue, lines[:3]+[r"\section{另一题}", row], 5))

    def test_spin_plus_orbit(self):
        spin = r"\frac{1}{12}ml^2\omega"
        lines = ["均匀细杆，杆质心速度，杆绕质心的角速度",
                 r"L=J+mv_C\frac{l}{2}+" + spin,
                 "L=J+" + spin + r"+\frac12mlv_C"]
        issue = dict(quote=spin, reason="质心转动惯量应改为1/3")
        self.assertTrue(_rigid_body_rebuttal(issue, lines, 3))
        for old, new in [("均匀细杆", "非均匀细杆"), ("12", "10"), ("+","-")]:
            self.assertFalse(_rigid_body_rebuttal(dict(issue, quote=spin.replace(old,new)),
                                                  [s.replace(old,new) for s in lines], 3))
        self.assertFalse(_rigid_body_rebuttal(issue, lines[:2]+["L=J+"+spin], 3))
