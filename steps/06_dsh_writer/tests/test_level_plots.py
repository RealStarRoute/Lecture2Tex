from pathlib import Path
import sys
import tempfile
import unittest
import json
import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "06_json_to_tex")]
import level_plots


class ScatterTests(unittest.TestCase):
    def test_curve_must_match_all_probabilities(self):
        frame = np.full((1000,800,3),240,np.uint8)
        counts = [50,26,13,6,3,2]
        for i,v in enumerate(counts):
            cv2.circle(frame,(220+90*i,890-v*15),6,(0,0,0),-1)
        self.assertTrue(level_plots._curve_matches(frame,counts))
        self.assertFalse(level_plots._curve_matches(frame,[50,21,18,6,3,2]))
        self.assertFalse(level_plots._curve_matches(frame[:600],counts))


def ladder(levels=(4,2,1,1,0,0)):
    mat = np.full((220,210,3),236,np.uint8)
    for y in range(20,201,20):
        cv2.line(mat, (42,y), (199,y), (0,0,0), 1)
    for x,level in enumerate(levels):
        cv2.ellipse(mat,(62+22*x,200-20*level),(7,5),0,0,360,(200,150,0),-1)
    return mat


class TestPlots(unittest.TestCase):
    def test_probability_annotation_requires_complete_grid_and_matching_plot(self):
        from itertools import combinations_with_replacement
        from math import factorial, prod
        rows = [r[::-1] for r in combinations_with_replacement(range(9),4) if sum(r)==8]
        cells, lines = [], []
        for row in rows:
            cell = ladder(row)
            cv2.rectangle(cell,(42,20),(199,200),(0,0,0),1)
            cells.append(cell)
            counts = [row.count(i) for i in range(9)]
            weight = factorial(4)//prod(map(factorial,counts))
            lines.append("("+",".join(map(str,counts))+f") & {weight}"+r"\\")
        board = np.vstack([np.hstack(cells[i:i+5]) for i in range(0,15,5)])
        chart = np.zeros((200,240,3),np.uint8)
        chart[15:155,4:90] = 230
        chart[15:195,110:236] = 230
        # For a tagged particle with energy i, distributing 8-i among three
        # others gives C(10-i,2) ordered assignments, out of C(11,3).
        for i in range(9):
            height = round(170 - (10-i)*(9-i)*1.6)
            chart[height:height+2,146+10*i:148+10*i] = 0
        self.assertIsNone(level_plots._verified_probabilities(chart,rows[:-1]))
        other = chart.copy()
        other[80:82,185:187] = 0
        self.assertIsNone(level_plots._verified_probabilities(other,rows))
        tex = r"\begin{array}{cr}(N_0,\ldots,N_8)&W\\ \hline" + "\n".join(lines) + r"""
\end{array}
\begin{center}
\includegraphics{pictures/fig_0001_context.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：数据表及对应的曲线图。 \tstamp{05:15}{曲线}\allowbreak}\label{fig:1}
\end{center}
能级概率 \(p(E_i)\)
\includegraphics{pictures/fig_0002_levels.png}
能级分布示意图"""
        pics = [dict(id=1,source_image="boards/editor.png",refine={"editor_table":True}),
                dict(id=2,source_image="boards/grid.png")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"pictures.json").write_text(json.dumps(dict(pictures=pics)))
            (root/"boards").mkdir()
            (root/"pictures").mkdir()
            cv2.imencode(".png",board)[1].tofile(str(root/"boards/grid.png"))
            cv2.imencode(".png",board)[1].tofile(str(root/"pictures/fig_0002_levels.png"))
            cv2.imencode(".png",chart)[1].tofile(str(root/"pictures/fig_0001_context.png"))
            editor = np.pad(chart, ((10,20),(10,20),(0,0)))
            cv2.imencode(".png",editor)[1].tofile(str(root/"boards/editor.png"))
            out = level_plots.repair(root,tex)
            self.assertIn("0.2727、0.2182、0.1697",out)
            self.assertEqual(out.split(r"\tstamp")[1],tex.split(r"\tstamp")[1])
            self.assertEqual(level_plots.repair(root,out),out)
            cv2.imencode(".png",other)[1].tofile(str(root/"boards/editor.png"))
            self.assertEqual(level_plots.repair(root,tex),tex)

    def test_coin_panel_and_safe_fallback(self):
        frame = np.full((540,820,3),235,np.uint8)
        frame[:95,645:] = 18  # inset above the key
        for idx,(color,spread) in enumerate([((0,160,220),82),((230,235,20),27),((205,0,170),6)]):
            y = 135+75*idx
            cv2.rectangle(frame,(623,y),(737,y+42),color,-1)
            x = np.arange(220,581)
            z = 355-240*np.exp(-.5*((x-400)/spread)**2)
            cv2.polylines(frame,[np.column_stack((x,z)).astype('int32')],False,color,3)
        panel = level_plots._coin_panel(frame)
        self.assertIsNotNone(panel)
        self.assertEqual(int(panel[0,-1,0]),235)
        covered = frame.copy()
        covered[:185,610:] = 18
        self.assertIsNone(level_plots._coin_panel(covered))

        tex = r"""\section{热学}
\begin{center}
\includegraphics{pictures/fig_0005.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：原图。 \tstamp{00:11}{原图}\allowbreak}\label{fig:1}
\end{center}
\subsection{硬币}
\tsmarkcopy{00:22}{当硬币数 \(N\) 增大时，以峰值归一化，横轴为正面数。}\tsmarkcopy{00:30}{图中给出 \(N=10\)、\(N=100\)、\(N=10000\) 三条曲线。}
\subsection{统计}
\begin{center}
\includegraphics{pictures/fig_0008.png}
\\[2pt]{\small\textbf{图 2}\quad PPT：后图。 \tstamp{01:01}{后图}\allowbreak}\label{fig:2}
\end{center}
"""
        src = "boards/sample.png"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"pictures").mkdir()
            (root/"boards").mkdir()
            fallback = tex.replace("图中给出","课件图中给出")
            self.assertEqual(level_plots.repair(root,tex),fallback)
            rows = ["正面朝上硬币的数目","峰值","N=10","N=100","N=10000"]
            blocks = [dict(board=src,src=f"ocr:B1L{k}",text=v) for k,v in enumerate(rows)]
            (root/"fuse.json").write_text(json.dumps(dict(sections=[dict(blocks=blocks)])))
            page = dict(image=src,mode="ppt",t_start=29,t_picked=38,t_done=40)
            (root/"boards.json").write_text(json.dumps(dict(boards=[page])))
            pic = dict(id=7,source_image=src,board_mode="ppt")
            (root/"pictures.json").write_text(json.dumps(dict(pictures=[pic])))
            cv2.imencode(".png",covered)[1].tofile(root/src)
            self.assertEqual(level_plots.repair(root,tex),fallback)
            cv2.imencode(".png",frame)[1].tofile(root/src)
            for conflict in (tex.replace("N=10000","N=10001"),tex.replace("00:30","00:10")):
                self.assertEqual(level_plots.repair(root,conflict),conflict.replace("图中给出","课件图中给出"))
            actual = level_plots.repair(root,tex)
            self.assertIn(r"\tstamp{00:38}{图 · 00:38 · figure:fig\_0007}",actual)
            self.assertIn(r"\textbf{图 3}\quad PPT：后图。",actual)
            self.assertIn(r"\tsmarkcopy{00:30}",actual)
            self.assertTrue((root/"pictures/fig_0007_coins.png").is_file())
            self.assertEqual(level_plots.repair(root,actual),actual)

    def test_curve_requires_same_source_time_and_single_axis_pair(self):
        frame=np.zeros((540,410,3),np.uint8)
        frame[45:525,20:380]=235
        frame[55:475,104:107]=frame[474:477,104:360]=40
        cv2.line(frame,(110,60),(345,460),(215,140,30),5)
        boxes=[[54,48,285,320],[80,250,380,525]]
        self.assertIsNotNone(level_plots._probability_panel(frame,boxes))
        stacked=frame.copy()
        stacked[315:318,104:360]=40
        self.assertIsNone(level_plots._probability_panel(stacked,boxes))
        tex=r"""个人票数（降序）
\begin{center}
\includegraphics{pictures/fig_0001_context.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：概率随能量增加而减小的曲线局部，纵轴范围 $0.15$ 至 $0.40$。 \tstamp{10:11}{图A}\allowbreak}\label{fig:1}
\end{center}
\begin{center}
\includegraphics{pictures/fig_0002_context.png}
\\[2pt]{\small\textbf{图 2}\quad PPT：概率随能量增加呈指数衰减的曲线图。 \tstamp{10:11}{图B}\allowbreak}\label{fig:2}
\end{center}
"""
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/'boards').mkdir()
            (p/'pictures').mkdir()
            cv2.imencode(".png",frame)[1].tofile(str(p/"boards/slide.png"))
            records=[]
            for n,(x,y,u,v) in enumerate(boxes,1):
                records.append(dict(id=n,bbox_refined=[x,y,u,v],figure_mode="ppt-direct",
                                    source_image="boards/slide.png",refine={"complete":False}))
                cv2.imencode(".png",frame[y:v,x:u])[1].tofile(str(p/f"pictures/fig_{n:04}_context.png"))
            (p/'pictures.json').write_text(json.dumps(dict(pictures=records)))
            out=level_plots.repair(p,tex)
            self.assertEqual(out.count("includegraphics"),1)
            self.assertIn("图A",out)
            self.assertIn("图B",out)
            self.assertEqual(out,level_plots.repair(p,out))
            for other in (tex.replace("10:11","10:10",1),tex+r"\ref{fig:2}"):
                self.assertEqual(level_plots.repair(p,other),other)
            records[0]["source_image"]="boards/other.png"
            (p/'pictures.json').write_text(json.dumps(dict(pictures=records)))
            self.assertEqual(level_plots.repair(p,tex),tex)

    def test_grid_requires_matching_source_crop_and_all_table_vectors(self):
        rows = [(8,0,0,0,0,0),(7,1,0,0,0,0),(6,2,0,0,0,0),
                (6,1,1,0,0,0),(5,3,0,0,0,0),(5,2,1,0,0,0)]
        cells = []
        for row in rows:
            cell = ladder(row)
            cv2.rectangle(cell,(42,20),(199,200),(0,0,0),1)
            cells.append(cell)
        grid = np.vstack((np.hstack(cells[:3]),np.hstack(cells[3:])))
        self.assertTrue(level_plots._matches_partition_grid(grid,rows))
        self.assertFalse(level_plots._matches_partition_grid(grid[:-55],rows))
        self.assertFalse(level_plots._matches_partition_grid(grid,rows[:-1]+[(4,4,0,0,0,0)]))
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p/"pictures").mkdir()
            (p/"boards").mkdir()
            board = p/"boards/slide.png"
            crop = p/"pictures/fig_0011_context.png"
            cv2.imencode(".png",grid)[1].tofile(str(board))
            cv2.imencode(".png",grid[50:300,200:])[1].tofile(str(crop))
            meta = dict(id=11,source_image="boards/slide.png",figure_mode="ppt-direct",
                        refine={"complete":False})
            (p/"pictures.json").write_text(json.dumps(dict(pictures=[meta])))
            table = "\n".join(r"\("+",".join(map(str,row))+r"\) & 1 & 2 & 3 \\" for row in rows)
            tex = "个人票数（降序）\n"+table+r"""
\end{tabular}
\begin{center}
\includegraphics{pictures/fig_0011_context.png}
\\[2pt]{\small\textbf{图 9}\quad PPT：能级分布示意图。 \tstamp{26:50}{图 · 26:50 · figure:fig\_0011}\allowbreak}\label{fig:9}
\end{center}
"""
            out = level_plots.repair(p,tex)
            self.assertIn("fig_0011_levels.png",out)
            self.assertEqual(board.read_bytes(),(p/"pictures/fig_0011_levels.png").read_bytes())
            self.assertEqual(tex.split(r"\tstamp")[1],out.split(r"\tstamp")[1])
            self.assertEqual(level_plots.repair(p,out),out)
            counts = r"""\begin{array}{cr|cr}
(n_0,\ldots,n_{8}) & W & (n_0,\ldots,n_{8}) & W\\ \hline
(5,0,0,0,0,0,0,0,1) & 6 & (4,1,0,0,0,0,0,1,0) & 30\\
(4,0,1,0,0,0,1,0,0) & 30 & (3,2,0,0,0,0,1,0,0) & 60\\
(4,0,0,1,0,1,0,0,0) & 30 & (3,1,1,0,0,1,0,0,0) & 120\\
\end{array}
""" + tex[tex.index(r"\begin{center}"):].replace("示意图。","示意图，展示粒子在不同能级上的排布方式。")
            self.assertIn("展示表中 6 种占据方案",level_plots.repair(p,counts))
            summary = (r"\begin{array}{c|rrrr}W & 6 & 30 & 60 & 120\\ \hline"
                       r"\text{方案数} & 1 & 3 & 1 & 1\end{array}" "\n"
                       r"\subsection{可分辨与不可分辨粒子}" "\n")
            comparison = counts.replace("n_", "N_").replace(
                r"\begin{center}", summary+r"\begin{center}").replace(
                "展示粒子在不同能级上的排布方式","蓝点代表粒子在不同能级上的占据情况")
            self.assertIn("展示表中 6 种占据方案",level_plots.repair(p,comparison))
            for other in (comparison.replace("1 & 3 & 1", "1 & 2 & 2"),
                          comparison.replace("30 & 60", "30 & 61"),
                          comparison.replace("可分辨与不可分辨", "不可分辨"),
                          comparison.replace(r"\begin{center}",r"\begin{problem}\begin{center}")):
                self.assertEqual(level_plots.repair(p,other),other)
            axis = counts.replace("展示粒子在不同能级上的排布方式","纵轴为能量 $E$，蓝点表示粒子占据状态")
            self.assertIn("展示表中 6 种占据方案",level_plots.repair(p,axis))
            different = axis.replace("$E$", "$E^2$")
            self.assertEqual(level_plots.repair(p,different),different)
            for bad in [counts.replace("120","12"), counts.replace("3,1,1","2,2,1"),
                        counts.replace("3,2,0","2,3,0"),counts.replace("3,2,0","3,1,0")]:
                self.assertEqual(level_plots.repair(p,bad),bad)
            cv2.imencode(".png",np.flipud(grid[50:300,200:]))[1].tofile(str(crop))
            self.assertEqual(level_plots.repair(p,tex),tex)
            self.assertEqual(level_plots.repair(p,counts),counts)

    def test_infer_grid_from_verified_local_question_only(self):
        problem = r"\begin{problem}在 \(3\) 个可分辨粒子分布于 \(4E\) 总能量的例子中。\end{problem}"
        answer = r"全部 \(15\) 个微观态等概率出现。"
        read = level_plots._problem_levels
        self.assertCountEqual(read(problem,answer),[(4,0,0),(3,1,0),(2,2,0),(2,1,1)])
        for other in (problem+"后续例题",problem.replace("可分辨","不可分辨"),
                      problem.replace("例子","简并例子"),problem.replace("4E","5E")):
            self.assertEqual(read(other,answer),[])
        self.assertEqual(read(problem,answer.replace("15","13")),[])

    def test_repeated_comparison(self):
        def panel(n):
            return (r"\begin{center}" + "\n" + rf"\includegraphics{{pictures/fig_{n}.png}}" + "\n"
                    + rf"\\[2pt]{{\small\textbf{{图 {n}}}\quad PPT：能级示意图，纵轴刻度 $0$ 至 $8E$，分布有若干蓝色圆点。 "
                    + rf"\tstamp{{0{n}:00}}{{图{n}号}}\allowbreak}}\label{{fig:{n}}}" + "\n"
                    + r"\end{center}" + "\n")
        tex = (r"""个人票数（降序）
\(5,2,1,0,0,0\) & 120 & 3 & 360 \\
\(4,3,1,0,0,0\) & 120 & 3 & 360 \\
\(4,2,1,1,0,0\) & 180 & 2 & 360 \\
\end{tabular}
""" + panel(1)+panel(2) + "\\tsmarkcopy{00:30}{两图的蓝点代表各能级粒子。}\n"
               + panel(3)+panel(4))
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/'pictures').mkdir()
            def save(n,levels):
                img=ladder(levels)
                cv2.rectangle(img,(42,20),(199,200),(0,0,0),1)
                if n>2:
                    img=cv2.resize(img,None,fx=1.3,fy=1.3)
                cv2.imencode(".png",img)[1].tofile(str(p/f"pictures/fig_{n}.png"))
            for n in (1,3):
                save(n,[5,2,1,0,0,0])
                save(n+1,[4,2,1,1,0,0])
            result=level_plots.repair(p, tex)
            self.assertEqual(result.count("includegraphics"),2)
            for n in range(1,5):
                self.assertIn(f"0{n}:00", result)
            self.assertIn("fig_3.png",result)
            self.assertIn("W=180",result)
            self.assertIn("00:30",result)
            self.assertEqual(result,level_plots.repair(p,result))
            for invalid in (tex+r"\ref{fig:3}",tex.replace("120","110"),tex.replace("两图","反例")):
                self.assertEqual(level_plots.repair(p,invalid),invalid)
            save(3,[4,3,1,0,0,0])  # same W, different distribution
            self.assertEqual(level_plots.repair(p,tex),tex)

    def test_blurred_levels(self):
        a = ladder()
        a[120:122,55:70]=0
        a[180,40:200]=236
        self.assertEqual(level_plots.distribution(a),(4,2,1,1,0,0))
        self.assertEqual(level_plots.distribution(ladder()[:100,:]),())
        self.assertEqual(level_plots.distribution(np.tile(a,(1,2,1))),())
        a[95:110, 80:90]=(200,150,0)
        self.assertEqual(level_plots.distribution(a),())

    def test_table_and_references(self):
        header = "个人票数（降序）\n" + r"\(4,2,1,1,0,0\) & 180 & 2 & 360 \\" + "\n"
        chart = r"""\begin{center}
\includegraphics{pictures/fig_0001.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：能级图，纵轴为能量。 \tstamp{12:04}{图}}\label{fig:1}
\end{center}

\tsmarkcopy{12:05}{图中看见七个蓝点。}
"""
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/'pictures').mkdir()
            cv2.imencode('.png',ladder())[1].tofile(str(p/'pictures/fig_0001.png'))
            original=header+chart+chart
            result=level_plots.repair(p, original)
            self.assertIn("=180",result)
            self.assertIn("12:05",result)
            self.assertNotIn("七个",result)
            self.assertEqual(result.count("includegraphics"),1)
            self.assertEqual(level_plots.repair(p,result),result)
            for bad in (original.replace("180","120"),original.replace("360","720"),
                        header+"\\subsection{其他题}\n"+chart,header+chart.replace("图中","图中反例")):
                self.assertEqual(level_plots.repair(p,bad),bad)
            kept=level_plots.repair(p, original+r"\ref{fig:1}")
            self.assertEqual(kept.count("includegraphics"),2)
