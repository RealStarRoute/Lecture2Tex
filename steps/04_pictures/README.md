# 教学插图提取

[板面来源](../01_wholeboard_capture/README.md) · [图文对齐](../05_refine/README.md) · [图号与排版](../06_json_to_tex/README.md)

插图的价值在于保留文字很难替代的空间关系，例如受力方向、光路、几何构型、实验装置和曲线。板书 OCR 负责文字与公式，插图阶段保留图形、坐标轴和解释图形所需的标注。

## 从候选到成稿

| 步骤 | 实现 | 重点检查 |
| --- | --- | --- |
| 定位 | [extract_pictures.py](extract_pictures.py) | 图形边界、轴名、箭头和图例是否完整 |
| 筛选 | [filter_pictures.py](filter_pictures.py) | 同一画面的重复裁剪、纯文字、空白和无关界面 |
| 精修 | [refine_figures.py](refine_figures.py) | 是否错误裁去小字、改变物理方向或引入新符号 |
| 显示优化 | [beautify.py](beautify.py) · [ppt_cleaner.py](ppt_cleaner.py) | 线条、背景、对比度和投影边缘 |
| 选用 | [写稿阶段](../06_dsh_writer/README.md) | 讲解引用是否与最终图片对应 |

标准输出为 `pictures/` 和 `pictures.json`。候选数、筛选后图片数和 PDF 实际插图数分别计数。数量差异本身不能说明丢图。

## 在副本上检查

```sh
python steps/04_pictures/extract_pictures.py "data/演示课程/1"
python steps/04_pictures/filter_pictures.py "data/演示课程/1" --help
```

第一条需要准备板页和相应模型。主流程会调用筛选器的 `--prune`，可能移除未保留的候选文件。对照不同策略时，先为每组保留独立输入和输出。

`FIG_REFINE` 控制精修，`FIG_BEAUTIFY` 控制显示优化。`FIG_TIKZ` 对应可选的 TikZ 路径。启用额外模型前应区分识别、重绘和评审调用，并记录各自耗时与费用。

## 成品验收

把原视频、裁剪图和 PDF 放在一起检查。尤其注意镜像、漏箭头、横纵轴互换、曲线交点与图中文字遮挡。小图旁的正文应连续，大图应有足够宽度。发现图号错位时，顺着 `pictures.json`、`fuse.json`、`notes.tex` 查找首次出错的环节，避免直接改最终图片文件。
