# 讲义源码和共享排版组件

[分章写稿](../06_dsh_writer/README.md) · [提示词](prompts/README.md) · [内容审校](../06b_content_review/README.md) · [编译](../07_tex_to_pdf/README.md)

本目录保留从结构化材料直接生成 TeX 的入口，也提供分章写稿、重排和导出使用的公共模块。定位故障时先确定哪条路径写出了 `notes.tex`。

## 文件分工

| 修改目标 | 优先查看 |
| --- | --- |
| 从互证材料生成片段、渲染提示词 | [json_to_tex.py](json_to_tex.py)、[plan.py](plan.py) |
| 正文结构与内容覆盖 | [structured_writer.py](structured_writer.py)、[content_inventory.py](content_inventory.py) |
| 课程符号和跨节信息 | [course_ledger.py](course_ledger.py) |
| 标题、导言区、字体、数学环境 | [build_tex.py](build_tex.py)、[tex_preamble.py](tex_preamble.py) |
| TeX 清理、图号、表格宽度 | [tex_clean.py](tex_clean.py)、[figure_numbering.py](figure_numbering.py)、[table_safety.py](table_safety.py) |
| 插图与时间定位 | [figure_render.py](figure_render.py)、[ts_align.py](ts_align.py) |

## 检查一讲的输入

在准备了互证材料的副本上先看命令帮助和提示词。输出可能包含课堂原文，保留在本地即可。

```sh
python steps/06_json_to_tex/json_to_tex.py --help
python steps/06_json_to_tex/json_to_tex.py "data/演示课程/1" --show-prompt
```

需要对照其他模板时传入 `--prompt-file`，需要指定写出位置时查看 `--out`。实际调用模型前确认所用接口、材料范围和工作目录。分章写稿另有自己的提示与调度逻辑。

## 交付前要核对

- 标题能区分课程和授课日期，标题中的下划线等特殊字符不会破坏 TeX。
- 题干、子问和核心推导仍在，短公式并入正文后不改变数学含义。
- 图片相对路径可解析，同一张图的编号和引用一致，正文不会意外引用辅助板书截图。
- 时间标记能指向真实课堂片段。换色和重新分页后重新核对，不要沿用上一版页码。
- 编译成功后仍需查看内容报告与排版报告。
