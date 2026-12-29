# 分章写稿与程序验算

[上游材料](../05_refine/README.md) · [共用 TeX 工具](../06_json_to_tex/README.md) · [下游审校](../06b_content_review/README.md)

桌面端常用的完整讲义路径由 [efficient_writer.py](efficient_writer.py) 在本地安排各章写作。模型负责组织材料，程序负责检查输入、管理缓存、核对可计算的结论、合并正文和接入审校。云端调用与本地调度可以同时存在。

## 实际执行顺序

1. [dsh_writer.py](dsh_writer.py) 准备单讲工作区。原始板书、转写、插图和互证材料只作为数据使用。
2. [chapter_writer.py](chapter_writer.py) 按材料范围安排章节。每章使用对应的证据和候选图。`dsh_work/chapter_cache/` 保存可复用草稿，命中缓存仍要检查结构和引用。
3. 合并章节后统一处理图号、时间戳和 TeX 结构。新一轮拼稿使用独立的草稿目录，便于核对来源。
4. [numeric_evidence.py](numeric_evidence.py) 与 [frame_evidence.py](frame_evidence.py) 提供数字和画面证据。`verify_lesson_examples` 检查可识别的算例；[asr_coverage.py](asr_coverage.py) 辅助发现语音材料的覆盖缺口。
5. 向讲次目录写出 `notes.tex`，再交给独立内容审校。工作区内的章节文件不能直接当作已发布讲义。

主入口还支持 [远端 DSH](remote_dsh_client.py) 和本地 Agent。排查时先看 `logs/dsh_writer.log` 和主流水线显示的写稿方式。修改 [Agent 工作说明](AGENTS.md) 不一定会改变分章路径的模型输入。

## 验算示例：双生子互发光信号

设两人分离时同龄，年龄为 `a`，各自在年龄 `s` 发信，之后收到信号立即原路回电。两人始终以相对速度 `βc` 匀速远离，且 `0 < β < 1`。记 `D = √((1+β)/(1−β))`。

| 事件 | 接收者年龄 |
| --- | --- |
| 收到第一次信号 | `a + (s−a)D` |
| 收到对方的即时回电 | `a + (s−a)D²` |

取 `a=20`、`s=30`、`β=0.866`，两项约为 57.32 岁和 159.25 岁。在发信者的惯性系中，回电沿相同距离返回发信点。计算保留中间精度，到末尾再舍入。若题目包含折返、加速、延迟回复或不同初始年龄，需要重新建模。

[rate_calculus.py](rate_calculus.py) 只处理能确认适用条件的表达形式。不能把算例通过等同于对整份物理讲义的证明。扩展规则时要同时测试不同参数、相近但不适用的题目，以及对同一段重复处理不会再次改变结果。

## 复核一次改动

```sh
python -m unittest discover -s steps/06_dsh_writer/tests -p test_signal_times.py
python -m unittest discover -s steps/06_dsh_writer/tests
```

使用真实课程回归时，保留原输入并记录命中的章节缓存。先比较题目、推导和答案，再检查审校是否改动这些结论，最后在导出的 PDF 上确认公式、图和时间戳。只重跑写稿之后的步骤时，应标为修订测试。
