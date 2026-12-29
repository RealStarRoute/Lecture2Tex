# 内容审校与局部纠错

[写稿](../06_dsh_writer/README.md) · [编译](../07_tex_to_pdf/README.md) · [独立评测](../../eval/README.md)

审校回答两个问题：原稿是否存在有证据支持的错误，候选修改是否解决了原问题。它不负责判断文件是否可下载或排版是否合格。

## 先读哪份报告

在单讲目录中打开 `content_review.md` 查看摘要，用 `content_review.json` 核对详细证据。先确认报告时间和稿件摘要；界面标为「上一轮」时，本次任务可能还没有得出结论。

| 字段 | 解读 |
| --- | --- |
| `notes`、`fuse`、`generated_at` | 检查对应的稿件、材料与时间 |
| `coverage`、`reused_blocks` | 区分全文检查、复用和仅对变更范围的复查 |
| `confirmed_errors` | 已汇入正式问题清单的记录，核对引用、行号和推理 |
| `pending`、`withdrawn` | 证据不足的疑点和已经撤销的判断 |
| `attempts`、`issue_history`、`candidate_reviews` | 追踪发现、修补、复查和回退 |
| `review_status`、`repair_status`、`compile_status` | 分别表示内容结论、修改状态与编译状态 |

当前轮没再次提到某个问题，不能据此断言已修复。判断局部修改是否生效时，看问题记录、候选验收和最终源码是否一致。只有局部复查时，全文其他段落仍沿用原有证据。

## 审校怎样运行

[content_review.py](content_review.py) 组织分块、证据与报告。[proofgrader_lite.py](proofgrader_lite.py) 定义评审流程和结果聚合，[local_patch.py](local_patch.py) 负责局部修补，[annotate_tex.py](annotate_tex.py) 支持对疑点做标记。

可选工作流包括 `single`、`decompose-then-judge`、`repeat-and-aggregate`、`reflect-and-revise`、`hybrid`。聚合方式包括 `mean`、`middle`、`min`、`max`、`consistency`。独立脚本默认值与学生端传入的配置可能不同。同一模型多次调用也不能当成多个不同模型的独立证据。

## 命令行复现

```sh
python steps/06b_content_review/content_review.py --describe
python steps/06b_content_review/content_review.py "data/演示课程/1" --check-report
```

前者查看能力，后者检查现有报告。需要重新审校时，在有 `notes.tex` 和 `fuse.json` 的测试副本上运行下列命令。它可能调用模型、写报告并修改测试稿。

```sh
python steps/06b_content_review/content_review.py "data/演示课程/1" --workflow repeat-and-aggregate --runs 2 --auto-repair
```

`--auto-repair` 可进行两轮局部纠错及一轮完整单元重写。`--skip-model` 只用于离线检查，结果为未评审，不能算作审校通过。`--reference` 和 `--rubric` 可以补充参考解答及评分依据。

## 出稿与问题复核

学生端自动出稿时，即使仍有疑点或候选修补未通过，也可以使用保留下来的正式稿继续编译。源码无法编译、严重排版错误或缺少必要输入仍可能阻断交付。排查失败时分别读 `logs/content_review.log`、`logs/content_patch.log` 和 `logs/tex_to_pdf.log`。

复核数学判断时，先还原题设和前文作用域，再检查单位、符号约定、特殊值或反例。课堂中先展示错误做法再解释原因的段落，需要连同后文一起读。不要把省略常规中间步骤直接记作结论错误。
