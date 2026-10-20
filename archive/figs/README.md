# archive/figs —— 已退役的流程图

2026-10-20 步骤重排后，这里的三份文件描述的还是旧链路
（① 按行切、⑤ 精筛、⑥ 嵌图占位、⑦ 档1、⑧ 档2），与现行实现不一致，
因此从 `steps/figs/` 移出，保留作历史对照，**不再维护**。

| 文件 | 内容 |
|---|---|
| `make_flow_figures.py` | 用 matplotlib 画下面两张图 |
| `fig1-steps-io.png` | 旧版「每步输入/输出」 |
| `fig2-dataflow-join.png` | 旧版「产物级数据流与拼接键」 |

现行链路请见：

- `steps/依赖图.md` + `steps/figs/dep-graph.*`（由 `steps/build_dep_graph.py` 生成）
- `steps/数据流图.md`（2026-10-20 重写）