# 回归测试导航

本目录提供测试入口。用例与各自模块放在一起，便于修改代码时一起维护。先按[开发环境](../00_env/README.md)准备依赖，以下命令从仓库根目录执行。

## 按改动选择测试

| 改动 | 建议先运行 |
| --- | --- |
| 任务依赖、配置和用量 | `python -m unittest test_pipeline_dag test_config_and_cost` |
| 整板采集 | `python -m unittest discover -s steps/01_wholeboard_capture -p "test_*.py" -t steps/01_wholeboard_capture` |
| 语音转写 | `python -m unittest discover -s steps/02_asr -p "test_*.py" -t steps/02_asr` |
| 板书识别 | `python -m unittest discover -s steps/03_ocr -p "test_*.py" -t steps/03_ocr` |
| 材料对齐 | `python -m unittest discover -s steps/05_refine/tests -p "test_*.py"` |
| 写稿中的信号收发时间验算 | `python -m unittest discover -s steps/06_dsh_writer/tests -p test_signal_times.py` |
| 局部纠错 | `python -m unittest discover -s steps/06b_content_review/tests -p test_local_patch.py` |
| 编译与排版 | `python -m unittest discover -s steps/07_tex_to_pdf/tests -p "test_*.py"` |
| 共享 PDF 和合订本 | `python -m unittest cloud_hub.test_server` |

客户端测试在 `client` 目录执行，例如 `python -m unittest tests.test_queue tests.test_reader tests.test_review`。完整的持续集成环境、命令和平台划分见 [CI 配置](../../.github/workflows/ci.yml)。

## 发版前还要验证什么

1. **启动与更新**。用隔离的旧版配置验证升级。分别检查已保存登录信息和首次使用两种情况，确认课程绑定与已有讲义仍可用。
2. **视频与硬件**。核对同名课程、历史学期和相邻日期的录像身份。覆盖 Windows CUDA、无 CUDA、Apple 芯片和 Intel Mac，记录实际启用的识别路径和回退原因。
3. **断点与交付**。中断一次任务再恢复。核对材料复用、审校、排版质检和实际导出的个人 PDF，打开文件检查目录、图文、公式与时间定位。
4. **共享**。在隔离课程库验证首次上传、同稿重试、不同稿冲突、缺失 PDF 自动补齐和合订本更新，确认正式稿与正文对应。
5. **分发**。按[发布流程](../../deploy/student_release.md)分别核对两端的版本、文件摘要和升级结果。标明哪些只测过构建，哪些已在真机验证。

需要比较耗时、费用和讲义质量时，按[评测说明](../../eval/README.md)留存证据。不要把真实课程、个人登录信息或生产凭据写入测试夹具。
