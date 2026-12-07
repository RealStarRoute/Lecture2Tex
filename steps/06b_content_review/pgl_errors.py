"""proofgrader_lite 异常类型定义（被核心引擎与 HTTP 适配器共享）。"""
from __future__ import annotations

class ModelFormatError(ValueError):
    """模型响应不是可用的 JSON / 结构不对（算失败，不算「没问题」）。"""


class CallFailure(RuntimeError):
    """调用 ``complete`` 失败。``kind`` 区分「端点不可用」与「程序故障」。"""

    def __init__(self, message: str, *, kind: str = "program"):
        super().__init__(message)
        self.kind = kind


class Unavailable(CallFailure):
    """端点连不上 / 超时 / 5xx：调用方可以重试，不该当成代码 bug。"""

    def __init__(self, message: str):
        super().__init__(message, kind="unavailable")


class OutputTruncated(ModelFormatError):
    """响应在 JSON 中途被截断（``finish_reason=length`` 或括号未配平）。

    单独成一个异常类，是因为它和「模型答非所问」的处置不同：截断说明**预算不够**，
    再问一次同样的提示只会再截断一次。调用方据此在**同一阶段**用更大的预算做一次
    有界纠正重试；仍然截断就老实记失败，绝不把半截对象当结论。

    关键：截断的响应里往往有**完整的内层对象**（如 ``steps`` 数组里的一个元素）。
    旧解析器会从内部花括号捞出第一个能解析的对象，于是顶层的 ``steps``/``score``
    集体消失，表现为「缺少 steps 列表」「score 收到 None」——错误被伪装成另一种
    格式错误。这里带上 ``salvaged``，明确记录「本来会捞到哪个内层对象」，供测试与
    报告核对；解析器一律不再返回它。
    """

    def __init__(self, message: str, *, finish_reason: str = "",
                 salvaged: str = ""):
        super().__init__(message)
        self.finish_reason = finish_reason
        self.salvaged = salvaged


