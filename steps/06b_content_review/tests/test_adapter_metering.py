"""审阅端点的重试、异常正文和实际返回模型均须按次记账。"""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pgl_adapter as adapter


class ReviewUsageTest(unittest.TestCase):
    def test_billed_error_and_malformed_response_count_once(self):
        usage = {"prompt_tokens":60, "prompt_cache_hit_tokens":20, "estimated_cost_cny":.003}
        def reply(**fields):
            return io.BytesIO(json.dumps({"model":"resolved","usage":usage,**fields}).encode())
        url = "https://upstream.invalid"
        answers = [HTTPError(url, 502, "retry", {}, reply(error="failed")),
                   reply(choices=[{"message":{"content":"ok"}}]),
                   reply(), io.BytesIO(b"not JSON"),
                   reply(choices=[{"message":{"content":""}, "finish_reason":"length"}])]
        seen = []
        with (patch.object(adapter,"gateway_for",return_value=True),
              patch.object(adapter,"gateway_open",side_effect=answers) as send):
            callback = adapter.openai_complete(url, "requested", retry_wait=0, retries=2,
                                               recorder=lambda **kw: seen.append(kw))
            self.assertEqual(callback([{}]), "ok")
            for error in (adapter.ModelFormatError, adapter.ModelFormatError, adapter.OutputTruncated):
                with self.assertRaises(error):
                    callback([{}])
            self.assertEqual(len(seen),send.call_count)
            self.assertEqual([x["http_status"] for x in seen],[502,200,200,200,200])
            self.assertEqual([x["usage"] for x in seen],[usage,usage,usage,{},usage])
            self.assertEqual([x["model"] for x in seen], ["resolved"]*3+["requested","resolved"])
            self.assertEqual([x["status"] for x in seen[:4]],["error","ok","error","error"])


if __name__ == "__main__":
    unittest.main()
