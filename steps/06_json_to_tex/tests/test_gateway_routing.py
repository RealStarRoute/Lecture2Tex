"""合并冲突后的请求入口必须保留网关识别与非网关直连分流。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json_to_tex as J

class GatewayRoutingTest(unittest.TestCase):
    def test_gateway_request_uses_authenticated_opener(self):
        request=Request('https://gateway.invalid/v1/chat/completions')
        with patch.object(J,'gateway_for',return_value=True), patch.object(J,'gateway_open',return_value='authenticated') as gateway, patch.object(J.urllib.request,'urlopen') as direct:
            self.assertEqual(J.open_request(request,timeout=7),'authenticated')
            gateway.assert_called_once_with(request,timeout=7)
            direct.assert_not_called()

    def test_local_request_preserves_direct_opener(self):
        request=Request('http://127.0.0.1:8080/v1/chat/completions')
        with patch.object(J,'gateway_for',return_value=False), patch.object(J,'gateway_open') as gateway, patch.object(J.urllib.request,'urlopen',return_value='local') as direct:
            self.assertEqual(J.open_request(request,timeout=5),'local')
            direct.assert_called_once_with(request,timeout=5)
            gateway.assert_not_called()
