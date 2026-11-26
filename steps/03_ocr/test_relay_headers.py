"""中转归属标签：未配置时保持原请求，中文标签使用 ASCII 安全编码。"""
import os
import unittest
from unittest.mock import patch
from urllib.parse import unquote
from api_base import relay_headers

class RelayHeadersTest(unittest.TestCase):
    def test_no_metadata(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(relay_headers(), {})

    def test_chinese_job_and_stage_roundtrip(self):
        with patch.dict(os.environ, {'LECTURE_API_JOB': '物理 第3讲', 'LECTURE_API_STAGE': '⑤ 互证'}, clear=True):
            headers = relay_headers()
            self.assertEqual(unquote(headers['X-Lecture-Job']), '物理 第3讲')
            self.assertEqual(unquote(headers['X-Lecture-Stage']), '⑤ 互证')
            for value in headers.values():
                value.encode('ascii')

    def test_partial_metadata_and_length_bound(self):
        with patch.dict(os.environ, {'LECTURE_API_JOB': '课' * 200, 'LECTURE_API_STAGE': '  '}, clear=True):
            headers = relay_headers()
            self.assertEqual(set(headers), {'X-Lecture-Job'})
            self.assertEqual(len(unquote(headers['X-Lecture-Job'])), 120)
