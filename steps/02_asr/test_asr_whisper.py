"""流式 Whisper 输入的时间轴回归测试。"""
import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import asr_whisper as whisper


class StreamTest(unittest.TestCase):
    def test_chunks_are_bounded_and_keep_original_timestamps(self):
        asr = Mock()
        asr.transcribe.side_effect = [
            whisper.Transcript("第一块", [whisper.Segment(start=0.25, end=0.75, text="第一块")],
                               language="zh", language_probability=0.9),
            whisper.Transcript("第二块", [whisper.Segment(start=0.1, end=0.4, text="第二块")],
                               language="zh", language_probability=0.8),
        ]
        decoder = Mock()
        decoder.stdout = io.BytesIO(b"\x00\x00" * 24000)
        decoder.wait.return_value = 0
        with patch.object(whisper.subprocess, "Popen") as popen:
            popen.return_value.__enter__.return_value = decoder
            result = whisper.transcribe_stream(asr, Path("test.ts"), 1, language="zh")

        self.assertEqual([len(call.args[0]) for call in asr.transcribe.call_args_list], [16000, 8000])
        self.assertEqual(result.duration, 1.5)
        self.assertEqual(result.text, "第一块第二块")
        self.assertEqual([(part.start, part.end) for part in result.segments],
                         [(0.25, 0.75), (1.1, 1.4)])


if __name__ == "__main__":
    unittest.main()
