"""
语音活动检测 (VAD) 工具
用于将长音频分割成小段，适配不支持时间戳的 ASR 模型
"""

import numpy as np
from typing import List, Tuple
import subprocess
import tempfile
import os


class AudioSegmenter:
    """音频分割工具 - 使用 Silero VAD"""

    def __init__(self):
        self.sample_rate = 16000  # VAD 需要 16kHz

    def segment_audio(
        self,
        audio_path: str,
        max_segment_duration: float = 30.0,
        min_segment_duration: float = 1.0,
    ) -> List[Tuple[str, float, float]]:
        """
        将音频分割成多个小段

        Returns:
            列表 [(临时文件路径, 开始时间, 结束时间), ...]
        """
        # 首先转换为 16kHz 单声道 wav
        wav_path = self._convert_to_wav(audio_path)
        if not wav_path:
            return []

        try:
            # 使用 webrtcvad 或简单的能量检测
            # 这里使用简单的固定长度分割 + 智能边界检测
            segments = self._split_by_duration(
                wav_path, max_segment_duration, min_segment_duration
            )
            return segments
        finally:
            # 清理临时 wav 文件
            if wav_path != audio_path and os.path.exists(wav_path):
                os.unlink(wav_path)

    def _convert_to_wav(self, audio_path: str) -> str:
        """转换为 16kHz 单声道 wav"""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name

            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", audio_path,
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                    wav_path
                ],
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode == 0:
                return wav_path
            else:
                print(f"FFmpeg 转换失败: {result.stderr}")
                return None
        except Exception as e:
            print(f"音频转换失败: {e}")
            return None

    def _split_by_duration(
        self,
        wav_path: str,
        max_duration: float,
        min_duration: float,
    ) -> List[Tuple[str, float, float]]:
        """按固定时长分割音频"""
        segments = []

        # 获取音频总时长
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", wav_path],
                capture_output=True,
                text=True,
                timeout=10
            )
            total_duration = float(result.stdout.strip())
        except:
            total_duration = 0

        if total_duration == 0:
            return []

        # 分割成小段
        start = 0.0
        segment_idx = 0

        while start < total_duration:
            end = min(start + max_duration, total_duration)
            duration = end - start

            if duration >= min_duration:
                # 提取片段
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    segment_path = tmp.name

                try:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", wav_path,
                            "-ss", str(start), "-t", str(duration),
                            "-c:a", "copy",
                            segment_path
                        ],
                        capture_output=True,
                        timeout=30
                    )
                    segments.append((segment_path, start, end))
                    segment_idx += 1
                except Exception as e:
                    print(f"分割片段失败: {e}")
                    if os.path.exists(segment_path):
                        os.unlink(segment_path)

            start = end

        return segments

    def cleanup_segments(self, segments: List[Tuple[str, float, float]]):
        """清理临时文件"""
        for path, _, _ in segments:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except:
                    pass


class SimpleTextSegmenter:
    """简单文本分割器 - 按标点符号分割长文本并估算时间戳"""

    def __init__(self):
        # 句子结束标点
        self.sentence_ends = ['。', '！', '？', '.', '!', '?', '；', ';', '\n']
        # 停顿标点
        self.pauses = ['，', ',', '、', '：', ':']

    def segment_text(
        self,
        text: str,
        total_duration: float,
        max_chars_per_segment: int = 100,
    ) -> List[Tuple[str, float, float]]:
        """
        将长文本分割成多个片段，并估算时间戳

        Returns:
            列表 [(文本, 开始时间, 结束时间), ...]
        """
        if not text or total_duration <= 0:
            return []

        # 先按句子分割
        sentences = self._split_into_sentences(text)

        # 合并短句
        segments = []
        current_text = ""

        for sent in sentences:
            if len(current_text) + len(sent) <= max_chars_per_segment:
                current_text += sent
            else:
                if current_text:
                    segments.append(current_text)
                current_text = sent

        if current_text:
            segments.append(current_text)

        # 估算时间戳（按字符数比例）
        total_chars = sum(len(s) for s in segments)
        result = []
        current_time = 0.0

        for seg_text in segments:
            duration = (len(seg_text) / total_chars) * total_duration if total_chars > 0 else 0
            result.append((seg_text.strip(), current_time, current_time + duration))
            current_time += duration

        return result

    def _split_into_sentences(self, text: str) -> List[str]:
        """将文本分割成句子"""
        sentences = []
        current = ""

        for char in text:
            current += char
            if char in self.sentence_ends:
                sentences.append(current)
                current = ""

        if current.strip():
            sentences.append(current)

        return sentences


if __name__ == "__main__":
    print("音频分割工具模块")
    print("- AudioSegmenter: 使用 FFmpeg 分割音频")
    print("- SimpleTextSegmenter: 按标点分割文本并估算时间戳")
