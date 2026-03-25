"""
SiliconFlow ASR API 客户端
支持模型：SenseVoiceSmall, TeleSpeechASR
"""

import requests
import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# 导入文本分割器
from audio_segmenter import SimpleTextSegmenter


@dataclass
class Segment:
    """转录片段"""
    start: float      # 开始时间（秒）
    end: float        # 结束时间（秒）
    text: str         # 转录文本

    @property
    def duration(self) -> float:
        """持续时间（秒）"""
        return self.end - self.start

    def format_time(self, seconds: float) -> str:
        """格式化为 HH:MM:SS.mmm"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

    @property
    def start_formatted(self) -> str:
        return self.format_time(self.start)

    @property
    def end_formatted(self) -> str:
        return self.format_time(self.end)

    @property
    def duration_formatted(self) -> str:
        return f"{self.duration:.2f}s"


class SiliconFlowASR:
    """SiliconFlow ASR API 客户端"""

    API_URL = "https://api.siliconflow.cn/v1/audio/transcriptions"

    # 支持的模型
    MODELS = {
        "SenseVoiceSmall": "FunAudioLLM/SenseVoiceSmall",
        "TeleSpeechASR": "TeleAI/TeleSpeechASR",
    }

    # 支持的语言
    LANGUAGES = {
        "auto": "自动检测",
        "zh": "中文",
        "en": "英文",
        "ja": "日语",
        "ko": "韩语",
        "yue": "粤语",
    }

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化客户端

        Args:
            api_key: SiliconFlow API Key，默认从环境变量 SILICONFLOW_API_KEY 读取
        """
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise ValueError(
                "请提供 API Key 或设置环境变量 SILICONFLOW_API_KEY"
            )

    def transcribe(
        self,
        audio_path: str,
        model: str = "SenseVoiceSmall",
        language: str = "auto",
        timeout: int = 300,
    ) -> List[Segment]:
        """
        转录音频文件

        Args:
            audio_path: 音频文件路径
            model: 模型名称，可选 SenseVoiceSmall / TeleSpeechASR
            language: 语言代码，auto 表示自动检测
            timeout: 请求超时时间（秒）

        Returns:
            Segment 列表，每个包含时间戳和文本
        """
        if model not in self.MODELS:
            raise ValueError(f"不支持的模型: {model}，可选: {list(self.MODELS.keys())}")

        # 准备请求
        headers = {
            "Authorization": f"Bearer {self.api_key}"
        }

        data: Dict[str, Any] = {
            "model": self.MODELS[model],
            "response_format": "verbose_json",
        }

        # 注意：SiliconFlow API 可能不支持 timestamp_granularities 参数
        # 如果需要时间戳，可能需要使用其他参数或 API 端点

        if language != "auto":
            data["language"] = language

        # 发送请求
        with open(audio_path, "rb") as f:
            files = {"file": f}
            response = requests.post(
                self.API_URL,
                files=files,
                data=data,
                headers=headers,
                timeout=timeout,
            )

        # 处理响应
        if response.status_code != 200:
            error_msg = response.text
            try:
                error_json = response.json()
                error_msg = error_json.get("error", {}).get("message", error_msg)
            except:
                pass
            raise APIError(f"API 请求失败 ({response.status_code}): {error_msg}")

        result = response.json()
        return self._parse_response(result, model)

    def transcribe_parallel(
        self,
        audio_path: str,
        models: List[str],
        language: str = "auto",
        timeout: int = 300,
        max_workers: int = 2,
    ) -> Dict[str, List[Segment]]:
        """
        并行转录音频文件，使用多个模型

        Args:
            audio_path: 音频文件路径
            models: 模型名称列表，可选 SenseVoiceSmall / TeleSpeechASR
            language: 语言代码，auto 表示自动检测
            timeout: 每个请求的超时时间（秒）
            max_workers: 最大并行工作线程数

        Returns:
            字典 {model_name: segments_list}
        """
        results = {}
        errors = {}

        def transcribe_model(model: str) -> Tuple[str, List[Segment]]:
            """单个模型的转录任务"""
            try:
                segments = self.transcribe(
                    audio_path=audio_path,
                    model=model,
                    language=language,
                    timeout=timeout,
                )
                return model, segments
            except Exception as e:
                return model, e

        # 并行执行转录
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_model = {
                executor.submit(transcribe_model, model): model
                for model in models
            }

            for future in as_completed(future_to_model):
                model = future_to_model[future]
                try:
                    model_name, result = future.result()
                    if isinstance(result, Exception):
                        errors[model_name] = str(result)
                    else:
                        results[model_name] = result
                except Exception as e:
                    errors[model] = str(e)

        # 如果有错误，打印警告
        if errors:
            for model, error in errors.items():
                print(f"警告: 模型 {model} 转录失败: {error}")

        return results

    def _parse_response(self, data: Dict[str, Any], model: str = "") -> List[Segment]:
        """解析 API 响应为 Segment 列表"""
        segments = []

        # verbose_json 格式包含 segments 字段 (如 TeleSpeechASR)
        if "segments" in data:
            for seg in data["segments"]:
                segment = Segment(
                    start=seg.get("start", 0),
                    end=seg.get("end", 0),
                    text=seg.get("text", "").strip(),
                )
                if segment.text:
                    segments.append(segment)
        # 有些API返回chunks
        elif "chunks" in data:
            for chunk in data["chunks"]:
                segment = Segment(
                    start=chunk.get("timestamp", [0, 0])[0] if isinstance(chunk.get("timestamp"), list) else chunk.get("start", 0),
                    end=chunk.get("timestamp", [0, 0])[1] if isinstance(chunk.get("timestamp"), list) else chunk.get("end", 0),
                    text=chunk.get("text", "").strip(),
                )
                if segment.text:
                    segments.append(segment)
        elif "text" in data:
            # 只返回 text 的模型（如 SenseVoiceSmall）
            text = data.get("text", "").strip()
            if text:
                # 标记为无时戳格式（start=end=0 表示无时戳）
                segments.append(Segment(start=0, end=0, text=text))

        return segments


    def _get_audio_duration(self, audio_path: str) -> float:
        """获取音频文件时长（秒）"""
        try:
            import subprocess
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                return float(result.stdout.strip())
        except Exception as e:
            print(f"[DEBUG] 获取音频时长失败: {e}")
        return 0.0


class APIError(Exception):
    """API 错误"""
    pass


class SiliconFlowASRTester:
    """SiliconFlow API 测试工具"""

    @staticmethod
    def test_connection(api_key: str) -> tuple[bool, str]:
        """
        测试 API 连接

        Args:
            api_key: SiliconFlow API Key

        Returns:
            (是否成功, 消息)
        """
        if not api_key:
            return False, "API Key 不能为空"

        if not api_key.startswith("sk-"):
            return False, "API Key 格式错误，应以 'sk-' 开头"

        try:
            # 发送一个简单的模型列表请求来验证 API Key
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }

            # 使用语音模型列表接口测试
            response = requests.get(
                "https://api.siliconflow.cn/v1/models",
                headers=headers,
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                # 检查是否包含 ASR 模型
                models = data.get("data", [])
                asr_models = [m for m in models if "audio" in m.get("id", "") or "speech" in m.get("id", "")]

                if asr_models:
                    model_names = [m.get("id", "") for m in asr_models[:3]]
                    return True, f"连接成功！发现 {len(asr_models)} 个语音模型: {', '.join(model_names)}"
                else:
                    return True, "连接成功！API Key 有效"

            elif response.status_code == 401:
                return False, "API Key 无效或已过期，请检查 Key 是否正确"
            elif response.status_code == 403:
                return False, "API Key 权限不足，请确认已开通语音服务"
            else:
                return False, f"连接失败 (HTTP {response.status_code}): {response.text[:100]}"

        except requests.exceptions.Timeout:
            return False, "连接超时，请检查网络连接"
        except requests.exceptions.ConnectionError:
            return False, "网络连接错误，无法连接到 SiliconFlow 服务器"
        except Exception as e:
            return False, f"测试失败: {str(e)}"


if __name__ == "__main__":
    # 测试代码
    import tempfile

    # 创建测试用的虚拟音频文件（实际测试需要真实音频）
    print("SiliconFlow ASR 客户端测试")
    print(f"支持的模型: {list(SiliconFlowASR.MODELS.keys())}")
    print(f"支持的语言: {SiliconFlowASR.LANGUAGES}")
