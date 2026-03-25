"""
导出模块：支持 Excel、Markdown、纯文本格式
"""

import pandas as pd
import io
from typing import List
from datetime import datetime
from asr_client import Segment


class BaseExporter:
    """导出器基类"""

    def __init__(self, segments: List[Segment]):
        self.segments = segments

    def export(self) -> bytes:
        """导出为字节数据"""
        raise NotImplementedError

    def get_filename(self, base_name: str = "transcription") -> str:
        """获取导出文件名"""
        raise NotImplementedError


class ExcelExporter(BaseExporter):
    """Excel 导出器 - 详细表格格式"""

    def export(self) -> bytes:
        """导出为 Excel 格式"""
        # 准备数据
        data = []
        for seg in self.segments:
            data.append({
                "开始时间": seg.start_formatted,
                "结束时间": seg.end_formatted,
                "持续时间": seg.duration_formatted,
                "文本": seg.text,
            })

        # 创建 DataFrame
        df = pd.DataFrame(data)

        # 导出到内存
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="转录结果")

            # 获取工作表以调整格式
            worksheet = writer.sheets["转录结果"]

            # 调整列宽
            column_widths = {
                "A": 15,  # 开始时间
                "B": 15,  # 结束时间
                "C": 12,  # 持续时间
                "D": 60,  # 文本
            }
            for col, width in column_widths.items():
                worksheet.column_dimensions[col].width = width

        output.seek(0)
        return output.getvalue()

    def get_filename(self, base_name: str = "transcription") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}.xlsx"


class MarkdownExporter(BaseExporter):
    """Markdown 导出器 - 带时间戳的引用块格式"""

    def export(self) -> bytes:
        """导出为 Markdown 格式"""
        lines = []
        lines.append("# 音频转录结果\n")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        lines.append(f"总片段数: {len(self.segments)}\n")
        lines.append("---\n")

        for i, seg in enumerate(self.segments, 1):
            # 时间戳标题
            lines.append(f"\n## [{seg.start_formatted} - {seg.end_formatted}]\n")
            # 文本内容（引用块）
            lines.append(f"> {seg.text}\n")

        content = "\n".join(lines)
        return content.encode("utf-8")

    def get_filename(self, base_name: str = "transcription") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}.md"


class TextExporter(BaseExporter):
    """纯文本导出器"""

    def __init__(self, segments: List[Segment], include_timestamps: bool = True):
        super().__init__(segments)
        self.include_timestamps = include_timestamps

    def export(self) -> bytes:
        """导出为纯文本格式"""
        lines = []
        lines.append("音频转录结果")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"总片段数: {len(self.segments)}")
        lines.append("-" * 50)
        lines.append("")

        for seg in self.segments:
            if self.include_timestamps:
                lines.append(f"[{seg.start_formatted}] {seg.text}")
            else:
                lines.append(seg.text)

        content = "\n".join(lines)
        return content.encode("utf-8")

    def get_filename(self, base_name: str = "transcription") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_with_time" if self.include_timestamps else ""
        return f"{base_name}_{timestamp}{suffix}.txt"


class SRTExporter(BaseExporter):
    """SRT 字幕导出器（额外赠送）"""

    def export(self) -> bytes:
        """导出为 SRT 字幕格式"""
        lines = []

        for i, seg in enumerate(self.segments, 1):
            # 序号
            lines.append(str(i))
            # 时间轴 00:00:00,000 --> 00:00:05,000
            start = self._format_srt_time(seg.start)
            end = self._format_srt_time(seg.end)
            lines.append(f"{start} --> {end}")
            # 文本
            lines.append(seg.text)
            lines.append("")  # 空行分隔

        content = "\n".join(lines)
        return content.encode("utf-8")

    def _format_srt_time(self, seconds: float) -> str:
        """格式化为 SRT 时间格式 HH:MM:SS,mmm"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def get_filename(self, base_name: str = "transcription") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}.srt"


def get_exporter(format_type: str, segments: List[Segment]) -> BaseExporter:
    """
    根据格式类型获取导出器

    Args:
        format_type: excel / markdown / text / text_no_time / srt
        segments: 转录片段列表
    """
    exporters = {
        "excel": ExcelExporter,
        "markdown": MarkdownExporter,
        "md": MarkdownExporter,
        "text": lambda s: TextExporter(s, include_timestamps=True),
        "text_no_time": lambda s: TextExporter(s, include_timestamps=False),
        "txt": lambda s: TextExporter(s, include_timestamps=True),
        "srt": SRTExporter,
    }

    if format_type not in exporters:
        raise ValueError(f"不支持的导出格式: {format_type}，可选: {list(exporters.keys())}")

    return exporters[format_type](segments)


if __name__ == "__main__":
    # 测试代码
    test_segments = [
        Segment(start=0.5, end=3.2, text="这是第一段测试文本"),
        Segment(start=3.5, end=6.8, text="这是第二段测试文本"),
    ]

    print("测试导出功能...")

    # 测试 Excel
    excel_exp = ExcelExporter(test_segments)
    excel_data = excel_exp.export()
    print(f"Excel 导出成功: {len(excel_data)} bytes")

    # 测试 Markdown
    md_exp = MarkdownExporter(test_segments)
    md_data = md_exp.export()
    print(f"Markdown 导出成功: {len(md_data)} bytes")

    # 测试 Text
    txt_exp = TextExporter(test_segments, include_timestamps=True)
    txt_data = txt_exp.export()
    print(f"Text 导出成功: {len(txt_data)} bytes")
