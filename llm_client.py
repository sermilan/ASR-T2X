"""
SiliconFlow LLM 客户端
用于 ASR 结果融合和优化 - v2.0 逐段交叉验证版
"""

import requests
import json
import os
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from asr_client import Segment


class SiliconFlowLLM:
    """SiliconFlow LLM 客户端 - 逐段交叉验证"""

    API_URL = "https://api.siliconflow.cn/v1/chat/completions"

    # 基础模型配置
    MODELS = {
        "deepseek-v3": "deepseek-ai/DeepSeek-V3",
        "deepseek-r1": "deepseek-ai/DeepSeek-R1",
        "qwen-turbo": "Qwen/Qwen2.5-Turbo",
        "qwen-plus": "Qwen/Qwen2.5-14B-Instruct",
        "glm-z1-32b": "THUDM/GLM-Z1-32B-0414",
    }

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise ValueError("请提供 API Key 或设置环境变量 SILICONFLOW_API_KEY")

    def _get_available_models(self) -> Dict[str, str]:
        """获取所有可用模型"""
        try:
            from model_config import get_all_llm_models
            all_models = get_all_llm_models()
            return {**self.MODELS, **{name: config["id"] for name, config in all_models.items()}}
        except:
            return self.MODELS

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str = "deepseek-v3",
        temperature: float = 0.1,
        max_tokens: int = 500,
    ) -> str:
        """调用 LLM API"""
        available_models = self._get_available_models()

        if model not in available_models:
            raise ValueError(f"不支持的模型: {model}，可选: {list(available_models.keys())}")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": available_models[model],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        response = requests.post(
            self.API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code != 200:
            error_msg = response.text
            try:
                error_json = response.json()
                error_msg = error_json.get("error", {}).get("message", error_msg)
            except:
                pass
            raise LLMError(f"LLM API 请求失败 ({response.status_code}): {error_msg}")

        result = response.json()
        return result["choices"][0]["message"]["content"]

    def _has_timestamps(self, segments: List[Segment]) -> bool:
        """检查片段是否有有效时间戳"""
        if not segments:
            return False
        # 如果第一个片段 start=end=0，认为是无时戳格式
        return segments[0].start != 0 or segments[0].end != 0

    def fuse_transcriptions(
        self,
        results: Dict[str, List[Segment]],
        llm_model: str = "deepseek-v3",
    ) -> List[Segment]:
        """
        融合多个 ASR 模型的结果

        支持两种模式：
        1. 带时间戳：逐段交叉验证，保持时间戳
        2. 无时戳：整段文本交叉验证
        """
        if not results:
            return []

        if len(results) == 1:
            return list(results.values())[0]

        model_names = list(results.keys())

        # 检查各模型是否有时间戳
        has_ts = {name: self._has_timestamps(segs) for name, segs in results.items()}

        print(f"融合分析: {has_ts}")

        # 情况1：所有模型都有时间戳 - 逐段融合
        if all(has_ts.values()):
            return self._fuse_with_timestamps(results, llm_model)

        # 情况2：所有模型都无时戳 - 整段融合
        if not any(has_ts.values()):
            return self._fuse_without_timestamps(results, llm_model)

        # 情况3：混合情况 - 按结构分组分别融合
        print("警告: 模型输出结构不同（有的有时间戳，有的没有），将分别处理")
        ts_models = [m for m in model_names if has_ts[m]]
        no_ts_models = [m for m in model_names if not has_ts[m]]

        fused_results = []

        if ts_models:
            ts_results = {m: results[m] for m in ts_models}
            fused_results.extend(self._fuse_with_timestamps(ts_results, llm_model))

        if no_ts_models:
            no_ts_results = {m: results[m] for m in no_ts_models}
            fused_results.extend(self._fuse_without_timestamps(no_ts_results, llm_model))

        return fused_results

    def _fuse_with_timestamps(
        self,
        results: Dict[str, List[Segment]],
        llm_model: str,
    ) -> List[Segment]:
        """带时间戳的逐段融合"""
        model_names = list(results.keys())
        primary_model = max(model_names, key=lambda m: len(results[m]))
        other_models = [m for m in model_names if m != primary_model]
        primary_segments = results[primary_model]

        print(f"带时间戳融合: 主模型={primary_model}, 片段数={len(primary_segments)}")

        fused_segments = []

        for idx, primary_seg in enumerate(primary_segments):
            candidate_texts = {}
            for model_name in other_models:
                text = self._find_text_at_time(
                    results[model_name],
                    primary_seg.start,
                    primary_seg.end
                )
                if text:
                    candidate_texts[model_name] = text

            if not candidate_texts:
                fused_segments.append(primary_seg)
                continue

            best_text = self._cross_validate_text(
                primary_model, primary_seg.text,
                candidate_texts,
                llm_model
            )

            if best_text:
                fused_segments.append(Segment(
                    start=primary_seg.start,
                    end=primary_seg.end,
                    text=best_text
                ))
            else:
                fused_segments.append(primary_seg)

        return fused_segments

    def _fuse_without_timestamps(
        self,
        results: Dict[str, List[Segment]],
        llm_model: str,
    ) -> List[Segment]:
        """无时戳的整段融合"""
        model_names = list(results.keys())

        # 收集所有模型的完整文本
        full_texts = {}
        for name in model_names:
            # 无时戳模型通常只有一个片段
            text = " ".join([seg.text for seg in results[name]])
            full_texts[name] = text

        print(f"无时戳融合: 模型={model_names}")

        # 使用 LLM 交叉验证整段文本
        best_text = self._cross_validate_text(
            model_names[0], full_texts[model_names[0]],
            {k: v for k, v in full_texts.items() if k != model_names[0]},
            llm_model
        )

        # 返回单片段结果（无时戳）
        return [Segment(start=0, end=0, text=best_text or full_texts[model_names[0]])]

    def _cross_validate_text(
        self,
        primary_model: str,
        primary_text: str,
        candidate_texts: Dict[str, str],
        llm_model: str,
    ) -> str:
        """调用 LLM 交叉验证文本"""
        system_prompt = """你是一位专业的语音识别校对专家。你的任务是交叉验证多个ASR模型对同一段音频的识别结果，选择最准确的文本。

规则：
1. 仔细对比所有候选文本的差异
2. 选择语义最通顺、最符合上下文的版本
3. 专业术语优先选择更准确的拼写
4. 只输出最终选择的文本，不要解释
5. 保持原文的语言（中文或英文）"""

        candidates_text = f"主模型 ({primary_model}): {primary_text}\n"
        for model_name, text in candidate_texts.items():
            candidates_text += f"{model_name}: {text}\n"

        user_prompt = f"""候选识别结果：
{candidates_text}

请输出最准确的文本（只输出文本内容，不要解释）："""

        try:
            best_text = self._call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=llm_model,
                temperature=0.1,
                max_tokens=2000,
            )
            return best_text.strip().strip('"').strip("'")
        except Exception as e:
            print(f"警告: 验证失败: {e}")
            return primary_text

        print(f"融合完成: 输出片段数={len(fused_segments)}")
        return fused_segments

    def _find_text_at_time(
        self,
        segments: List[Segment],
        start: float,
        end: float,
        tolerance: float = 0.3,
    ) -> str:
        """找到与给定时间范围最匹配的文本"""
        best_match = ""
        best_overlap = 0

        for seg in segments:
            # 计算时间重叠
            overlap_start = max(seg.start, start - tolerance)
            overlap_end = min(seg.end, end + tolerance)
            overlap = max(0, overlap_end - overlap_start)

            # 找重叠最多的片段
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = seg.text

        return best_match

    def optimize_transcription(
        self,
        segments: List[Segment],
        enable_punctuation: bool = True,
        enable_fluency: bool = True,
        enable_segmentation: bool = False,
        llm_model: str = "deepseek-v3",
    ) -> List[Segment]:
        """
        优化转录结果的可读性 - 批量处理模式

        Args:
            segments: 原始转录片段
            enable_punctuation: 启用智能标点
            enable_fluency: 启用流畅性优化
            enable_segmentation: 启用智能分段
            llm_model: 使用的LLM模型

        Returns:
            优化后的 Segment 列表
        """
        if not segments:
            return []

        if not any([enable_punctuation, enable_fluency, enable_segmentation]):
            return segments

        # 如果片段太多，分批处理，每批最多 50 段
        BATCH_SIZE = 50
        if len(segments) > BATCH_SIZE:
            print(f"[DEBUG] 片段数 {len(segments)} 超过 {BATCH_SIZE}，分批处理")
            all_optimized = []
            for i in range(0, len(segments), BATCH_SIZE):
                batch = segments[i:i + BATCH_SIZE]
                print(f"[DEBUG] 处理批次 {i//BATCH_SIZE + 1}/{(len(segments)-1)//BATCH_SIZE + 1}, 片段 {i}-{min(i+BATCH_SIZE, len(segments))}")
                optimized_batch = self._optimize_batch(
                    batch, enable_punctuation, enable_fluency, enable_segmentation, llm_model
                )
                all_optimized.extend(optimized_batch)
            return all_optimized
        else:
            return self._optimize_batch(segments, enable_punctuation, enable_fluency, enable_segmentation, llm_model)

    def _optimize_batch(
        self,
        segments: List[Segment],
        enable_punctuation: bool,
        enable_fluency: bool,
        enable_segmentation: bool,
        llm_model: str,
    ) -> List[Segment]:
        """批量优化一组片段"""

        # 构建优化指令
        optimization_items = []
        if enable_punctuation:
            optimization_items.append("添加适当的标点符号")
        if enable_fluency:
            optimization_items.append("修正识别错误，优化语句流畅度")
        if enable_segmentation:
            optimization_items.append("根据语义分段（如需）")

        system_prompt = f"""你是一位专业的文本编辑。请对以下语音识别文本片段进行批量优化。

优化要求：{', '.join(optimization_items)}

约束：
1. 只优化文本内容，不要改变时间戳
2. 保持每个片段独立，不要合并
3. 不要增删内容，只做表达优化
4. 严格按照指定格式输出，每行一个片段

输出格式（严格遵循）：
1. [优化后的文本1]
2. [优化后的文本2]
..."""

        # 构建输入文本
        segments_text = ""
        for i, seg in enumerate(segments):
            segments_text += f"{i+1}. [{seg.start_formatted} - {seg.end_formatted}] {seg.text}\n"

        user_prompt = f"""请优化以下 {len(segments)} 个语音片段：

{segments_text}

请按格式输出优化后的文本（只输出片段内容，每行一个）："""

        try:
            print(f"[DEBUG] 调用 LLM 批量优化 {len(segments)} 个片段")
            optimized_text = self._call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=llm_model,
                temperature=0.2,
                max_tokens=min(4000, len(segments) * 100),  # 动态计算 token
            )
            print(f"[DEBUG] LLM 返回长度: {len(optimized_text)}")

            # 解析返回结果
            optimized_lines = []
            for line in optimized_text.strip().split('\n'):
                line = line.strip()
                # 移除行号前缀（如 "1. " 或 "1."）
                if line:
                    match = __import__('re').match(r'^\d+[.\s]*(.+)$', line)
                    if match:
                        optimized_lines.append(match.group(1).strip().strip('"').strip("'"))
                    else:
                        optimized_lines.append(line.strip('"').strip("'"))

            print(f"[DEBUG] 解析到 {len(optimized_lines)} 行优化文本")

            # 构建优化后的片段
            optimized_segments = []
            for i, seg in enumerate(segments):
                if i < len(optimized_lines) and optimized_lines[i]:
                    optimized_segments.append(Segment(
                        start=seg.start,
                        end=seg.end,
                        text=optimized_lines[i]
                    ))
                else:
                    # 如果解析失败，保留原文
                    optimized_segments.append(seg)

            return optimized_segments

        except Exception as e:
            print(f"[DEBUG] 批量优化失败: {e}")
            # 失败时返回原始片段
            return segments


class LLMError(Exception):
    """LLM API 错误"""
    pass


class SegmentAligner:
    """ASR 片段对齐工具 - 保留用于兼容性"""

    def align_segments(
        self,
        segments_list: List[List[Segment]],
        model_names: List[str],
        tolerance: float = 1.0,
    ) -> List[Any]:
        """保留用于兼容性，新版已不再使用复杂对齐"""
        return []


if __name__ == "__main__":
    print("SiliconFlow LLM 客户端模块 v2.0 - 逐段交叉验证")
    print(f"支持的模型: {list(SiliconFlowLLM.MODELS.keys())}")
