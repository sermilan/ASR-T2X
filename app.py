"""
ASR 转录平台 - Streamlit Web 界面
支持 SiliconFlow API: SenseVoiceSmall, TeleSpeechASR
新增：多模型融合 + LLM 智能优化 + 灵活模型配置
"""

import streamlit as st
import os
import tempfile
from pathlib import Path
from typing import List, Dict

from asr_client import SiliconFlowASR, SiliconFlowASRTester, APIError, Segment
from llm_client import SiliconFlowLLM, LLMError
from exporters import (
    ExcelExporter,
    MarkdownExporter,
    TextExporter,
    SRTExporter,
)
from model_config import (
    get_all_asr_models,
    get_all_llm_models,
    init_model_config,
)

# 页面配置
st.set_page_config(
    page_title="ASR 转录平台",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 自定义 CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1f77b4;
    margin-bottom: 1rem;
}
.sub-header {
    font-size: 1.1rem;
    color: #666;
    margin-bottom: 2rem;
}
.result-table {
    font-size: 0.9rem;
}
.stButton>button {
    width: 100%;
}
.success-msg {
    padding: 1rem;
    background-color: #d4edda;
    border-left: 4px solid #28a745;
    color: #155724;
}
.error-msg {
    padding: 1rem;
    background-color: #f8d7da;
    border-left: 4px solid #dc3545;
    color: #721c24;
}
.model-tag {
    display: inline-block;
    padding: 0.15rem 0.4rem;
    margin: 0.1rem;
    background-color: #e3f2fd;
    border: 1px solid #2196f3;
    border-radius: 0.25rem;
    font-size: 0.8rem;
    color: #1976d2;
}
.config-section {
    margin-bottom: 0.5rem;
}
.sidebar-header {
    font-size: 1rem;
    font-weight: 600;
    color: #333;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化 session state"""
    defaults = {
        "transcription_result": None,
        "raw_results": None,
        "api_key": os.environ.get("SILICONFLOW_API_KEY", ""),
        "is_transcribing": False,
        "temp_audio_path": None,
        "api_tested": False,
        "api_test_result": None,
        "api_test_message": "",
        "show_comparison": False,
        "selected_asr_models": ["SenseVoiceSmall"],
        "selected_llm_model": "deepseek-v3",
        "enable_fusion": True,
        "enable_optimization": True,
        "enable_punctuation": True,
        "enable_fluency": True,
        "enable_segmentation": False,
        "language": "auto",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # 初始化模型配置
    init_model_config()


def render_sidebar():
    """渲染侧边栏 - 新的配置区域布局"""
    with st.sidebar:
        # ========== API 配置 ==========
        st.markdown('<div class="sidebar-header">🔑 API 配置</div>', unsafe_allow_html=True)

        api_key = st.text_input(
            "SiliconFlow API Key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-xxxxxxxxxxxxxxxx",
            help="从 https://siliconflow.cn 获取 API Key",
            label_visibility="collapsed",
        )

        # 如果 API Key 改变，重置测试状态
        if api_key != st.session_state.api_key:
            st.session_state.api_tested = False
            st.session_state.api_test_result = None
            st.session_state.api_test_message = ""

        st.session_state.api_key = api_key

        # API 测试按钮
        if api_key:
            test_col, status_col = st.columns([1, 2])
            with test_col:
                if st.button("🔍 测试", key="test_api", use_container_width=True):
                    with st.spinner("测试中..."):
                        success, message = SiliconFlowASRTester.test_connection(api_key)
                        st.session_state.api_tested = True
                        st.session_state.api_test_result = success
                        st.session_state.api_test_message = message

            with status_col:
                if st.session_state.api_tested:
                    if st.session_state.api_test_result:
                        st.success("✅ 连接正常")
                    else:
                        st.error("❌ 连接失败")

        st.divider()

        # ========== 模型配置（可展开） ==========
        st.markdown('<div class="sidebar-header">⚙️ 模型管理</div>', unsafe_allow_html=True)

        # 导入并渲染模型配置区域
        from model_config import render_model_config_section
        render_model_config_section()

        st.divider()

        # ========== ASR 转录设置 ==========
        st.markdown('<div class="sidebar-header">🎯 转录设置</div>', unsafe_allow_html=True)

        # 获取所有可用的 ASR 模型
        all_asr_models = get_all_asr_models()

        # ASR 模型选择（多选）
        selected_asr = st.multiselect(
            "选择 ASR 模型",
            options=list(all_asr_models.keys()),
            default=st.session_state.selected_asr_models,
            format_func=lambda x: f"{x} ({all_asr_models[x].get('description', '')})",
            help="选择多个模型将启用融合模式",
        )
        st.session_state.selected_asr_models = selected_asr if selected_asr else ["SenseVoiceSmall"]

        # 显示已选模型标签
        if selected_asr:
            tags = " ".join([f'<span class="model-tag">{m}</span>' for m in selected_asr])
            st.markdown(f"<div style='margin: 0.5rem 0;'>{tags}</div>", unsafe_allow_html=True)

        # 语言选择
        language = st.selectbox(
            "语言",
            options=["auto", "zh", "en", "ja", "ko", "yue"],
            format_func=lambda x: {
                "auto": "🌐 自动检测",
                "zh": "🇨🇳 中文",
                "en": "🇺🇸 英文",
                "ja": "🇯🇵 日语",
                "ko": "🇰🇷 韩语",
                "yue": "🇭🇰 粤语",
            }.get(x, x),
            index=["auto", "zh", "en", "ja", "ko", "yue"].index(st.session_state.language),
        )
        st.session_state.language = language

        st.divider()

        # ========== 语言模型优化设置 ==========
        st.markdown('<div class="sidebar-header">✨ 语言模型优化</div>', unsafe_allow_html=True)

        # 获取所有可用的 LLM 模型
        all_llm_models = get_all_llm_models()

        # 语言模型选择
        llm_model = st.selectbox(
            "选择语言模型",
            options=list(all_llm_models.keys()),
            index=list(all_llm_models.keys()).index(st.session_state.selected_llm_model)
            if st.session_state.selected_llm_model in all_llm_models else 0,
            format_func=lambda x: f"{x} ({all_llm_models[x].get('description', '')})",
            help="用于手动融合和优化",
        )
        st.session_state.selected_llm_model = llm_model

        st.info("转录完成后可使用下方优化功能")

        st.divider()

        # ========== 关于 ==========
        with st.expander("ℹ️ 关于"):
            st.markdown("""
            **ASR 转录平台 v2.1**

            支持多模型融合与语言模型优化

            [获取 API Key](https://siliconflow.cn)
            """)

    return (
        st.session_state.selected_asr_models,
        st.session_state.language,
        st.session_state.selected_llm_model,
    )


def render_upload_section():
    """渲染上传区域"""
    st.markdown("### 📁 上传音频文件")

    uploaded_file = st.file_uploader(
        "选择音频文件",
        type=["mp3", "m4a", "wav", "mp4", "webm", "mpeg", "mpga"],
        help="支持格式: mp3, m4a, wav, mp4, webm, mpeg",
    )

    return uploaded_file


def save_uploaded_file(uploaded_file) -> str:
    """保存上传的文件到临时目录"""
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


def do_transcription(
    audio_path: str,
    models: List[str],
    language: str,
):
    """执行转录 - 只返回原始结果"""
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    try:
        with progress_placeholder.container():
            st.markdown("#### 🔄 转录进度")
            progress_bar = st.progress(0)

        asr_client = SiliconFlowASR(api_key=st.session_state.api_key)
        lang_param = None if language == "auto" else language

        status_placeholder.info(f"🎙️ 正在使用 {len(models)} 个模型并行识别...")

        # 并行转录
        results = asr_client.transcribe_parallel(
            audio_path=audio_path,
            models=models,
            language=lang_param,
        )

        progress_bar.progress(100)

        # 存储原始结果
        st.session_state.raw_results = results

        if not results:
            st.error("❌ 所有模型转录失败")
            return

        # 默认显示第一个模型的结果
        first_model = list(results.keys())[0]
        st.session_state.transcription_result = results[first_model]
        st.session_state.current_model = first_model

        status_placeholder.success(f"✅ 转录完成！模型: {', '.join(results.keys())}")
        progress_placeholder.empty()

    except APIError as e:
        progress_placeholder.empty()
        status_placeholder.error(f"❌ ASR API 错误: {str(e)}")
    except Exception as e:
        progress_placeholder.empty()
        status_placeholder.error(f"❌ 错误: {str(e)}")


def render_optimization_section():
    """渲染手动优化操作区域 - 识别完成后显示"""
    raw_results = st.session_state.get("raw_results")
    if not raw_results:
        return

    st.markdown("---")
    st.markdown("### 🔧 结果优化")

    # 获取当前结果信息
    current_model = st.session_state.get("current_model", "")
    has_timestamps = raw_results.get(current_model, []) and (
        raw_results[current_model][0].start != 0 or raw_results[current_model][0].end != 0
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**模型融合**")
        if len(raw_results) >= 2:
            # 检查结构兼容性
            ts_models = []
            no_ts_models = []
            for name, segs in raw_results.items():
                if segs and (segs[0].start != 0 or segs[0].end != 0):
                    ts_models.append(name)
                else:
                    no_ts_models.append(name)

            if ts_models and no_ts_models:
                st.info(f"⚠️ 结构差异：{ts_models} 有时间戳，{no_ts_models} 无时戳")
                st.caption("将分别融合相同结构的模型")

            if st.button("🔄 融合多模型结果", use_container_width=True):
                with st.spinner("正在进行交叉验证..."):
                    llm_client = SiliconFlowLLM(api_key=st.session_state.api_key)
                    llm_model = st.session_state.selected_llm_model
                    fused = llm_client.fuse_transcriptions(raw_results, llm_model)
                    if fused:
                        st.session_state.transcription_result = fused
                        st.session_state.current_model = "融合结果"
                        st.success(f"✅ 融合完成！共 {len(fused)} 个片段")
                        st.rerun()
        else:
            st.caption("选择多个模型以启用融合")

    with col2:
        st.markdown("**文本优化**")
        llm_model = st.session_state.selected_llm_model

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            enable_punct = st.checkbox("智能标点", value=True, key="opt_punct")
            enable_fluent = st.checkbox("流畅性优化", value=True, key="opt_fluent")
        with opt_col2:
            enable_segment = st.checkbox("智能分段", value=False, key="opt_segment")

        if st.button("✨ 优化当前文本", use_container_width=True):
            current_segments = st.session_state.transcription_result
            if current_segments:
                with st.spinner("正在优化..."):
                    llm_client = SiliconFlowLLM(api_key=st.session_state.api_key)
                    optimized = llm_client.optimize_transcription(
                        segments=current_segments,
                        enable_punctuation=enable_punct,
                        enable_fluency=enable_fluent,
                        enable_segmentation=enable_segment,
                        llm_model=llm_model,
                    )
                    if optimized:
                        st.session_state.transcription_result = optimized
                        st.success(f"✅ 优化完成！共 {len(optimized)} 个片段")
                        st.rerun()


def render_model_selector():
    """渲染模型选择器 - 切换不同模型的结果"""
    raw_results = st.session_state.get("raw_results")
    if not raw_results or len(raw_results) == 1:
        return

    st.markdown("**查看原始结果**")

    cols = st.columns(len(raw_results))
    for idx, (model_name, segments) in enumerate(raw_results.items()):
        with cols[idx]:
            has_ts = segments and (segments[0].start != 0 or segments[0].end != 0)
            ts_icon = "⏱️" if has_ts else "📝"
            if st.button(f"{ts_icon} {model_name}", use_container_width=True):
                st.session_state.transcription_result = segments
                st.session_state.current_model = model_name
                st.rerun()
    """渲染多模型结果对比"""
    raw_results = st.session_state.get("raw_results")
    if not raw_results or len(raw_results) < 2:
        return

    st.markdown("---")
    st.markdown("### 🔍 多模型结果对比")

    # 创建对比表格
    model_names = list(raw_results.keys())

    # 找出最大片段数
    max_segments = max(len(segs) for segs in raw_results.values())

    comparison_data = []
    for i in range(max_segments):
        row = {"#": i + 1}
        for model_name in model_names:
            segments = raw_results[model_name]
            if i < len(segments):
                seg = segments[i]
                row[f"{model_name} (时间)"] = f"{seg.start_formatted} - {seg.end_formatted}"
                row[model_name] = seg.text
            else:
                row[f"{model_name} (时间)"] = "-"
                row[model_name] = "-"
        comparison_data.append(row)

    import pandas as pd
    df = pd.DataFrame(comparison_data)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )


def render_results():
    """渲染转录结果"""
    segments = st.session_state.transcription_result
    if not segments:
        return

    st.markdown("---")
    st.markdown("### 📝 转录结果")

    # 统计信息
    total_duration = sum(seg.duration for seg in segments)
    total_text = " ".join(seg.text for seg in segments)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("片段数", len(segments))
    with col2:
        st.metric("总时长", f"{total_duration:.1f}s")
    with col3:
        st.metric("总字数", len(total_text))

    # 数据表格
    st.markdown("#### 详细内容")

    # 转换为可编辑的表格数据
    table_data = []
    for i, seg in enumerate(segments):
        table_data.append({
            "#": i + 1,
            "开始时间": seg.start_formatted,
            "结束时间": seg.end_formatted,
            "持续时间": seg.duration_formatted,
            "文本": seg.text,
        })

    # 使用 dataframe 展示
    import pandas as pd
    df = pd.DataFrame(table_data)
    edited_df = st.data_editor(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "开始时间": st.column_config.TextColumn("开始时间", width="medium"),
            "结束时间": st.column_config.TextColumn("结束时间", width="medium"),
            "持续时间": st.column_config.TextColumn("持续时间", width="small"),
            "文本": st.column_config.TextColumn("文本", width="large"),
        },
        disabled=["#", "开始时间", "结束时间", "持续时间"],
    )

    # 如果用户编辑了文本，更新 session state
    if edited_df is not None and not edited_df.equals(df):
        for i, row in edited_df.iterrows():
            segments[i].text = row["文本"]
        st.session_state.transcription_result = segments

    return segments


def render_export_buttons(segments):
    """渲染导出按钮"""
    if not segments:
        return

    st.markdown("#### 📥 导出结果")

    col1, col2, col3, col4 = st.columns(4)

    # Excel 导出
    with col1:
        excel_exp = ExcelExporter(segments)
        excel_data = excel_exp.export()
        st.download_button(
            label="📊 Excel",
            data=excel_data,
            file_name=excel_exp.get_filename(),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    # Markdown 导出
    with col2:
        md_exp = MarkdownExporter(segments)
        md_data = md_exp.export()
        st.download_button(
            label="📝 Markdown",
            data=md_data,
            file_name=md_exp.get_filename(),
            mime="text/markdown",
            use_container_width=True,
        )

    # 纯文本（带时间戳）
    with col3:
        txt_exp = TextExporter(segments, include_timestamps=True)
        txt_data = txt_exp.export()
        st.download_button(
            label="📄 文本(带时间)",
            data=txt_data,
            file_name=txt_exp.get_filename(),
            mime="text/plain",
            use_container_width=True,
        )

    # 纯文本（不带时间戳）
    with col4:
        txt_exp2 = TextExporter(segments, include_timestamps=False)
        txt_data2 = txt_exp2.export()
        st.download_button(
            label="📄 纯文本",
            data=txt_data2,
            file_name=txt_exp2.get_filename(),
            mime="text/plain",
            use_container_width=True,
        )

    # SRT 字幕导出（第二行）
    col5, _, _, _ = st.columns(4)
    with col5:
        srt_exp = SRTExporter(segments)
        srt_data = srt_exp.export()
        st.download_button(
            label="🎬 SRT 字幕",
            data=srt_data,
            file_name=srt_exp.get_filename(),
            mime="text/plain",
            use_container_width=True,
        )


def main():
    """主函数"""
    init_session_state()

    # 页面标题
    st.markdown('<div class="main-header">🎙️ ASR 转录平台 v2.1</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">支持多模型融合与语言模型优化的智能语音识别工具</div>',
        unsafe_allow_html=True
    )

    # 侧边栏配置
    (
        selected_models,
        language,
        llm_model
    ) = render_sidebar()

    # 检查 API Key
    if not st.session_state.api_key:
        st.warning("⚠️ 请在左侧边栏输入 SiliconFlow API Key")
        st.info("获取方式: 访问 https://siliconflow.cn 注册并创建 API Key")
    elif not st.session_state.api_tested:
        st.info("ℹ️ 请输入 API Key 后点击「🔍 测试」按钮验证连接")

    # 文件上传
    uploaded_file = render_upload_section()

    if uploaded_file:
        st.success(f"✅ 已上传: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

        # 转录控制
        col1, col2 = st.columns([1, 3])

        with col1:
            transcribe_clicked = st.button(
                "🚀 开始转录",
                type="primary",
                disabled=st.session_state.is_transcribing or not uploaded_file,
                use_container_width=True,
            )

        with col2:
            if not selected_models:
                st.warning("⚠️ 请先在左侧选择至少一个 ASR 模型")

        if transcribe_clicked:
            if not st.session_state.api_key:
                st.error("❌ 请先输入 API Key")
            elif not st.session_state.api_tested:
                st.error("❌ 请先点击左侧「🔍 测试」按钮验证 API Key")
            elif not st.session_state.api_test_result:
                st.error("❌ API Key 验证失败，请检查 Key 是否正确")
            elif not selected_models:
                st.error("❌ 请至少选择一个 ASR 模型")
            else:
                # 保存文件并开始转录
                temp_path = save_uploaded_file(uploaded_file)
                st.session_state.temp_audio_path = temp_path
                do_transcription(
                    audio_path=temp_path,
                    models=selected_models,
                    language=language,
                )

    # 显示原始模型切换器（多模型时）
    render_model_selector()

    # 显示结果
    segments = render_results()

    # 手动优化操作区
    render_optimization_section()

    # 导出按钮
    if segments:
        render_export_buttons(segments)

    # 页脚
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #888;'>ASR 转录平台 v2.1 | Powered by SiliconFlow</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
