"""
模型配置管理模块
支持用户自定义添加/删除 ASR 和 LLM 模型
"""

from typing import Dict, Optional
import streamlit as st


# 默认 ASR 模型配置
DEFAULT_ASR_MODELS = {
    "SenseVoiceSmall": {
        "id": "FunAudioLLM/SenseVoiceSmall",
        "description": "效果好，支持多语言",
        "languages": ["zh", "en", "ja", "ko", "yue", "auto"],
    },
    "TeleSpeechASR": {
        "id": "TeleAI/TeleSpeechASR",
        "description": "电信领域优化",
        "languages": ["zh", "auto"],
    },
}

# 默认 LLM 模型配置
DEFAULT_LLM_MODELS = {
    "deepseek-v3": {
        "id": "deepseek-ai/DeepSeek-V3",
        "description": "通用能力强，性价比高",
        "max_tokens": 4000,
    },
    "deepseek-r1": {
        "id": "deepseek-ai/DeepSeek-R1",
        "description": "推理能力强",
        "max_tokens": 4000,
    },
    "qwen-turbo": {
        "id": "Qwen/Qwen2.5-Turbo",
        "description": "快速响应",
        "max_tokens": 4000,
    },
    "glm-z1-32b": {
        "id": "THUDM/GLM-Z1-32B-0414",
        "description": "清华 GLM 32B 推理模型",
        "max_tokens": 4000,
    },
}


def init_model_config():
    """初始化模型配置到 session state"""
    if "custom_asr_models" not in st.session_state:
        st.session_state.custom_asr_models = {}
    if "custom_llm_models" not in st.session_state:
        st.session_state.custom_llm_models = {}


def get_all_asr_models() -> Dict[str, dict]:
    """获取所有 ASR 模型（默认 + 自定义）"""
    init_model_config()
    return {**DEFAULT_ASR_MODELS, **st.session_state.custom_asr_models}


def get_all_llm_models() -> Dict[str, dict]:
    """获取所有 LLM 模型（默认 + 自定义）"""
    init_model_config()
    return {**DEFAULT_LLM_MODELS, **st.session_state.custom_llm_models}


def add_custom_asr_model(name: str, model_id: str, description: str = "") -> bool:
    """添加自定义 ASR 模型"""
    if not name or not model_id:
        return False
    if name in DEFAULT_ASR_MODELS or name in st.session_state.custom_asr_models:
        return False

    st.session_state.custom_asr_models[name] = {
        "id": model_id,
        "description": description or "自定义模型",
        "languages": ["auto"],
        "is_custom": True,
    }
    return True


def add_custom_llm_model(name: str, model_id: str, description: str = "", max_tokens: int = 4000) -> bool:
    """添加自定义 LLM 模型"""
    if not name or not model_id:
        return False
    if name in DEFAULT_LLM_MODELS or name in st.session_state.custom_llm_models:
        return False

    st.session_state.custom_llm_models[name] = {
        "id": model_id,
        "description": description or "自定义模型",
        "max_tokens": max_tokens,
        "is_custom": True,
    }
    return True


def remove_custom_asr_model(name: str) -> bool:
    """删除自定义 ASR 模型"""
    if name in st.session_state.custom_asr_models:
        del st.session_state.custom_asr_models[name]
        return True
    return False


def remove_custom_llm_model(name: str) -> bool:
    """删除自定义 LLM 模型"""
    if name in st.session_state.custom_llm_models:
        del st.session_state.custom_llm_models[name]
        return True
    return False


def render_model_config_section():
    """渲染模型配置区域"""
    init_model_config()

    # ASR 模型配置
    with st.expander("🎯 ASR 模型配置", expanded=False):
        st.markdown("**内置模型**")
        all_asr = get_all_asr_models()

        for name, config in all_asr.items():
            col1, col2, col3 = st.columns([2, 3, 1])
            with col1:
                st.text(name)
            with col2:
                st.caption(f"{config['id']} - {config.get('description', '')}")
            with col3:
                if config.get("is_custom"):
                    if st.button("🗑️", key=f"del_asr_{name}", help="删除"):
                        remove_custom_asr_model(name)
                        st.rerun()

        st.divider()
        st.markdown("**添加自定义 ASR 模型**")

        new_asr_name = st.text_input("模型名称", key="new_asr_name", placeholder="如: WhisperLarge")
        new_asr_id = st.text_input("模型ID", key="new_asr_id", placeholder="如: openai/whisper-large-v3")
        new_asr_desc = st.text_input("描述", key="new_asr_desc", placeholder="可选描述")

        if st.button("➕ 添加 ASR 模型", key="add_asr_btn"):
            if new_asr_name and new_asr_id:
                if add_custom_asr_model(new_asr_name, new_asr_id, new_asr_desc):
                    st.success(f"✅ 已添加 {new_asr_name}")
                    st.rerun()
                else:
                    st.error("❌ 模型名称已存在或参数无效")
            else:
                st.warning("⚠️ 请填写模型名称和ID")

    # LLM 模型配置
    with st.expander("🤖 LLM 模型配置", expanded=False):
        st.markdown("**内置模型**")
        all_llm = get_all_llm_models()

        for name, config in all_llm.items():
            col1, col2, col3 = st.columns([2, 3, 1])
            with col1:
                st.text(name)
            with col2:
                st.caption(f"{config['id']} - {config.get('description', '')}")
            with col3:
                if config.get("is_custom"):
                    if st.button("🗑️", key=f"del_llm_{name}", help="删除"):
                        remove_custom_llm_model(name)
                        st.rerun()

        st.divider()
        st.markdown("**添加自定义 LLM 模型**")

        new_llm_name = st.text_input("模型名称", key="new_llm_name", placeholder="如: QwenMax")
        new_llm_id = st.text_input("模型ID", key="new_llm_id", placeholder="如: Qwen/Qwen-Max")
        new_llm_desc = st.text_input("描述", key="new_llm_desc", placeholder="可选描述")

        if st.button("➕ 添加 LLM 模型", key="add_llm_btn"):
            if new_llm_name and new_llm_id:
                if add_custom_llm_model(new_llm_name, new_llm_id, new_llm_desc):
                    st.success(f"✅ 已添加 {new_llm_name}")
                    st.rerun()
                else:
                    st.error("❌ 模型名称已存在或参数无效")
            else:
                st.warning("⚠️ 请填写模型名称和ID")
