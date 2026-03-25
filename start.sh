#!/bin/bash

# ASR 转录平台启动脚本
# 支持通过 IP 地址访问（局域网/公网）

# 获取本机 IP
get_ip() {
    hostname -I 2>/dev/null | awk '{print $1}' || echo "unknown"
}

# 显示信息
echo "==================================="
echo "   ASR 转录平台启动中..."
echo "==================================="
echo ""
echo "访问地址:"
echo "  - 本机:    http://localhost:8501"
echo "  - 局域网:  http://$(get_ip):8501"
echo ""
echo "配置信息:"
echo "  - 监听地址: 0.0.0.0"
echo "  - 端口:     8501"
echo ""
echo "按 Ctrl+C 停止服务"
echo "==================================="
echo ""

# 检查端口是否被占用
if lsof -Pi :8501 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "⚠️ 端口 8501 已被占用，尝试关闭现有进程..."
    lsof -Pi :8501 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null
    sleep 1
fi

# 激活虚拟环境
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# 启动 Streamlit（使用配置文件 .streamlit/config.toml）
streamlit run app.py
