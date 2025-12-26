#!/bin/bash
#网络加速
export HF_ENDPOINT=https://hf-mirror.com

# # 模型名称
MODEL_NAME="openai/gpt-oss-safeguard-20b"

# 配置显卡 (4张 3090)
export CUDA_VISIBLE_DEVICES=0,1,2,3     
# 【重要】防止 3090 多卡死锁
export NCCL_P2P_DISABLE=1



# 创建日志目录（如果不存在）
mkdir -p logs

echo "正在启动 vLLM Server..."
echo "日志将输出到 logs/server.log (请在终端使用 tail -f logs/server.log 查看)"

# 启动命令
# nohup 让它在后台运行，并将日志重定向到文件
nohup vllm serve $MODEL_NAME \
    --tensor-parallel-size 4 \
    --trust-remote-code \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --port 8000 \
    > logs/server.log 2>&1 &

echo "服务器启动指令已发送，请稍等片刻加载模型..."
