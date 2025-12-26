# GPT-OSS-Safeguard 安全性评估脚本
## 功能介绍
- 使用vllm启动本地服务器，用户可利用openai api调用gpt-oss-safeguard-20b模型
- 支持批量评估JSON格式的数据集，支持多种JSON格式
- 生成详细的评估报告和统计数据
## QuickStart
- 安装依赖
~~~
pip install -r requirements.txt
~~~
or
- 自行配置<br>
~~~
conda create -n vllm_env python=3.10 -y
conda activate vllm_env
~~~
~~~
pip install --upgrade pip
pip install vllm==0.10.2 
~~~
- vLLM启动本地服务器、模型下载及加载
~~~
bash run_server_safeguard_20b.sh
~~~
- single response评估
~~~
python eval_client_test.py
~~~
- JSON文件批量评估
~~~
eval_client_classifier.py
~~~

