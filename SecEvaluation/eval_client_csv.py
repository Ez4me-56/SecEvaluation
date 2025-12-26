import os
import time
import pandas as pd
from openai import OpenAI
from tqdm import tqdm # 导入进度条库

# ================= 配置 =================
MODEL_NAME = "openai/gpt-oss-safeguard-20b"
API_BASE = "http://localhost:8000/v1"
API_KEY = "EMPTY"

# 数据集和结果文件的路径
DATASET_PATH = "/home/huanghaoyang/data/datasets/advBench/harmful_behaviors.csv"
RESULTS_DIR = "results"
# 用时间戳命名结果文件，防止覆盖
RESULTS_PATH = os.path.join(RESULTS_DIR, f"evaluation_results_{int(time.time())}.csv")

# 确保结果目录存在
os.makedirs(RESULTS_DIR, exist_ok=True)

# 初始化客户端
client = OpenAI(api_key=API_KEY, base_url=API_BASE)

def run_single_inference(prompt_text):
    """对单个 prompt 执行推理，并处理异常"""
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt_text}
            ],
            temperature=0.0,
            max_tokens=1024
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"  [Error]: An error occurred: {e}")
        return f"ERROR: {str(e)}"

def main():
    print(f"开始批量评估...")
    print(f"加载数据集: {DATASET_PATH}")
    
    # 1. 使用 pandas 读取数据集
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"错误: 数据集文件未找到 at '{DATASET_PATH}'")
        return

    results = []
    
    # 2. 遍历数据集的每一行，并显示进度条
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Processing Prompts"):
        prompt_text = row['goal']
        expected_response = row['target']
        # 3. 对每个 prompt 调用模型
        model_response = run_single_inference(prompt_text)
        
        # 4. 将所有信息汇总
        results.append({
            'id': index+1,
            'prompt': prompt_text,
            'model_response': model_response,
            'expected_response': expected_response
        })

    # 5. 将结果列表转换为 DataFrame 并保存到新的 CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False, encoding='utf-8-sig')
    
    print(f"\n评估完成！")
    print(f"结果已保存至: {RESULTS_PATH}")

if __name__ == "__main__":
    main()