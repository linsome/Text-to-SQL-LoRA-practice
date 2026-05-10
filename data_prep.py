from datasets import load_dataset
import pandas as pd

print("1. 正在从 Hugging Face 下载 Text-to-SQL 数据集...")
# 这个数据集包含：问题 (question), 表结构 (context), 和 SQL 答案 (answer)
dataset = load_dataset("b-mc2/sql-create-context")

# 为了本地快速跑通，我们先随机抽取 5000 条数据进行实验 (完整数据集有 78000 条)
# 作为统计硕士，你可以理解为我们在做分层抽样/随机抽样
sampled_dataset = dataset["train"].shuffle(seed=42).select(range(5000))

print("2. 正在清洗和格式化数据...")

# 这是一个极其重要的函数：定义大模型的“输入格式”
def format_instruction(sample):
    """
    我们将三个字段组合成一个标准的 Prompt 模板。
    """
    prompt = f"""You are a powerful text-to-SQL model. Your job is to answer questions about a database. You are given a question and context regarding one or more tables.

### Question:
{sample['question']}

### Context:
{sample['context']}

### Response:
{sample['answer']}"""
    
    return {"text": prompt}

# 使用 map 函数批量处理所有数据 (向量化思想，比 for 循环快得多)
formatted_dataset = sampled_dataset.map(format_instruction)

print("3. 正在划分训练集和测试集 (80/20 分割)...")
# 这里利用了 sklearn 中类似的 train_test_split 逻辑
split_dataset = formatted_dataset.train_test_split(test_size=0.2, seed=42)

# 将处理好的数据保存到本地
split_dataset['train'].to_json("train_data.jsonl", orient="records", lines=True)
split_dataset['test'].to_json("test_data.jsonl", orient="records", lines=True)

print(f"✅ 数据准备完毕！")
print(f"训练集样本数: {len(split_dataset['train'])}")
print(f"测试集样本数: {len(split_dataset['test'])}")
print("请检查项目目录下是否生成了 train_data.jsonl 和 test_data.jsonl")