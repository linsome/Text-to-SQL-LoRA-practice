import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import pandas as pd
import os

# 1. 配置
model_id = "Qwen/Qwen2.5-7B-Instruct"
lora_path = "./lora_r4_weights" # 这里是你训练后保存的 LoRA 权重路径

# 2. 准备 10 条测试数据（涵盖简单、中等、复杂逻辑）
test_samples = [
    {"q": "How many users are there?", "c": "CREATE TABLE users (id INT)"},
    {"q": "Average price of laptops.", "c": "CREATE TABLE products (name VARCHAR, price FLOAT, category VARCHAR)"},
    {"q": "List users older than 25.", "c": "CREATE TABLE users (name VARCHAR, age INT)"},
    {"q": "Total sales in 2023.", "c": "CREATE TABLE sales (amount FLOAT, date DATE)"},
    {"q": "Names of students who failed (score < 60).", "c": "CREATE TABLE students (name VARCHAR, score INT)"},
    {"q": "Find employees in 'HR' dept.", "c": "CREATE TABLE emps (name VARCHAR, dept VARCHAR)"},
    {"q": "Earliest join date.", "c": "CREATE TABLE members (join_date DATE)"},
    {"q": "Sum of stock for 'Apple'.", "c": "CREATE TABLE inventory (item VARCHAR, qty INT)"},
    {"q": "Count projects starting after June.", "c": "CREATE TABLE roadmap (p_name VARCHAR, start_month INT)"},
    {"q": "Unique categories in store.", "c": "CREATE TABLE shop (item VARCHAR, cat VARCHAR)"}
]

def get_clean_output(model, tokenizer, question, context):
    prompt = f"You are a powerful text-to-SQL model.\n\n### Question:\n{question}\n\n### Context:\n{context}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in full_text:
        return full_text.split("### Response:")[1].strip()
    return full_text

# 3. 加载模型
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")

# 4. 执行测试
results = []

print("🚀 正在收集数据...")
for i, sample in enumerate(test_samples):
    print(f"处理第 {i+1}/10 条...")
    
    # 获取 Base 输出
    base_out = get_clean_output(model, tokenizer, sample['q'], sample['c'])
    
    # 临时挂载 LoRA 获取输出 (或者先运行完所有 Base 再挂载，这里为了方便直接挂载)
    # 注意：PeftModel.from_pretrained 会返回新模型，我们在这里处理
    lora_model = PeftModel.from_pretrained(model, lora_path)
    lora_out = get_clean_output(lora_model, tokenizer, sample['q'], sample['c'])
    
    # 卸载 LoRA 权重回到 Base (PEFT 的 unload 模式)
    model = lora_model.unload() 

    results.append({
        "ID": i + 1,
        "Question": sample['q'],
        "Base_Model_Output": base_out.replace("\n", " "),
        "LoRA_Model_Output": lora_out.replace("\n", " "),
        "Note": "观察废话率和语法"
    })

# 5. 保存结果
df = pd.DataFrame(results)

# 生成 CSV
df.to_csv("model_comparison.csv", index=False, encoding='utf-8-sig')

# 生成 Markdown 格式的预览
print("\n" + "="*30 + " 完整对比预览 " + "="*30)
print(df[["Question", "Base_Model_Output", "LoRA_Model_Output"]].to_markdown(index=False))
print("\n✅ 数据已保存至 model_comparison_r4.csv")