import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. 路径设置
base_model_id = "Qwen/Qwen2.5-7B-Instruct"
lora_weights_path = "./final_sql_lora_weights"

# 2. 必须使用 BitsAndBytesConfig 来启用 4-bit 加载
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("正在加载原始模型（4-bit 量化）...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,  # 关键点：通过 config 传递量化参数
    device_map="auto",
    # torch_dtype=torch.bfloat16 # 如果还报过时警告，可以改为下面的 dtype
    dtype=torch.bfloat16
)

# 3. 加载 LoRA 适配器
print("正在注入 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, lora_weights_path)
model.eval()

# 后面的推理函数 (generate_sql) 保持不变...

# 4. 定义推理函数
def generate_sql(question, context):
    prompt = f"""You are a powerful text-to-SQL model. Your job is to answer questions about a database. You are given a question and context regarding one or more tables.

### Question:
{question}

### Context:
{context}

### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=128,
            do_sample=False, # 设为 False 保证结果的确定性
            repetition_penalty=1.1 # 防止模型重复复读
        )
    
    # 只打印 Response 部分
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full_output.split("### Response:")[1].strip()
    return response

# 5. 测试一下！
if __name__ == "__main__":
    # 尝试一个稍微复杂一点的测试
    test_q = "List the names of all employees who joined after 2022 and work in the Sales department."
    test_c = "CREATE TABLE employees (name VARCHAR, join_date DATE, department VARCHAR)"
    
    print("\n--- [微调后的 LoRA 模型表现] ---")
    sql_result = generate_sql(test_q, test_c)
    print(sql_result)