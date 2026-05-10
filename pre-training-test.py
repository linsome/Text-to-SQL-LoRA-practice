# 7. 定义一个测试函数，看看微调前模型的表现
def test_model(question, context):
    prompt = f"""You are a powerful text-to-SQL model. Your job is to answer questions about a database. You are given a question and context regarding one or more tables.

### Question:
{question}

### Context:
{context}

### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=100)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# 找一个测试集里的样本试试看
test_q = "How many users are older than 25?"
test_c = "CREATE TABLE users (id INT, name VARCHAR, age INT)"

print("--- [微调前模型表现] ---")
test_model(test_q, test_c)
