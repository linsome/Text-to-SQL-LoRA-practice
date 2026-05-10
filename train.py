import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import matplotlib.pyplot as plt

# 1. 定义模型 ID (我们使用阿里云开源的 Qwen2.5-7B)
model_id = "Qwen/Qwen2.5-7B-Instruct"

# 2. 配置 4-bit 量化参数 (这就是 QLoRA 的核心)
# 这能把 15GB+ 的模型压缩到 5GB 左右，让 3090Ti 游刃有余
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,     # 双重量化，进一步压缩
    bnb_4bit_quant_type="nf4",          # 常用的正态分布 4位数据类型
    bnb_4bit_compute_dtype=torch.bfloat16 # 计算时采用 bf16，适配 3090Ti
)

# 3. 加载分词器和模型
print("正在加载模型和分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",                  # 自动分配到 GPU
    torch_dtype=torch.bfloat16
)

# 4. 为量化微调做准备
model = prepare_model_for_kbit_training(model)

# 5. 配置 LoRA 适配器参数
# 这里就是你之前问到的：我们在模型侧面挂载的“补丁”
lora_config = LoraConfig(
    r=4,                              # 秩 (Rank)，通常选 8, 16, 32
    lora_alpha=8,                     # 缩放系数，通常是 r 的两倍
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], # 指定微调 Transformer 的哪些层
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 6. 注入 LoRA
model = get_peft_model(model, lora_config)

# 打印一下可训练参数占比 (你会发现只有不到 1%)
model.print_trainable_parameters()

from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# 1. 加载我们第一步准备好的本地数据
print("正在加载本地处理好的数据集...")
dataset = load_dataset("json", data_files={"train": "train_data.jsonl", "test": "test_data.jsonl"})

# 2. 设置训练参数 (这是最体现“炼丹”技术的地方)
sft_config = SFTConfig(
    output_dir="./qwen2.5-sql-lora",    # 训练好的模型存在哪
    per_device_train_batch_size=4,      # 3090Ti 显存大，可以设为 4 或 8
    gradient_accumulation_steps=4,      # 梯度累加，相当于变相扩大 Batch Size
    learning_rate=2e-4,                 # 学习率，LoRA 常用 2e-4 或 1e-4
    lr_scheduler_type="cosine",         # 学习率衰减策略（统计学中的退火思想）
    logging_steps=10,                   # 每 10 步打印一次日志
    max_steps=100,                      # 先跑 100 步试试水（正式训练可以设为 500-1000）
    save_strategy="steps",              # 按照步数保存模型
    save_steps=50,
    eval_strategy="steps",              # 每隔多少步评估一次
    eval_steps=50,
    fp16=False,                          # 使用半精度训练节省显存
    bf16=True,                           # 3090Ti 支持 bf16，性能更好
    push_to_hub=False,                  # 不上传到 Hugging Face
    report_to="none",                    # 暂时不启用第三方监控工具
    dataset_text_field="text", 
    max_length=512,             
)

# 3. 创建 SFTTrainer (专门用于指令微调的封装器)
trainer = SFTTrainer(
    model=model,
    args=sft_config,                    # 传入我们刚才定义的 config
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    
)

# 4. 开启训练！
print("🚀 启动微调训练...")
trainer.train()

# 5. 保存 LoRA 权重
trainer.model.save_pretrained("././lora_r4_weights")
print("✅ 训练完成，权重已保存！")


# 提取训练日志
log_history = trainer.state.log_history

steps = []
losses = []
lrs = []

# 遍历日志，提取 loss 和 learning_rate
for log in log_history:
    if "loss" in log and "step" in log:
        steps.append(log["step"])
        losses.append(log["loss"])
        lrs.append(log["learning_rate"])

# 如果提取到了数据，就开始画图
if len(steps) > 0:
    print("📊 正在绘制训练曲线...")
    
    # 创建一个带有两个 Y 轴的图表
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制 Loss 曲线 (主 Y 轴，红色)
    color = 'tab:red'
    ax1.set_xlabel('Training Steps', fontsize=12)
    ax1.set_ylabel('Training Loss', color=color, fontsize=12)
    ax1.plot(steps, losses, color=color, marker='o', linestyle='-', linewidth=2, markersize=4, label='Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 绘制 Learning Rate 曲线 (次 Y 轴，蓝色)
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Learning Rate', color=color, fontsize=12)
    ax2.plot(steps, lrs, color=color, marker='x', linestyle='--', linewidth=2, markersize=4, label='Learning Rate')
    ax2.tick_params(axis='y', labelcolor=color)

    # 添加图例和标题
    plt.title('QLoRA Fine-tuning: Loss & Learning Rate over Steps', fontsize=14, fontweight='bold')
    fig.tight_layout()

    # 保存图片
    plt.savefig("./training_curve.png", dpi=300)
    print("✅ 曲线图已保存至 ./training_curve.png")
    
    # 如果你想直接在弹窗看图，可以取消注释下面这行
    # plt.show()
else:
    print("⚠️ 未能在日志中找到 Loss 数据，请检查 logging_steps 设置。")