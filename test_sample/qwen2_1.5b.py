import os
import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune or Infer Qwen2.5-1.5B with hyperparameter tuning")
    
    # Mode selection
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Chạy ở chế độ huấn luyện (training)")
    group.add_argument("--infer", action="store_true", help="Chạy ở chế độ suy luận (inference)")
    parser.add_argument("--mode", choices=["train", "infer"], help="Chế độ chạy (train hoặc infer)")
    
    # GPU selection
    parser.add_argument("--gpu", "-g", type=str, default="0", help="ID của GPU sử dụng, ví dụ: '0', '1', hoặc '0,1' (Mặc định: '0')")
    
    # Hyperparameters cho Model & Trainer
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B", help="Tên hoặc đường dẫn mô hình")
    parser.add_argument("--output_dir", type=str, default="./qwen-1.5b-gsm8k-lora", help="Thư mục lưu kết quả/adapter")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size trên mỗi GPU")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max_seq_length", type=int, default=1024, help="Độ dài chuỗi tối đa")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Tốc độ học (learning rate)")
    parser.add_argument("--max_steps", type=int, default=20000, help="Số bước huấn luyện tối đa")
    parser.add_argument("--save_steps", type=int, default=100, help="Lưu checkpoint sau mỗi số bước này")
    
    # LoRA Hyperparameters
    parser.add_argument("--lora_r", type=int, default=16, help="Rank của LoRA (lora r)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout probability")
    
    # Inference Prompt
    parser.add_argument("--prompt", type=str, default="Giải bài toán sau: Một cửa hàng có 15 quả táo, họ bán đi 7 quả, sau đó nhập thêm 10 quả. Hỏi cửa hàng còn lại bao nhiêu quả táo?", help="Prompt dùng khi chạy chế độ infer")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Số lượng token sinh tối đa khi infer")
    parser.add_argument("--infer_loop", action="store_true", help="Chạy lặp suy luận vô hạn lần để quan sát telemetry")
    parser.add_argument("--infer_batch_size", type=int, default=16, help="Batch size khi chạy suy luận để tăng tải DRAM Active")
    
    # Precision Settings
    parser.add_argument("--fp16", action="store_true", help="Chạy chế độ FP16 thay vì BF16 cho training")
    
    # CPU/IO Bottleneck Simulation
    parser.add_argument("--cpu_bottleneck_delay", type=float, default=0.0, help="Giả lập độ trễ tiền xử lý trên CPU (giây) cho mỗi batch")
    parser.add_argument("--cpu_stress", action="store_true", help="Gây tải CPU cao khi giả lập bottleneck tiền xử lý")
    parser.add_argument("--cpu_stress_threads", type=int, default=4, help="Số luồng CPU stress song song")

    args = parser.parse_args()
    
    # Xác định mode
    if args.train:
        args.mode = "train"
    elif args.infer:
        args.mode = "infer"
    elif not args.mode:
        args.mode = "train"  # Mặc định là train
        
    return args

# Parse arguments trước khi import torch để CUDA_VISIBLE_DEVICES hoạt động chính xác
args = parse_args()
if args.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"Setting CUDA_VISIBLE_DEVICES = {args.gpu}")

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline
)
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig

def format_chatml(example):
    """
    Tiền xử lý dữ liệu: Đóng gói câu hỏi và câu trả lời vào Prompt chuẩn của Qwen.
    """
    example["text"] = f"<|im_start|>user\n{example['question']}<|im_end|>\n<|im_start|>assistant\n{example['answer']}<|im_end|>"
    return example

def run_train():
    print(f"🚀 Bắt đầu quá trình Fine-tuning {args.model_name} với LoRA...")
    print(f"⚙️ Hyperparameters:")
    print(f"  - Model Name: {args.model_name}")
    print(f"  - Output Dir: {args.output_dir}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Gradient Accumulation Steps: {args.grad_accum}")
    print(f"  - Max Sequence Length: {args.max_seq_length}")
    print(f"  - Learning Rate: {args.learning_rate}")
    print(f"  - Max Steps: {args.max_steps}")
    print(f"  - LoRA r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")

    # 1. Tải Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2. Tải Dataset
    print("📚 Đang tải dataset GSM8K...")
    dataset = load_dataset("openai/gsm8k", "main")
    train_dataset = dataset["train"]
    # Rút gọn dataset để chạy test nhanh (chỉ lấy 5000 mẫu đầu tiên)
    train_dataset = train_dataset.select(range(5000))
    train_dataset = train_dataset.map(format_chatml, remove_columns=["question", "answer"])
    print(f"✅ Đã tải và format {len(train_dataset)} mẫu huấn luyện.")

    # 3. Tải Model
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    precision_str = "FP16" if args.fp16 else "bfloat16"
    print(f"🧠 Đang tải mô hình gốc với độ chính xác {precision_str}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
        device_map={"" : "cuda"},
        attn_implementation="sdpa", # Sử dụng Scaled Dot Product Attention mặc định của PyTorch để tối ưu hiệu năng và bộ nhớ
        trust_remote_code=True
    )
    model.config.use_cache = False

    # 4. Cấu hình LoRA (Chỉ train một phần nhỏ tham số)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # 5. Cấu hình SFTConfig
    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_length,
        dataset_text_field="text",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=10,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        fp16=args.fp16,
        bf16=not args.fp16,
        optim="adamw_torch_fused", # Optimizer tối ưu hóa tính toán trên GPU
        gradient_checkpointing=True, # Cực kỳ quan trọng để Memory THẤP mà Compute CAO
        ddp_find_unused_parameters=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="none",
    )

    # 6. Khởi tạo SFTTrainer
    print("⚙️ Khởi tạo SFTTrainer...")
    
    # Custom collator to simulate I/O or CPU preprocessing bottleneck
    from transformers import DataCollatorForLanguageModeling
    default_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    def cpu_stress_worker(duration):
        import time
        end_time = time.time() + duration
        while time.time() < end_time:
            # Busy spin / math operations to consume CPU
            _ = [i * i for i in range(1000)]

    def bottleneck_collator(features):
        delay = getattr(args, "cpu_bottleneck_delay", 0.0)
        if delay > 0.0:
            if getattr(args, "cpu_stress", False):
                import threading
                threads = []
                num_threads = getattr(args, "cpu_stress_threads", 4)
                for _ in range(num_threads):
                    t = threading.Thread(target=cpu_stress_worker, args=(delay,))
                    t.start()
                    threads.append(t)
                for t in threads:
                    t.join()
            else:
                import time
                time.sleep(delay)
        return default_collator(features)

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=bottleneck_collator,
        args=training_args,
    )

    # 7. Bắt đầu Train!
    print("🔥 BẮT ĐẦU TRAINING! HÃY MỞ `python main.py` LÊN ĐỂ ĐO LƯỜNG! 🔥")
    trainer.train()
    
    # 8. Lưu mô hình (Adapter)
    trainer.model.save_pretrained(args.output_dir)
    print("🎉 Hoàn tất Fine-tuning! Model được lưu tại:", args.output_dir)

def run_infer():
    print(f"🔮 Bắt đầu quá trình Suy luận (Inference) với mô hình: {args.model_name}")
    print(f"⚙️ Cấu hình:")
    print(f"  - Model: {args.model_name}")
    print(f"  - Adapter Path (nếu có): {args.output_dir}")
    print(f"  - Prompt: {args.prompt}")

    # 1. Tải Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Tải mô hình gốc
    print("🧠 Đang tải mô hình gốc...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # 3. Tải Adapter nếu tồn tại trong output_dir
    has_adapter = False
    if os.path.exists(os.path.join(args.output_dir, "adapter_config.json")):
        print(f"✨ Đang áp dụng adapter từ {args.output_dir}...")
        model = PeftModel.from_pretrained(model, args.output_dir)
        has_adapter = True
    else:
        print("💡 Không tìm thấy adapter đã lưu. Chạy suy luận trực tiếp bằng mô hình gốc.")

    # 4. Thực hiện suy luận
    print("🔥 ĐANG CHẠY SUY LUẬN...")
    # Nếu là mô hình base chưa được train/chưa có adapter, ta sử dụng prompt thông thường thay vì ChatML tags (<|im_start|>)
    if has_adapter or "instruct" in args.model_name.lower():
        formatted_prompt = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    else:
        formatted_prompt = f"Yêu cầu: {args.prompt}\nTrả lời:"
        
    tokenizer.padding_side = "left"
    inputs = tokenizer([formatted_prompt] * getattr(args, "infer_batch_size", 16), return_tensors="pt", padding=True).to(model.device)
    
    # Xác định các token dừng (eos_token_id) để tránh lặp vô hạn
    eos_token_id = tokenizer.eos_token_id
    if has_adapter:
        # Nếu dùng adapter LoRA chatml, dừng khi gặp cả <|im_end|> (id 151645)
        eos_token_id = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]

    loop_mode = getattr(args, "infer_loop", False)
    if loop_mode:
        print("🔄 Vòng lặp suy luận vô hạn được bật (Nhấn Ctrl+C để dừng)...")
    
    try:
        while True:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,  # Tránh lặp từ/token
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=eos_token_id
                )
            
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print("\n==================== KẾT QUẢ SINH ====================")
            print(response)
            print("======================================================\n")
            
            if not loop_mode:
                break
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu Ctrl+C. Dừng vòng lặp suy luận.")

def main():
    if args.mode == "train":
        run_train()
    elif args.mode == "infer":
        run_infer()

if __name__ == "__main__":
    main()