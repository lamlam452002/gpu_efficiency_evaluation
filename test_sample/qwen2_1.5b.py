import os
import argparse
import sys
import time
from collections import deque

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
    parser.add_argument("--max_seq_length", type=int, default=512, help="Độ dài chuỗi tối đa")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Tốc độ học (learning rate)")
    parser.add_argument("--max_steps", type=int, default=500, help="Số bước huấn luyện tối đa")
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
    parser.add_argument("--packing", action="store_true", help="Bật chế độ Sequence Packing để loại bỏ token padding và tối ưu GPU throughput")
    parser.add_argument("--flash_attention", action="store_true", help="Sử dụng Flash Attention 2 để tránh nhiễu chéo (cross-contamination) khi bật packing")
    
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
    pipeline,
    TrainerCallback
)
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, SFTConfig

# ============================================================================
# 🔥 THROUGHPUT TRACKER - Đo lường chính xác tokens/s với grad_accum
# ============================================================================

class ThroughputTracker:
    """
    Tracker chính xác throughput cho training với gradient accumulation.
    
    Công thức:
        throughput = (input_tokens + output_tokens) / elapsed_time
    
    Điểm cần lưu ý:
    - Tích lũy tokens qua grad_accum steps
    - Tính throughput khi có logging (accumulation hoàn tất)
    - Dùng moving average 10 steps gần nhất để làm mịn
    """
    def __init__(self, window_size=10):
        self.window_size = window_size
        
        # Dùng deque để lưu window gần nhất
        self.step_tokens = deque(maxlen=window_size)  # Tokens mỗi step
        self.step_times = deque(maxlen=window_size)   # Thời gian mỗi step
        
        # Tích lũy trong accumulation period
        self.accumulated_tokens = 0
        self.accumulated_steps = 0
        self.period_start_time = None
    
    def start_period(self):
        """Gọi ở bước đầu của accumulation period"""
        if self.accumulated_steps == 0:
            self.period_start_time = time.time()
    
    def add_step_tokens(self, tokens):
        """Thêm tokens từ một training step"""
        self.accumulated_tokens += tokens
        self.accumulated_steps += 1
    
    def end_period(self):
        """
        Gọi khi accumulation period hoàn tất (logging step).
        Trả về throughput (tokens/s) của period này.
        """
        if self.accumulated_steps == 0 or self.period_start_time is None:
            return 0.0
        
        elapsed = time.time() - self.period_start_time
        
        # Lưu vào window
        self.step_tokens.append(self.accumulated_tokens)
        self.step_times.append(elapsed)
        
        # Tính throughput
        throughput = self.accumulated_tokens / elapsed if elapsed > 0 else 0.0
        
        # Reset accumulator
        self.accumulated_tokens = 0
        self.accumulated_steps = 0
        self.period_start_time = None
        
        return throughput
    
    def get_moving_average_throughput(self):
        """Lấy moving average throughput (trung bình 10 step gần nhất)"""
        if not self.step_times:
            return 0.0
        
        total_tokens = sum(self.step_tokens)
        total_time = sum(self.step_times)
        
        return total_tokens / total_time if total_time > 0 else 0.0
    
    def get_summary(self):
        """Lấy thống kê chi tiết"""
        if not self.step_tokens:
            return {
                "current": 0.0,
                "moving_avg": 0.0,
                "total_steps": 0
            }
        
        return {
            "current": self.step_tokens[-1] / self.step_times[-1] if self.step_times[-1] > 0 else 0.0,
            "moving_avg": self.get_moving_average_throughput(),
            "total_steps": sum(self.step_times) / len(self.step_times) if self.step_times else 0.0,
            "window_size": len(self.step_tokens)
        }

# Global tracker
throughput_tracker = ThroughputTracker(window_size=10)
total_active_tokens_trained = 0  # Dùng cho final summary

class CustomSFTTrainer(SFTTrainer):
    """Custom trainer để track tokens chính xác"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_tokens_current = 0  # Tokens của training_step hiện tại
    
    def training_step(self, model, inputs, *args, **kwargs):
        """Đếm tokens cho mỗi training step"""
        
        # Tính tokens trong batch này
        tokens_in_step = 0
        if "input_ids" in inputs:
            pad_token_id = self.processing_class.pad_token_id or self.processing_class.eos_token_id
            
            # ✅ CÔNG THỨC CHÍNH XÁC:
            # Causal LM: forward pass xử lý cả input + output (labels)
            input_tokens = (inputs["input_ids"] != pad_token_id).sum().item()
            output_tokens = (inputs["labels"] != -100).sum().item() if "labels" in inputs else input_tokens
            
            tokens_in_step = input_tokens + output_tokens
            
            # Tích lũy vào tracker global
            throughput_tracker.add_step_tokens(tokens_in_step)
            global total_active_tokens_trained
            total_active_tokens_trained += tokens_in_step
        
        self.step_tokens_current = tokens_in_step
        
        return super().training_step(model, inputs, *args, **kwargs)


class ThroughputCallback(TrainerCallback):
    """Callback để log throughput tại logging steps"""
    
    def __init__(self, trainer=None):
        self.trainer = trainer
        self.last_log_step = -1
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """
        Gọi tại logging steps.
        Tính throughput của accumulation period vừa rồi.
        """
        current_step = state.global_step
        
        # Tính throughput cho period vừa log
        if current_step > self.last_log_step:
            throughput_period = throughput_tracker.end_period()
            moving_avg = throughput_tracker.get_moving_average_throughput()
            
            # ✅ In ra thông tin chi tiết
            print(f"\n{'='*70}")
            print(f"[STEP {current_step}] Throughput Metrics:")
            print(f"  Current Period: {throughput_period:.2f} tokens/s")
            print(f"  Moving Average (last 10): {moving_avg:.2f} tokens/s")
            print(f"  Config: batch_size={args.per_device_train_batch_size}, "
                  f"grad_accum={args.gradient_accumulation_steps}, "
                  f"packing={getattr(args, 'packing', False)}")
            print(f"{'='*70}\n")
            
            self.last_log_step = current_step


def format_chatml(example):
    """
    Tiền xử lý dữ liệu: Đóng gói câu hỏi và câu trả lời vào Prompt chuẩn của Qwen.
    """
    example["text"] = f"<|im_start|>user\n{example['question']}<|im_end|>\n<|im_start|>assistant\n{example['answer']}<|im_end|>"
    return example

def run_train():
    global total_active_tokens_trained
    total_active_tokens_trained = 0
    
    print(f"🚀 Bắt đầu quá trình Fine-tuning {args.model_name} với LoRA...")
    print(f"⚙️ Hyperparameters:")
    print(f"  - Model Name: {args.model_name}")
    print(f"  - Output Dir: {args.output_dir}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Gradient Accumulation: {args.grad_accum}")
    print(f"  - Effective Batch: {args.batch_size * args.grad_accum}")
    print(f"  - Packing: {args.packing}")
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
    attn_impl = "flash_attention_2" if getattr(args, "flash_attention", False) else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
        device_map={"" : "cuda"},
        attn_implementation=attn_impl,
        trust_remote_code=True
    )
    model.config.use_cache = False

    # 4. Cấu hình LoRA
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
        optim="adamw_torch_fused",
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="none",
        packing=args.packing,
    )

    # 6. Khởi tạo SFTTrainer
    print("⚙️ Khởi tạo SFTTrainer...")
    
    # Custom collator để simulate bottleneck (nếu cần)
    from transformers import DataCollatorForLanguageModeling
    default_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    def cpu_stress_worker(duration):
        import time
        end_time = time.time() + duration
        while time.time() < end_time:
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

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
        "processing_class": tokenizer,
        "args": training_args,
    }

    if args.packing:
        print("💡 Sequence Packing được bật. Sử dụng bộ collator mặc định của TRL.")
    else:
        trainer_kwargs["data_collator"] = bottleneck_collator

    trainer = CustomSFTTrainer(**trainer_kwargs)
    
    # ✅ Thêm Callback đo Throughput
    trainer.add_callback(ThroughputCallback(trainer=trainer))

    # 7. Bắt đầu Train!
    print("🔥 BẮT ĐẦU TRAINING! 🔥")
    start_time = time.time()
    try:
        train_result = trainer.train()
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu Ctrl+C. Dừng quá trình huấn luyện sớm.")
    finally:
        elapsed = time.time() - start_time
        global_step = trainer.state.global_step
        
        # ✅ FINAL SUMMARY
        print(f"\n{'='*70}")
        print(f"📊 FINAL THROUGHPUT SUMMARY:")
        print(f"  Total Time: {elapsed:.2f}s")
        print(f"  Total Steps: {global_step}")
        print(f"  Total Tokens Processed: {total_active_tokens_trained:,}")
        print(f"  Overall Throughput: {total_active_tokens_trained / elapsed if elapsed > 0 else 0.0:.2f} tokens/s")
        print(f"{'='*70}\n")
    
    # 8. Lưu mô hình (Adapter)
    try:
        trainer.model.save_pretrained(args.output_dir)
        print("🎉 Hoàn tất Fine-tuning! Model được lưu tại:", args.output_dir)
    except Exception as e:
        print(f"⚠️ Không thể lưu mô hình: {e}")

def run_infer():
    print(f"🔮 Bắt đầu quá trình Suy luận (Inference) với mô hình: {args.model_name}")
    print(f"⚙️ Cấu hình:")
    print(f"  - Model: {args.model_name}")
    print(f"  - Adapter Path: {args.output_dir}")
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

    # 3. Tải Adapter nếu tồn tại
    has_adapter = False
    if os.path.exists(os.path.join(args.output_dir, "adapter_config.json")):
        print(f"✨ Đang áp dụng adapter từ {args.output_dir}...")
        model = PeftModel.from_pretrained(model, args.output_dir)
        has_adapter = True
    else:
        print("💡 Không tìm thấy adapter đã lưu. Chạy suy luận bằng mô hình gốc.")

    # 4. Thực hiện suy luận
    print("🔥 ĐANG CHẠY SUY LUẬN...")
    if has_adapter or "instruct" in args.model_name.lower():
        formatted_prompt = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    else:
        formatted_prompt = f"Yêu cầu: {args.prompt}\nTrả lời:"
        
    tokenizer.padding_side = "left"
    inputs = tokenizer(
        [formatted_prompt] * getattr(args, "infer_batch_size", 16), 
        return_tensors="pt", 
        padding=True
    ).to(model.device)
    
    # Xác định eos token
    eos_token_id = tokenizer.eos_token_id
    if has_adapter:
        eos_token_id = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]

    loop_mode = getattr(args, "infer_loop", False)
    if loop_mode:
        print("🔄 Vòng lặp suy luận vô hạn được bật (Nhấn Ctrl+C để dừng)...")
    
    start_time = time.time()
    total_new_tokens = 0
    try:
        while True:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=eos_token_id
                )
            
            # ✅ CÔNG THỨC INFERENCE: Chỉ đếm token MỚI sinh ra
            pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
            batch_size_generated = outputs.shape[0]
            new_tokens_count = 0
            for i in range(batch_size_generated):
                generated_seq = outputs[i][inputs.input_ids.shape[1]:]
                non_pad_count = (generated_seq != pad_token_id).sum().item()
                new_tokens_count += non_pad_count
                
            total_new_tokens += new_tokens_count
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print("\n==================== KẾT QUẢ SINH ====================")
            print(response)
            print("======================================================\n")
            
            if not loop_mode:
                break
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu Ctrl+C. Dừng vòng lặp suy luận.")
    finally:
        elapsed = time.time() - start_time
        tokens_per_second = total_new_tokens / elapsed if elapsed > 0 else 0.0
        
        print(f"\n{'='*70}")
        print(f"📊 INFERENCE THROUGHPUT:")
        print(f"  Total Time: {elapsed:.2f}s")
        print(f"  Total Tokens Generated: {total_new_tokens:,}")
        print(f"  Throughput: {tokens_per_second:.2f} tokens/s")
        print(f"{'='*70}\n")

def main():
    if args.mode == "train":
        run_train()
    elif args.mode == "infer":
        run_infer()

if __name__ == "__main__":
    main()