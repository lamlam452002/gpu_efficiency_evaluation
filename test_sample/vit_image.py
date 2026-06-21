import os
import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="Train or Infer Vision Transformer (ViT) for Image Classification")
    
    # Mode selection
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Chạy ở chế độ huấn luyện (training)")
    group.add_argument("--infer", action="store_true", help="Chạy ở chế độ suy luận (inference)")
    parser.add_argument("--mode", choices=["train", "infer"], help="Chế độ chạy (train hoặc infer)")
    
    # GPU selection
    parser.add_argument("--gpu", "-g", type=str, default="0", help="ID của GPU sử dụng, ví dụ: '0', '1', hoặc '0,1' (Mặc định: '0')")
    
    # Hyperparameters cho Model & Trainer
    parser.add_argument("--model_name", type=str, default="google/vit-base-patch16-224", help="Tên mô hình ViT trên HF Hub")
    parser.add_argument("--output_dir", type=str, default="./vit-cifar10-finetuned", help="Thư mục lưu mô hình sau khi train")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size khi huấn luyện")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=3, help="Số epoch huấn luyện")
    parser.add_argument("--max_steps", type=int, default=-1, help="Số bước huấn luyện tối đa (nếu > 0, ghi đè số epoch)")
    parser.add_argument("--save_steps", type=int, default=100, help="Lưu checkpoint sau mỗi số bước này")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Tốc độ học (learning rate)")
    parser.add_argument("--train_samples", type=int, default=2000, help="Số lượng mẫu ảnh dùng để train thử nghiệm")
    
    # Inference options
    parser.add_argument("--image_path", type=str, default=None, help="Đường dẫn ảnh cục bộ để suy luận. Nếu không truyền, script tự tạo ảnh ngẫu nhiên.")
    parser.add_argument("--image_size", type=int, default=224, help="Kích thước ảnh đầu vào (ví dụ: 224, 384, 512) để resize")
    parser.add_argument("--infer_loop", action="store_true", help="Chạy lặp suy luận vô hạn lần để quan sát telemetry")
    parser.add_argument("--infer_batch_size", type=int, default=16, help="Batch size khi chạy suy luận để tăng tải DRAM Active")
    
    # Precision Settings
    parser.add_argument("--fp16", action="store_true", help="Chạy chế độ FP16 thay vì BF16 cho training/inference")
    
    # Model Architecture customization
    parser.add_argument("--num_hidden_layers", type=int, default=None, help="Số lượng hidden layers (Transformer blocks) của mô hình ViT")
    parser.add_argument("--batches", type=int, default=None, help="Số lượng batch (bước huấn luyện) tối đa, tương đương với --max_steps")

    # CPU/IO Bottleneck Simulation
    parser.add_argument("--cpu_bottleneck_delay", type=float, default=0.0, help="Giả lập độ trễ tiền xử lý trên CPU (giây) cho mỗi batch")
    parser.add_argument("--cpu_stress", action="store_true", help="Gây tải CPU cao khi giả lập bottleneck tiền xử lý")
    parser.add_argument("--cpu_stress_threads", type=int, default=4, help="Số luồng CPU stress song song")

    args = parser.parse_args()
    
    # Map --batches sang max_steps
    if args.batches is not None:
        args.max_steps = args.batches

    if args.train:
        args.mode = "train"
    elif args.infer:
        args.mode = "infer"
    elif not args.mode:
        args.mode = "train"
        
    return args

# Set GPU trước khi import torch
args = parse_args()
if args.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"Setting CUDA_VISIBLE_DEVICES = {args.gpu}")

import torch
import numpy as np
import time
import signal

def handle_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, handle_sigterm)
from PIL import Image
from transformers import (
    AutoImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
    default_data_collator
)

def get_cifar10_labels():
    return ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def run_train():
    print(f"🚀 Bắt đầu quá trình Fine-tuning {args.model_name}...")
    print(f"⚙️ Siêu tham số:")
    print(f"  - GPU: {args.gpu}")
    print(f"  - Model: {args.model_name}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Gradient Accumulation Steps: {args.grad_accum}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Max Steps: {args.max_steps if args.max_steps > 0 else 'N/A'}")
    print(f"  - Train samples limit: {args.train_samples}")
    print(f"  - Output Dir: {args.output_dir}")

    # 1. Load Image Processor & Model
    print("🧠 Đang tải mô hình & image processor...")
    labels = get_cifar10_labels()
    
    processor = AutoImageProcessor.from_pretrained(args.model_name)
    if getattr(args, "image_size", None):
        processor.size = {"height": args.image_size, "width": args.image_size}
    
    # Thiết lập độ chính xác dữ liệu (dtype)
    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if has_bf16 else torch.float32)
    precision_str = "FP16" if args.fp16 else ("BF16" if has_bf16 else "FP32")
    print(f"💡 Sử dụng chế độ chính xác: {precision_str}")
    
    model_kwargs = {
        "num_labels": 10,
        "id2label": {str(i): c for i, c in enumerate(labels)},
        "label2id": {c: i for i, c in enumerate(labels)},
        "ignore_mismatched_sizes": True,
        "torch_dtype": dtype
    }
    if args.num_hidden_layers is not None:
        model_kwargs["num_hidden_layers"] = args.num_hidden_layers
        print(f"🔧 Ghi đè số layer mô hình thành: {args.num_hidden_layers}")

    model = ViTForImageClassification.from_pretrained(
        args.model_name,
        **model_kwargs
    )

    # 2. Tải Dataset CIFAR-10 sử dụng torchvision
    from torchvision.datasets import CIFAR10
    
    print("📚 Đang tải dataset CIFAR-10 qua torchvision...")
    raw_train = CIFAR10(root="./data", train=True, download=True)
    raw_test = CIFAR10(root="./data", train=False, download=True)
    
    class CIFAR10HFDataset(torch.utils.data.Dataset):
        def __init__(self, dataset_subset, processor):
            self.dataset = dataset_subset
            self.processor = processor
            
        def __len__(self):
            return len(self.dataset)
            
        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            pixel_values = self.processor(img.convert("RGB"), return_tensors="pt")["pixel_values"].squeeze(0)
            return {"pixel_values": pixel_values, "labels": label}

    # Rút gọn tập train và test để chạy thử nhanh
    np.random.seed(42)
    train_indices = np.random.choice(len(raw_train), args.train_samples, replace=False)
    val_indices = np.random.choice(len(raw_test), min(500, len(raw_test)), replace=False)
    
    train_subset = torch.utils.data.Subset(raw_train, train_indices)
    val_subset = torch.utils.data.Subset(raw_test, val_indices)
    
    train_dataset = CIFAR10HFDataset(train_subset, processor)
    val_dataset = CIFAR10HFDataset(val_subset, processor)

    # 3. Định nghĩa Bottleneck Collator giống qwen2_1.5b.py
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
        return default_data_collator(features)

    # 4. Thiết lập tham số Training
    eval_strategy = "steps" if args.max_steps > 0 else "epoch"
    save_strategy = "steps" if args.max_steps > 0 else "epoch"

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy=eval_strategy,
        eval_steps=args.save_steps if args.max_steps > 0 else None,
        save_strategy=save_strategy,
        save_steps=args.save_steps if args.max_steps > 0 else None,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs if args.max_steps <= 0 else -1,
        max_steps=args.max_steps,
        logging_steps=10,
        remove_unused_columns=False,
        fp16=args.fp16,
        bf16=not args.fp16 and has_bf16,
        optim="adamw_torch_fused",  # Optimizer tối ưu hóa tính toán trên GPU
        gradient_checkpointing=True,  # Giảm lượng VRAM tiêu thụ đáng kể
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="none",
        load_best_model_at_end=True if args.max_steps <= 0 else False,  # Tránh lỗi load best model khi max_steps ngắn hơn 1 epoch
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=bottleneck_collator,
        compute_metrics=lambda p: {"accuracy": (np.argmax(p.predictions, axis=1) == p.label_ids).mean()}
    )

    # 5. Huấn luyện
    print("🔥 Bắt đầu Training...")
    train_result = trainer.train()
    throughput = train_result.metrics.get('train_samples_per_second', 0.0)
    print(f"\n[THROUGHPUT_MARKER] {throughput:.2f} images/s")

    # 6. Lưu mô hình đã fine-tuned
    print(f"🎉 Lưu mô hình hoàn tất tại: {args.output_dir}")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

def run_infer():
    print(f"🔮 Bắt đầu quá trình suy luận (Inference)...")
    
    # 1. Xác định đường dẫn tải mô hình
    model_path = args.output_dir if os.path.exists(os.path.join(args.output_dir, "config.json")) else args.model_name
    print(f"💡 Sử dụng mô hình từ: {model_path}")

    # 2. Tải Processor & Model
    processor = AutoImageProcessor.from_pretrained(model_path)
    if getattr(args, "image_size", None):
        processor.size = {"height": args.image_size, "width": args.image_size}
    
    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if has_bf16 else torch.float32)
    precision_str = "FP16" if args.fp16 else ("BF16" if has_bf16 else "FP32")
    print(f"🧠 Đang tải mô hình với độ chính xác {precision_str}...")
    
    model_kwargs = {
        "torch_dtype": dtype
    }
    if args.num_hidden_layers is not None:
        model_kwargs["num_hidden_layers"] = args.num_hidden_layers
        model_kwargs["ignore_mismatched_sizes"] = True
        print(f"🔧 Ghi đè số layer mô hình thành: {args.num_hidden_layers}")

    model = ViTForImageClassification.from_pretrained(model_path, **model_kwargs)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # 3. Chuẩn bị ảnh đầu vào
    if args.image_path and os.path.exists(args.image_path):
        print(f"🖼️ Đang tải ảnh của bạn từ: {args.image_path}")
        image = Image.open(args.image_path).convert("RGB")
    else:
        print("🎲 Không tìm thấy ảnh chỉ định. Tạo ảnh ngẫu nhiên dạng nhiễu (noise) để test...")
        img_size = getattr(args, "image_size", 224)
        random_array = np.random.randint(0, 256, (img_size, img_size, 3), dtype=np.uint8)
        image = Image.fromarray(random_array)

    # 4. Tiền xử lý và chuyển lên GPU
    inputs = processor(image, return_tensors="pt").to(device)
    
    # Nhân bản batch size suy luận để tăng tải GPU hoạt động giống qwen2_1.5b.py
    infer_bs = getattr(args, "infer_batch_size", 16)
    if infer_bs > 1:
        inputs["pixel_values"] = inputs["pixel_values"].repeat(infer_bs, 1, 1, 1)

    loop_mode = getattr(args, "infer_loop", False)
    if loop_mode:
        print("🔄 Vòng lặp suy luận vô hạn được bật (Nhấn Ctrl+C để dừng)...")

    # 5. Thực hiện suy luận
    start_time = time.time()
    total_images = 0
    try:
        while True:
            with torch.no_grad():
                device_type = "cuda" if device.type == "cuda" else "cpu"
                with torch.autocast(device_type=device_type, dtype=dtype):
                    outputs = model(**inputs)
                logits = outputs.logits
                predicted_class_idx = logits[0].argmax(-1).item()
                
            total_images += infer_bs
            predicted_label = (
                model.config.id2label.get(predicted_class_idx)
                or model.config.id2label.get(str(predicted_class_idx))
                or f"Class {predicted_class_idx}"
            )
            
            print("\n==================== KẾT QUẢ DỰ ĐOÁN ====================")
            print(f"Batch Size chạy suy luận: {infer_bs}")
            print(f"Index lớp dự đoán (mẫu đầu): {predicted_class_idx}")
            print(f"Nhãn dự đoán (Label): {predicted_label}")
            print("=========================================================\n")
            
            if not loop_mode:
                break
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu Ctrl+C. Dừng vòng lặp suy luận.")
    finally:
        elapsed = time.time() - start_time
        if elapsed > 0:
            print(f"\n[THROUGHPUT_MARKER] {total_images / elapsed:.2f} images/s")

def main():
    if args.mode == "train":
        run_train()
    elif args.mode == "infer":
        run_infer()

if __name__ == "__main__":
    main()
