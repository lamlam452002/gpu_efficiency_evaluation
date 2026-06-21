import os
import argparse
import sys
import time
import signal

def parse_args():
    parser = argparse.ArgumentParser(description="Train or Infer YOLO models for Object Detection / GPU Efficiency Evaluation")
    
    # Mode selection
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true", help="Chạy ở chế độ huấn luyện (training)")
    group.add_argument("--infer", action="store_true", help="Chạy ở chế độ suy luận (inference)")
    parser.add_argument("--mode", choices=["train", "infer"], help="Chế độ chạy (train hoặc infer)")
    
    # GPU selection
    parser.add_argument("--gpu", "-g", type=str, default="0", help="ID của GPU sử dụng, ví dụ: '0', '1', hoặc '0,1' (Mặc định: '0')")
    
    # Hyperparameters cho Model & Trainer
    parser.add_argument("--model_name", type=str, default="yolov8s.pt", help="Tên mô hình YOLO (ví dụ: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov11n.pt)")
    parser.add_argument("--dataset", type=str, default="VOC.yaml", help="Tập dữ liệu dùng để huấn luyện YOLO (ví dụ: coco8.yaml, coco128.yaml, VOC.yaml, coco.yaml)")
    parser.add_argument("--output_dir", type=str, default="./yolo-runs", help="Thư mục lưu kết quả huấn luyện")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size khi huấn luyện")
    parser.add_argument("--epochs", type=int, default=3, help="Số epoch huấn luyện")
    parser.add_argument("--max_steps", type=int, default=-1, help="Số bước huấn luyện tối đa (nếu > 0, tương đương số batch tối đa)")
    parser.add_argument("--learning_rate", type=float, default=0.01, help="Tốc độ học (learning rate / lr0)")
    parser.add_argument("--grad_accum", type=int, default=1, help="Số bước tích lũy gradient (gradient accumulation)")
    
    # Inference options
    parser.add_argument("--image_path", type=str, default=None, help="Đường dẫn ảnh cục bộ để suy luận. Nếu không truyền, tạo dữ liệu ngẫu nhiên.")
    parser.add_argument("--image_size", type=int, default=640, help="Kích thước ảnh đầu vào để resize/suy luận")
    parser.add_argument("--infer_loop", action="store_true", help="Chạy lặp suy luận vô hạn lần để quan sát telemetry")
    parser.add_argument("--infer_batch_size", type=int, default=16, help="Batch size khi chạy suy luận để tăng tải")
    
    # Precision Settings
    parser.add_argument("--fp16", action="store_true", help="Chạy chế độ FP16 thay vì tự động điều chỉnh độ chính xác")
    
    # CPU/IO Bottleneck Simulation
    parser.add_argument("--cpu_bottleneck_delay", type=float, default=0.0, help="Giả lập độ trễ tiền xử lý trên CPU (giây) cho mỗi batch")
    parser.add_argument("--cpu_stress", action="store_true", help="Gây tải CPU cao khi giả lập bottleneck tiền xử lý")
    parser.add_argument("--cpu_stress_threads", type=int, default=4, help="Số luồng CPU stress song song")

    args = parser.parse_args()
    
    if args.train:
        args.mode = "train"
    elif args.infer:
        args.mode = "infer"
    elif not args.mode:
        args.mode = "train"
        
    return args

# Thiết lập GPU trước khi import bất kỳ thư viện deep learning nào
args = parse_args()
if args.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"Setting CUDA_VISIBLE_DEVICES = {args.gpu}")

# Xử lý tín hiệu dừng
def handle_sigterm(signum, frame):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, handle_sigterm)

import torch
import numpy as np

# Thử import ultralytics, nếu thiếu hướng dẫn người dùng cài đặt
try:
    from ultralytics import YOLO
except ImportError:
    print("\n❌ Thư viện 'ultralytics' chưa được cài đặt.")
    print("👉 Hãy chạy lệnh sau để cài đặt: pip install ultralytics\n")
    sys.exit(1)

def cpu_stress_worker(duration):
    end_time = time.time() + duration
    while time.time() < end_time:
        _ = [i * i for i in range(1000)]

def apply_cpu_bottleneck():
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
            time.sleep(delay)

def run_train():
    print(f"🚀 Bắt đầu quá trình huấn luyện {args.model_name}...")
    print(f"⚙️ Siêu tham số:")
    print(f"  - GPU: {args.gpu}")
    print(f"  - Model: {args.model_name}")
    print(f"  - Dataset: {args.dataset}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Gradient Accumulation (accumulate): {args.grad_accum}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Learning Rate: {args.learning_rate}")
    print(f"  - CPU Bottleneck Delay: {args.cpu_bottleneck_delay}s (Stress: {args.cpu_stress})")

    # Tải mô hình YOLO
    model = YOLO(args.model_name)
    
    # Thiết lập callback để mô phỏng bottleneck trong quá trình huấn luyện YOLO
    step_count = 0
    
    def on_train_batch_start(trainer):
        nonlocal step_count
        # Áp dụng bottleneck
        apply_cpu_bottleneck()
        
        # Nếu giới hạn max_steps được thiết lập
        if args.max_steps > 0 and step_count >= args.max_steps:
            print(f"\n🛑 Đạt giới hạn max_steps ({args.max_steps}). Dừng huấn luyện sớm...")
            raise KeyboardInterrupt("Đạt số bước tối đa")
        step_count += 1

    # Callback ghi đè biến accumulate (gradient accumulation) của trainer khi khởi tạo
    def on_pretrain_routine_start(trainer):
        trainer.accumulate = args.grad_accum
        print(f"🔧 Đã ghi đè trainer.accumulate = {trainer.accumulate} (Gradient Accumulation)")

    model.add_callback("on_train_batch_start", on_train_batch_start)
    model.add_callback("on_pretrain_routine_start", on_pretrain_routine_start)

    start_time = time.time()
    try:
        # Huấn luyện mô hình sử dụng tập dữ liệu được chỉ định
        results = model.train(
            data=args.dataset,
            epochs=args.epochs,
            imgsz=args.image_size,
            batch=args.batch_size,
            lr0=args.learning_rate,
            project=args.output_dir,
            amp=args.fp16,       # Bật AMP/fp16 nếu có yêu cầu
            device=0,            # Chỉ định thiết bị huấn luyện (0 đại diện cho GPU đầu tiên sau khi mapping qua CUDA_VISIBLE_DEVICES)
            workers=4,
            plots=False
        )
    except (KeyboardInterrupt, SystemExit) as e:
        print(f"\nHuấn luyện tạm dừng/kết thúc: {e}")
    
    elapsed = time.time() - start_time
    
    # Bản đồ kích thước ảnh của các tập dữ liệu mặc định của YOLO để tính toán throughput chính xác
    dataset_sizes = {
        "coco8.yaml": 8,
        "coco128.yaml": 128,
        "VOC.yaml": 16540,
        "coco.yaml": 118287,
    }
    dataset_name = os.path.basename(args.dataset)
    num_images_in_dataset = dataset_sizes.get(dataset_name, 128)
    
    # Tính số lượng mẫu xử lý dựa trên epoch và batch size
    # Nếu bị ngắt bởi max_steps, dùng số step thực tế
    total_samples = min(step_count * args.batch_size, args.epochs * num_images_in_dataset)
    throughput = total_samples / elapsed if elapsed > 0 else 0.0
    print(f"\n[THROUGHPUT_MARKER] {throughput:.2f} images/s")
    print(f"🎉 Hoàn tất chế độ huấn luyện.")

def run_infer():
    print(f"🔮 Bắt đầu quá trình suy luận (Inference)...")
    print(f"💡 Sử dụng mô hình: {args.model_name}")

    model = YOLO(args.model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Chuẩn bị ảnh đầu vào
    img_size = args.image_size
    if args.image_path and os.path.exists(args.image_path):
        print(f"🖼️ Đang tải ảnh từ: {args.image_path}")
        from PIL import Image
        image = Image.open(args.image_path).convert("RGB")
        image = image.resize((img_size, img_size))
    else:
        print(f"🎲 Không tìm thấy ảnh chỉ định. Tạo ảnh ngẫu nhiên kích thước {img_size}x{img_size} để test...")
        image = np.random.randint(0, 256, (img_size, img_size, 3), dtype=np.uint8)

    # Chuyển đổi dữ liệu chuẩn bị cho chế độ batch
    infer_bs = args.infer_batch_size
    batch_images = [image] * infer_bs

    loop_mode = args.infer_loop
    if loop_mode:
        print("🔄 Vòng lặp suy luận vô hạn được bật (Nhấn Ctrl+C để dừng)...")

    start_time = time.time()
    total_images = 0
    try:
        while True:
            # Mô phỏng nghẽn CPU ở đầu quá trình xử lý ảnh
            apply_cpu_bottleneck()
            
            # Thực hiện suy luận sử dụng YOLO Predict
            _ = model.predict(
                source=batch_images,
                imgsz=img_size,
                device=device,
                half=args.fp16, # FP16 inference
                verbose=False
            )
            
            total_images += infer_bs
            print(f"Đã xử lý xong batch: {infer_bs} ảnh. Tổng cộng: {total_images}")
            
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
