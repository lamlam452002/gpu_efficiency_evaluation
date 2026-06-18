import os
import argparse
import time
import threading
import torch

def parse_args():
    parser = argparse.ArgumentParser(description="GPU Stress Test to maximize Compute and Memory metrics")
    parser.add_argument("--mode", type=str, choices=["compute", "memory_vram", "memory_bw", "all"], required=True, help="Mode to run the stress test")
    parser.add_argument("--gpu", "-g", type=str, default="0", help="GPU ID to use (Default: 0)")
    parser.add_argument("--matrix_size", type=int, default=16384, help="Size of matrix for compute stress test (Default: 16384)")
    return parser.parse_args()

def stress_compute(matrix_size, device="cuda:0"):
    print(f"🔥 Bắt đầu ép xung Compute (SM, Tensor Core) trên {device} với ma trận {matrix_size}x{matrix_size} FP16...")
    with torch.cuda.device(device):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a = torch.randn(matrix_size, matrix_size, dtype=torch.float16, device=device)
            b = torch.randn(matrix_size, matrix_size, dtype=torch.float16, device=device)
            c = torch.empty(matrix_size, matrix_size, dtype=torch.float16, device=device)
            while True:
                # Sử dụng out=c để ghi đè trực tiếp lên vùng nhớ có sẵn, tránh cấp phát mới liên tục
                torch.matmul(a, b, out=c)

def stress_memory_vram(reserve_blocks=1, device="cuda:0"):
    print(f"🧠 Bắt đầu ép xung Dung lượng VRAM (Memory Capacity) trên {device}...")
    with torch.cuda.device(device):
        tensors = []
        try:
            # Cấp phát từng block 500MB (125 * 1024 * 1024 float32 = 500MB)
            block_size = 125 * 1024 * 1024 
            while True:
                tensors.append(torch.randn(block_size, dtype=torch.float32, device=device))
                print(f"[{device}] Đã cấp phát ~{len(tensors) * 500} MB VRAM...", end="\r")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n⚠️ [{device}] Đạt giới hạn VRAM (OOM). Đang giải phóng {reserve_blocks} block để duy trì trạng thái ổn định cho các thread khác...")
                for _ in range(reserve_blocks):
                    if len(tensors) > 0:
                        tensors.pop() # Giải phóng các block để chừa chỗ trống
                torch.cuda.empty_cache()
                print(f"✅ [{device}] Đang duy trì trạng thái VRAM ổn định (~{len(tensors) * 500} MB). Nhấn Ctrl+C để thoát.")
                while True:
                    time.sleep(1)
            else:
                raise e

def stress_memory_bandwidth(device="cuda:0"):
    print(f"🌊 Bắt đầu ép xung Băng thông DRAM (Memory Bandwidth) trên {device}...")
    with torch.cuda.device(device):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Tạo 2 tensor lớn 1GB mỗi cái
            size = 250 * 1024 * 1024 # 1GB float32
            a = torch.randn(size, dtype=torch.float32, device=device)
            b = torch.randn(size, dtype=torch.float32, device=device)
            c = torch.empty(size, dtype=torch.float32, device=device)
            while True:
                # Sử dụng out=c để thực hiện phép cộng in-place, giảm tải cấp phát động
                torch.add(a, b, out=c)

def main():
    # Phải parse arguments trước khi import torch nếu muốn quản lý CUDA_VISIBLE_DEVICES
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"CUDA_VISIBLE_DEVICES được cấu hình: {args.gpu}")
    
    if not torch.cuda.is_available():
        print("Lỗi: Không tìm thấy GPU hoặc CUDA chưa được cài đặt!")
        return

    num_devices = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(num_devices)]
    print(f"Tìm thấy {num_devices} GPU khả dụng: {devices}")

    threads = []
    try:
        if args.mode == "compute":
            for dev in devices:
                t = threading.Thread(target=stress_compute, args=(args.matrix_size, dev), daemon=True)
                t.start()
                threads.append(t)
        elif args.mode == "memory_vram":
            for dev in devices:
                t = threading.Thread(target=stress_memory_vram, args=(1, dev), daemon=True)
                t.start()
                threads.append(t)
        elif args.mode == "memory_bw":
            for dev in devices:
                t = threading.Thread(target=stress_memory_bandwidth, args=(dev,), daemon=True)
                t.start()
                threads.append(t)
        elif args.mode == "all":
            print("🚀 Kích hoạt TẤT CẢ các chế độ ép xung song song trên mọi GPU...")
            for dev in devices:
                t_comp = threading.Thread(target=stress_compute, args=(args.matrix_size, dev), daemon=True)
                t_bw = threading.Thread(target=stress_memory_bandwidth, args=(dev,), daemon=True)
                t_vram = threading.Thread(target=stress_memory_vram, args=(8, dev), daemon=True)
                
                t_comp.start()
                time.sleep(2)
                t_bw.start()
                time.sleep(2)
                # Cấp phát VRAM nên để cuối cùng để không cản trở việc tạo Tensor của Compute và BW
                t_vram.start()
                
                threads.extend([t_comp, t_bw, t_vram])
            
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu kết thúc. Đang dừng chương trình...")

if __name__ == "__main__":
    main()
