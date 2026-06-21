import os
import argparse
import time
import threading
import torch

# Event để thông báo dừng tất cả các thread một cách an toàn
exit_event = threading.Event()

def parse_args():
    parser = argparse.ArgumentParser(description="GPU Stress Test to maximize Compute and Memory metrics")
    parser.add_argument("--mode", type=str, choices=["compute", "memory_vram", "memory_bw", "all"], required=True, help="Mode to run the stress test")
    parser.add_argument("--gpu", "-g", type=str, default="0", help="GPU ID to use (Default: 0)")
    parser.add_argument("--matrix_size", type=int, default=16384, help="Size of matrix for compute stress test (Default: 16384)")
    parser.add_argument("--use_graph", action="store_true", help="Use CUDA Graphs to minimize CPU-GPU launch overhead (ideal for small matrices)")
    parser.add_argument("--dtype", type=str, choices=["float16", "bfloat16", "float32"], default="float16", help="Data type for compute stress test (Default: float16)")
    parser.add_argument("--allow_tf32", action="store_true", help="Allow TF32 on Ampere+ GPUs for float32 (utilizes Tensor Cores)")
    return parser.parse_args()

def stress_compute(matrix_size, device="cuda:0", use_graph=False, dtype_str="float16", allow_tf32=False):
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32
    }
    dtype = dtype_map.get(dtype_str, torch.float16)

    with torch.cuda.device(device):
        # Kiểm tra sự hỗ trợ phần cứng của Tensor Cores
        major, minor = torch.cuda.get_device_capability(device)
        is_tensor_core_supported = major >= 7
        
        # Xác định phần cứng mục tiêu dựa trên cấu hình cấu hình
        is_targeting_tensor_cores = (dtype_str in ["float16", "bfloat16"] or (dtype_str == "float32" and allow_tf32)) and is_tensor_core_supported
        target_hardware = "Tensor Cores (Qua metric tensor_Active)" if is_targeting_tensor_cores else "Standard CUDA Cores (SM Active)"

        print(f"🔥 Bắt đầu ép xung Compute ({target_hardware}) trên {device}...")
        print(f"   - Kích thước ma trận: {matrix_size}x{matrix_size}")
        print(f"   - Kiểu dữ liệu (Dtype): {dtype_str}")
        print(f"   - Kích hoạt TF32: {allow_tf32}")
        print(f"   - Hỗ trợ Tensor Cores phần cứng: {'Có' if is_tensor_core_supported else 'Không'}")
        print(f"   - Sử dụng CUDA Graphs: {use_graph}")

        # Cấu hình TF32 cho các phép tính toán float32 và tối ưu hóa cuDNN benchmark
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = True

        a = torch.randn(matrix_size, matrix_size, dtype=dtype, device=device)
        b = torch.randn(matrix_size, matrix_size, dtype=dtype, device=device)
        c = torch.empty(matrix_size, matrix_size, dtype=dtype, device=device)

        if use_graph:
            # Sử dụng một stream riêng để đảm bảo warmup, capture và replay xảy ra trên cùng một stream.
            # Điều này cực kỳ quan trọng vì nếu warmup trên stream khác, việc khởi tạo cuBLAS/workspace
            # sẽ diễn ra trong quá trình capture trên stream mới, dẫn đến lỗi capture ngầm (Silent Graph Break/Fail)
            # và không thể tối ưu hóa/kích hoạt Tensor Cores.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                # 1. Warm up cuBLAS trên stream 's'
                for _ in range(11):
                    torch.matmul(a, b, out=c)
                
                # 2. Bắt đầu capture CUDA Graph trên chính stream 's'
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(50):
                        torch.matmul(a, b, out=c)
            
            print(f"✅ [{device}] CUDA Graph đã được ghi thành công với 50 phép nhân ma trận lặp. Đang ép xung...")
            
            # 3. Replay trên stream 's' và đồng bộ hóa định kỳ để tránh tràn hàng đợi và nghẽn CPU (CPU Starvation)
            with torch.cuda.stream(s):
                while not exit_event.is_set():
                    g.replay()
                    s.synchronize() # Chờ GPU hoàn thành 50 phép nhân trước khi xếp hàng loạt tiếp theo
        else:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                while not exit_event.is_set():
                    # Sử dụng out=c để ghi đè trực tiếp lên vùng nhớ có sẵn, tránh cấp phát mới liên tục
                    torch.matmul(a, b, out=c)

def stress_memory_vram(reserve_blocks=1, device="cuda:0"):
    print(f"🧠 Bắt đầu ép xung Dung lượng VRAM (Memory Capacity) trên {device}...")
    with torch.cuda.device(device):
        tensors = []
        try:
            # Cấp phát từng block 500MB (125 * 1024 * 1024 float32 = 500MB)
            block_size = 125 * 1024 * 1024 
            while not exit_event.is_set():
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
                while not exit_event.is_set():
                    time.sleep(0.5)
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
            while not exit_event.is_set():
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
                t = threading.Thread(target=stress_compute, args=(args.matrix_size, dev, args.use_graph, args.dtype, args.allow_tf32), daemon=True)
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
                t_comp = threading.Thread(target=stress_compute, args=(args.matrix_size, dev, args.use_graph, args.dtype, args.allow_tf32), daemon=True)
                t_bw = threading.Thread(target=stress_memory_bandwidth, args=(dev,), daemon=True)
                t_vram = threading.Thread(target=stress_memory_vram, args=(8, dev), daemon=True)
                
                t_comp.start()
                time.sleep(2)
                t_bw.start()
                time.sleep(2)
                # Cấp phát VRAM nên để cuối cùng để không cản trở việc tạo Tensor của Compute và BW
                t_vram.start()
                
                threads.extend([t_comp, t_bw, t_vram])
            
        while not exit_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n🛑 Đã nhận tín hiệu kết thúc. Đang dọn dẹp và dừng các thread...")
        exit_event.set()
        # Chờ các thread dừng hẳn (vì daemon=True, ta cho chúng 1 giây để dừng chạy CUDA API)
        time.sleep(1.0)
        print("✅ Đã dọn dẹp xong. Thoát chương trình.")

if __name__ == "__main__":
    main()
