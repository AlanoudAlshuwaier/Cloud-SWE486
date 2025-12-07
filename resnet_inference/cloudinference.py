import os
import io
import time
import psutil
import torch
import statistics
import threading
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights
from google.cloud import vision
import requests

# ================================
# CONFIGURATION
# ================================
IMAGE_FOLDER = "/Users/jumanahalanazy/Desktop/Cloud/resnet_inference/images"
RESULT_FOLDER = IMAGE_FOLDER
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Google Cloud credentials
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/Users/jumanahalanazy/Desktop/Cloud/resnet_inference/phase3-477208-82354d9e29dd copy.json"

client = vision.ImageAnnotatorClient()

# ================================
# LOCAL INFERENCE SETUP (ResNet18)
# ================================
weights = ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model.eval()
preprocess = weights.transforms()

whole_cpu_readings = []
whole_ram_readings = []
whole_process = psutil.Process(os.getpid())
whole_stop_flag = False
active_inference = False

def monitor_whole_program():
    while not whole_stop_flag:
        if active_inference:
            whole_cpu_readings.append(whole_process.cpu_percent(interval=0.1))
            whole_ram_readings.append(whole_process.memory_info().rss / (1024**2))
        else:
            time.sleep(0.05)

whole_monitor_thread = threading.Thread(target=monitor_whole_program)
whole_monitor_thread.start()

def run_local_inference(folder_path):
    image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    if not image_files:
        raise FileNotFoundError(f"No images found in {folder_path}")

    tensors = []
    for img_path in image_files:
        img = Image.open(img_path).convert("RGB")
        tensors.append(preprocess(img))
    input_batch = torch.stack(tensors)

    process = psutil.Process(os.getpid())
    cpu_readings, ram_readings = [], []
    stop_flag = False

    def monitor_batch():
        while not stop_flag:
            cpu_readings.append(process.cpu_percent(interval=0.1))
            ram_readings.append(process.memory_info().rss / (1024**2))

    monitor_thread = threading.Thread(target=monitor_batch)
    monitor_thread.start()

    start_time = time.time()
    with torch.no_grad():
        _ = model(input_batch)
    end_time = time.time()

    stop_flag = True
    monitor_thread.join()

    inference_time = end_time - start_time
    avg_cpu = statistics.mean(cpu_readings) if cpu_readings else 0.0
    avg_ram = statistics.mean(ram_readings) if ram_readings else 0.0

    return inference_time, avg_cpu, avg_ram, len(image_files)

# ================================
# CLOUD INFERENCE (Google Vision)
# ================================
def ping_latency():
    try:
        start = time.time()
        _ = requests.get("https://vision.googleapis.com", timeout=5)
        end = time.time()
        return (end - start) * 1000  # ms
    except:
        return None

def run_cloud_inference(folder_path):
    image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    if not image_files:
        raise FileNotFoundError(f"No images found in {folder_path}")

    latencies = []
    times = []
    for img_path in image_files:
        with io.open(img_path, 'rb') as image_file:
            content = image_file.read()
        image = vision.Image(content=content)
        net_latency = ping_latency()

        start = time.time()
        response = client.label_detection(image=image)
        end = time.time()

        total_time = end - start
        latencies.append(net_latency)
        times.append(total_time)

    avg_time = statistics.mean(times)
    avg_latency = statistics.mean([l for l in latencies if l is not None])
    return avg_time, avg_latency, len(image_files)

# ================================
# RUN BENCHMARKS
# ================================
batch_sizes = {
    "small": os.path.join(IMAGE_FOLDER, "small"),
    "medium": os.path.join(IMAGE_FOLDER, "medium"),
    "large": os.path.join(IMAGE_FOLDER, "large")
}

local_results = {}
cloud_results = {}

print("\n=== LOCAL INFERENCE ===")
for label, folder in batch_sizes.items():
    print(f"\nRunning local inference for {label} batch...")
    active_inference = True
    t, cpu, ram, count = run_local_inference(folder)
    active_inference = False
    local_results[label] = {"time": t, "cpu": cpu, "ram": ram, "count": count}
    print(f"{label.capitalize()} batch ({count} imgs): {t:.2f}s | CPU {cpu:.2f}% | RAM {ram:.2f}MB")

print("\n=== CLOUD INFERENCE ===")
for label, folder in batch_sizes.items():
    print(f"\nRunning cloud inference for {label} batch...")
    t, latency, count = run_cloud_inference(folder)
    cloud_results[label] = {"time": t, "latency": latency, "count": count}
    print(f"{label.capitalize()} batch ({count} imgs): {t:.2f}s | Network Latency {latency:.1f}ms")

whole_stop_flag = True
whole_monitor_thread.join()

# ================================
# SUMMARY TABLE
# ================================
print("\n=== PERFORMANCE COMPARISON ===")
print(f"{'Batch':<10}{'Local (s)':<12}{'Cloud (s)':<12}{'Latency (ms)':<15}{'CPU (%)':<10}{'RAM (MB)':<10}")
for b in batch_sizes.keys():
    print(f"{b:<10}{local_results[b]['time']:<12.2f}{cloud_results[b]['time']:<12.2f}"
          f"{cloud_results[b]['latency']:<15.1f}{local_results[b]['cpu']:<10.2f}{local_results[b]['ram']:<10.2f}")

# ================================
# VISUALIZE RESULTS
# ================================
batch_order = list(batch_sizes.keys())
local_times = [local_results[b]["time"] for b in batch_order]
cloud_times = [cloud_results[b]["time"] for b in batch_order]
latencies = [cloud_results[b]["latency"] for b in batch_order]

x = np.arange(len(batch_order))
width = 0.35

fig, axs = plt.subplots(1, 2, figsize=(12,5))

# Inference Times Comparison
axs[0].bar(x - width/2, local_times, width, label='Local', color='tab:blue')
axs[0].bar(x + width/2, cloud_times, width, label='Cloud', color='tab:orange')
axs[0].set_xticks(x)
axs[0].set_xticklabels(batch_order)
axs[0].set_ylabel("Inference Time (s)")
axs[0].set_title("Local vs Cloud Inference Time")
axs[0].legend()
axs[0].grid(axis='y', linestyle='--', alpha=0.7)

# Latency Graph
axs[1].bar(x, latencies, width=0.5, color='tab:green')
axs[1].set_xticks(x)
axs[1].set_xticklabels(batch_order)
axs[1].set_ylabel("Network Latency (ms)")
axs[1].set_title("Cloud Network Latency per Batch")
axs[1].grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "cloud_vs_local_comparison.png"))
plt.show()
