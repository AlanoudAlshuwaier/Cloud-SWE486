import os  
import time  
import psutil  
import torch  
import torchvision.models as models  
from PIL import Image  
import threading  
import statistics  
import matplotlib.pyplot as plt  
import numpy as np  

# importing folder containing input images
IMAGE_FOLDER = "/Users/jumanahalanazy/Desktop/Cloud/resnet_inference/images"
RESULT_FOLDER = IMAGE_FOLDER  #save output diagrams

# Load and innitialize pre-trained ResNet18 model 
from torchvision.models import ResNet18_Weights 
weights = ResNet18_Weights.DEFAULT  
model = models.resnet18(weights=weights)  
model.eval()  
preprocess = weights.transforms()  

# Lists to store CPU and RAM readings for the whole program
whole_cpu_readings = []
whole_ram_readings = []
whole_process = psutil.Process(os.getpid())  
whole_stop_flag = False  
active_inference = False  

# Function to monitor CPU and RAM usage for the whole program
def monitor_whole_program():
    while not whole_stop_flag:
        if active_inference:
            whole_cpu_readings.append(whole_process.cpu_percent(interval=0.1))
            whole_ram_readings.append(whole_process.memory_info().rss / (1024**2))  # Convert bytes to MB
        else:
            time.sleep(0.05)  # Sleep briefly if no active inference (for accuracy)

# Start a separate thread to monitor program-wide resource usage
whole_monitor_thread = threading.Thread(target=monitor_whole_program)
whole_monitor_thread.start()

# Function to run inference on all images in a folder
def run_batch_inference(folder_path):
    
    image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

    if not image_files:
        raise FileNotFoundError(f"No images found in {folder_path}")

    # Preprocess images and stack them into a batch tensor
    tensors = []
    for img_path in image_files:
        img = Image.open(img_path).convert("RGB")
        tensors.append(preprocess(img))
    input_batch = torch.stack(tensors)

    # Prepare monitoring for this batch
    process = psutil.Process(os.getpid())  
    cpu_readings, ram_readings = [], []  
    stop_flag = False  

    # Function to monitor CPU and RAM for this batch
    def monitor_batch():
        while not stop_flag:
            cpu_readings.append(process.cpu_percent(interval=0.1))
            ram_readings.append(process.memory_info().rss / (1024**2))  # MB

    # Start batch monitoring in a separate thread
    monitor_thread = threading.Thread(target=monitor_batch)
    monitor_thread.start()

    # Run inference and measure time
    start_time = time.time()
    with torch.no_grad():  
        _ = model(input_batch)
    end_time = time.time()

    # Stop monitoring thread
    stop_flag = True
    monitor_thread.join()

    # Calculate average CPU and RAM usage for this batch
    inference_time = end_time - start_time
    avg_cpu = statistics.mean(cpu_readings) if cpu_readings else 0.0
    avg_ram = statistics.mean(ram_readings) if ram_readings else 0.0

    return inference_time, avg_cpu, avg_ram, len(image_files)

# Define different batch sizes for testing
batch_sizes = {
    "small": os.path.join(IMAGE_FOLDER, "small"),
    "medium": os.path.join(IMAGE_FOLDER, "medium"),
    "large": os.path.join(IMAGE_FOLDER, "large")
}

results = {}  # Dictionary to store results for each batch

# Run inference for each batch size
for label, folder in batch_sizes.items():
    print(f"\nRunning inference for {label} batch...")
    active_inference = True   
    t, cpu, ram, count = run_batch_inference(folder)
    active_inference = False 
    results[label] = {"time": t, "cpu": cpu, "ram": ram, "count": count}
    print(f"{label.capitalize()} batch ({count} images): "
          f"{t:.2f}s | CPU {cpu:.2f}% | RAM {ram:.2f}MB")

# Stop the program-wide monitoring thread
whole_stop_flag = True
whole_monitor_thread.join()

# Calculate overall program metrics
whole_avg_cpu = sum(whole_cpu_readings)/len(whole_cpu_readings) if whole_cpu_readings else 0
whole_max_cpu = max(whole_cpu_readings) if whole_cpu_readings else 0
whole_avg_ram = sum(whole_ram_readings)/len(whole_ram_readings) if whole_ram_readings else 0
whole_max_ram = max(whole_ram_readings) if whole_ram_readings else 0

# Print whole program metrics
print("\n=== Whole Program Metrics ===")
print(f"Average CPU: {whole_avg_cpu:.2f}% | Peak CPU: {whole_max_cpu:.2f}%")
print(f"Average RAM: {whole_avg_ram:.2f}MB | Peak RAM: {whole_max_ram:.2f}MB")

# Prepare data for plotting
batch_order = ['small', 'medium', 'large']
times = [results[b]["time"] for b in batch_order]
cpus = [results[b]["cpu"] for b in batch_order]
rams = [results[b]["ram"] for b in batch_order]

x = np.arange(len(batch_order))  
width = 0.6  

# Create subplots for metrics
fig, axs = plt.subplots(1, 3, figsize=(18,5))

# Inference Time Plot
axs[0].bar(x, times, width=width, color='tab:red')
axs[0].set_xticks(x)
axs[0].set_xticklabels(batch_order)
axs[0].set_ylabel("Inference Time (s)")
axs[0].set_title("Inference Time by Batch Size")
axs[0].grid(axis='y', linestyle='--', alpha=0.7)
axs[0].axhline(y=sum(times)/len(times), color='grey', linestyle='--', label='Avg per-batch')
axs[0].legend()

# CPU Usage Plot
axs[1].bar(x, cpus, width=width, color='tab:blue', label='Per-batch')
axs[1].set_xticks(x)
axs[1].set_xticklabels(batch_order)
axs[1].set_ylabel("CPU (%)")
axs[1].set_title("CPU Usage by Batch Size")
axs[1].grid(axis='y', linestyle='--', alpha=0.7)
axs[1].axhline(y=whole_avg_cpu, color='red', linestyle='--', label='Whole-program avg')
axs[1].axhline(y=whole_max_cpu, color='green', linestyle='--', label='Whole-program peak')
axs[1].legend()

# RAM Usage Plot
axs[2].bar(x, rams, width=width, color='tab:orange', label='Per-batch')
axs[2].set_xticks(x)
axs[2].set_xticklabels(batch_order)
axs[2].set_ylabel("RAM (MB)")
axs[2].set_title("RAM Usage by Batch Size")
axs[2].grid(axis='y', linestyle='--', alpha=0.7)
axs[2].axhline(y=whole_avg_ram, color='red', linestyle='--', label='Whole-program avg')
axs[2].axhline(y=whole_max_ram, color='green', linestyle='--', label='Whole-program peak')
axs[2].legend()

plt.tight_layout()  # Adjust layout to prevent overlap
plt.savefig(os.path.join(RESULT_FOLDER, "all_metrics.png"))  # Save figure
plt.show()  # Display figure
