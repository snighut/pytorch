import torch
import time

mps = torch.device("mps")
size = 5000

# Create tensors directly on MPS to save transfer time
x = torch.randn(size, size, device=mps)
y = torch.randn(size, size, device=mps)

print("Starting benchmark...")

for i in range(5):
    start = time.time()
    
    # Perform matrix multiplication
    result = torch.mm(x, y)
    
    # CRITICAL: Wait for the GPU to actually finish before stopping the clock
    torch.mps.synchronize() 
    
    end = time.time()
    print(f"Run {i+1}: {end - start:.4f} seconds")