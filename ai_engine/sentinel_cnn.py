import torch
import torch.nn as nn
import torch.nn.functional as F

class SentinelCNN(nn.Module):
    def __init__(self):
        super(SentinelCNN, self).__init__()
        
        # --- THE HIDDEN LAYERS (The Aunties with Flashlights) ---
        # Conv2d: The computer slides a filter over the image looking for patterns.
        # It takes 3 color channels (RGB) and creates 16 feature maps (16 different Aunties looking for different things).
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        
        # MaxPool2d: The Head Gossip Auntie. She takes a 2x2 grid of pixels and ONLY keeps the loudest/highest number.
        # This shrinks the image data by half so the brain doesn't explode.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Second Hidden Layer: We take the 16 rumors from the first Aunties and pass them to 32 Senior Aunties.
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # --- THE FULLY CONNECTED LAYERS (The Executioners) ---
        # Once the image is reduced to tiny, concentrated data points, we flatten it.
        # (Assuming we resize our input CCTV frames to 64x64 pixels before feeding them here).
        # 64x64 halved twice by pooling becomes 16x16.
        self.fc1 = nn.Linear(32 * 16 * 16, 128) # Condense into 128 brain cells
        self.fc2 = nn.Linear(128, 2)            # Output: 2 classes (e.g., [0] = Normal, [1] = Anomaly/Intruder)

    def forward(self, x):
        # The data's journey through the void:
        # 1. Pass through Conv1, apply ReLU (activation function: "If negative, ignore. If positive, keep").
        x = self.pool(F.relu(self.conv1(x)))
        
        # 2. Pass through Conv2, apply ReLU, then pool again.
        x = self.pool(F.relu(self.conv2(x)))
        
        # 3. Flatten the 2D matrices into a 1D list of numbers.
        x = x.view(-1, 32 * 16 * 16)
        
        # 4. Pass through the final decision-making layers.
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x

# Test the heartbeat of the model
if __name__ == "__main__":
    model = SentinelCNN()
    print("THE SENTINEL BRAIN IS ALIVE.")
    print(model)