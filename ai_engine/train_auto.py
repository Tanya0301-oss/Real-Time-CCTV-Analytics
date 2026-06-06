import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sentinel_cnn import SentinelCNN
import os

def automated_training_crucible():
    print(">>> INITIATING AUTOMATED DATA INGESTION...")
    
    # 1. THE TRANSLATOR
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])

    # 2. THE LIBRARIAN (Bulletproof Pathing)
    # This mathematically guarantees it finds the dataset folder no matter where you run it from
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(BASE_DIR, "dataset", "train")
    
    if not os.path.exists(dataset_path):
        print(f">>> FATAL ERROR: Cannot find the folder '{dataset_path}'.")
        print(">>> Did you actually name the folders correctly?")
        return

    print(f">>> Reading the filing cabinet at: {dataset_path}")
    
    try:
        # ImageFolder automatically assigns '0' to anomaly and '1' to normal based on alphabetical order
        surveillance_data = datasets.ImageFolder(root=dataset_path, transform=transform)
    except FileNotFoundError:
        print(">>> ERROR: The folders are empty or not structured correctly.")
        return
        
    # 3. THE TRAY FEEDER (Protects your 4GB VRAM)
    dataloader = DataLoader(surveillance_data, batch_size=32, shuffle=True)
    
    print(f">>> Total Images Found: {len(surveillance_data)}")
    print(f">>> Classes Found: {surveillance_data.classes}")

    # 4. SUMMON THE BRAIN
    model = SentinelCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. THE CRUCIBLE
    epochs = 15
    print("\n>>> BEGINNING NEURAL BAKING PROCESS...")
    
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Epoch {epoch + 1}/{epochs} | AI Stupidity Level (Loss): {running_loss / len(dataloader):.4f}")

    # 6. SAVE THE WEIGHTS
    save_path = os.path.join(BASE_DIR, 'ai_engine', 'sentinel_model.pth')
    torch.save(model.state_dict(), save_path)
    print(f"\n>>> TRAINING COMPLETE. New weights saved to '{save_path}'.")

if __name__ == "__main__":
    automated_training_crucible()