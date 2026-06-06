import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sentinel_cnn import SentinelCNN

def train_the_beast():
    # 1. WAKE THE BRAIN
    print(">>> Summoning the Sentinel CNN...")
    model = SentinelCNN()
    
    # 2. EQUIP THE WEAPONS
    # CrossEntropyLoss is standard for deciding between Categories (Normal vs Anomaly)
    criterion = nn.CrossEntropyLoss()
    # Adam is the smartest Optimizer. He adjusts the learning speed automatically.
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 3. FAKE DATA (THE SIMULATION)
    # Right now, you don't have the VIRAT dataset formatted. 
    # So, we are creating 100 fake images (64x64 pixels, 3 color channels) 
    # and 100 fake labels (0 or 1) just to prove your Quadro P620 can handle the math.
    print(">>> Generating synthetic surveillance data for testing...")
    fake_images = torch.randn(100, 3, 64, 64) 
    fake_labels = torch.randint(0, 2, (100,))  
    
    # Package the fake data into a loader (feeds the AI in batches of 10)
    dataset = TensorDataset(fake_images, fake_labels)
    dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

    # 4. THE CRUCIBLE (TRAINING LOOP)
    epochs = 5
    print(">>> Commencing Training Loop...")
    
    for epoch in range(epochs):
        running_loss = 0.0
        
        for i, data in enumerate(dataloader):
            inputs, labels = data
            
            # Step A: Wipe the Optimizer's memory from the last guess
            optimizer.zero_grad()
            
            # Step B: Make a guess (Forward Pass)
            outputs = model(inputs)
            
            # Step C: How wrong was the guess? (Calculate Loss)
            loss = criterion(outputs, labels)
            
            # Step D: Learn from the mistake (Backward Pass)
            loss.backward()
            
            # Step E: Adjust the flashlights (Optimize)
            optimizer.step()
            
            running_loss += loss.item()
            
        # Print the progress after every Groundhog Day
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {running_loss / len(dataloader):.4f}")

    print(">>> TRAINING COMPLETE. The brain has formed its first memories.")
    
    # 5. SAVE THE BRAIN
    torch.save(model.state_dict(), "sentinel_model.pth")
    print(">>> Model saved as 'sentinel_model.pth'. Ready for the Django Engine.")

if __name__ == "__main__":
    train_the_beast()