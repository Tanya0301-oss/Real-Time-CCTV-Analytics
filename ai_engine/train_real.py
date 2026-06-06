import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import TensorDataset, DataLoader
from sentinel_cnn import SentinelCNN
import os

def capture_and_train():
    print(">>> INITIALIZING NEURAL UPLOAD PROTOCOL...")
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])

    normal_frames = []
    anomaly_frames = []

    camera = cv2.VideoCapture('../cctv_test.mp4')
    
    print("\n" + "="*50)
    print("📷 INSTRUCTIONS:")
    print("1. Press 'N' repeatedly to capture NORMAL frames (Empty room).")
    print("2. Press 'A' repeatedly to capture ANOMALY frames (You in the frame).")
    print("3. Press 'Q' when you have 50 of each to START TRAINING.")
    print("="*50 + "\n")

    while True:
        ret, frame = camera.read()
        if not ret: 
            break
            
        # Flip the frame to fix your inverted laptop setup
        frame = cv2.flip(frame, -1)

        # Show the score on the screen
        cv2.putText(frame, f"Normal (N): {len(normal_frames)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Anomaly (A): {len(anomaly_frames)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Data Collection (Press Q to finish)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('n'):
            normal_frames.append(transform(frame))
        elif key == ord('a'):
            anomaly_frames.append(transform(frame))
        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    if len(normal_frames) < 10 or len(anomaly_frames) < 10:
        print(">>> ERROR: You didn't capture enough data. The brain starves. Exiting.")
        return

    print(f"\n>>> CAPTURE COMPLETE. Normal: {len(normal_frames)} | Anomaly: {len(anomaly_frames)}")
    print(">>> BEGINNING THE CRUCIBLE (TRAINING)...\n")

    # Stack the lists into PyTorch Tensors
    X_normal = torch.stack(normal_frames)
    y_normal = torch.zeros(len(normal_frames), dtype=torch.long) # 0 = Normal
    
    X_anomaly = torch.stack(anomaly_frames)
    y_anomaly = torch.ones(len(anomaly_frames), dtype=torch.long) # 1 = Anomaly

    # Combine them
    X_train = torch.cat([X_normal, X_anomaly], dim=0)
    y_train = torch.cat([y_normal, y_anomaly], dim=0)

    # Package into a Dataloader
    dataset = TensorDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # Summon the Brain
    model = SentinelCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 15
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"Groundhog Day {epoch + 1}/{epochs} | AI Stupidity Level (Loss): {running_loss / len(dataloader):.4f}")

    # Save the new, actually intelligent brain
    torch.save(model.state_dict(), "sentinel_model.pth")
    print("\n>>> NEW MEMORIES SAVED to 'sentinel_model.pth'.")
    print(">>> The AI now knows your face.")

if __name__ == "__main__":
    capture_and_train()