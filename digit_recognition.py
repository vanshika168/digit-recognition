# Handwritten Digit Recognition using Logistic Regression in PyTorch
# This project recognizes handwritten digits (0-9) using the MNIST dataset

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

# Check if GPU is available (optional, will use CPU if not)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Step 1: Prepare the Data
print("Loading MNIST dataset...")

# Transform to convert images to tensors and normalize them
transform = transforms.Compose([
    transforms.ToTensor(),  # Convert PIL image to tensor
    transforms.Normalize((0.1307,), (0.3081,))  # Normalize with MNIST mean and std
])

# Download and load the training and test datasets
train_dataset = torchvision.datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root='./data', 
    train=False, 
    download=True, 
    transform=transform
)

# Create data loaders
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# Step 2: Define the Logistic Regression Model
class LogisticRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(LogisticRegression, self).__init__()
        # Linear transformation: y = Wx + b
        self.linear = nn.Linear(input_size, num_classes)
    
    def forward(self, x):
        # Flatten the image from 28x28 to 784
        x = x.view(x.size(0), -1)
        # Apply linear transformation
        out = self.linear(x)
        return out

# Model parameters
input_size = 28 * 28  # MNIST images are 28x28 pixels
num_classes = 10      # Digits 0-9
learning_rate = 0.001
num_epochs = 10

# Create the model
model = LogisticRegression(input_size, num_classes).to(device)

# Step 3: Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()  # Good for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Step 4: Training Function
def train_model():
    model.train()  # Set model to training mode
    train_losses = []
    
    print("Starting training...")
    for epoch in range(num_epochs):
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            # Move data to device
            data, targets = data.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimization
            optimizer.zero_grad()  # Clear gradients
            loss.backward()        # Compute gradients
            optimizer.step()       # Update parameters
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            epoch_loss += loss.item()
            
            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        # Calculate average loss and accuracy for the epoch
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100 * correct / total
        train_losses.append(avg_loss)
        
        print(f'Epoch [{epoch+1}/{num_epochs}] Complete - Average Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    return train_losses

# Step 5: Testing Function
def test_model():
    model.eval()  # Set model to evaluation mode
    with torch.no_grad():  # Disable gradient computation for efficiency
        correct = 0
        total = 0
        test_loss = 0
        
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = test_loss / len(test_loader)
        
        print(f'Test Accuracy: {accuracy:.2f}%')
        print(f'Test Loss: {avg_loss:.4f}')
        return accuracy, avg_loss

# Step 6: Visualization Functions
def visualize_samples():
    """Display some sample images with their labels"""
    # Get a batch of training data
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.suptitle('Sample MNIST Digits', fontsize=16)
    
    for i in range(10):
        row = i // 5
        col = i % 5
        
        # Convert tensor to numpy and reshape
        img = images[i].squeeze().numpy()
        
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'Label: {labels[i].item()}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_digits.png')
    plt.show()

def plot_training_loss(losses):
    """Plot the training loss over epochs"""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, 'b-', linewidth=2)
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('training_loss.png')
    plt.show()

def test_predictions():
    """Test the model on some sample images and show predictions"""
    model.eval()
    
    # Get a batch of test data
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
    
    # Move back to CPU for visualization
    images = images.cpu()
    predicted = predicted.cpu()
    labels = labels.cpu()
    
    # Plot first 10 images with predictions
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.suptitle('Model Predictions vs True Labels', fontsize=16)
    
    for i in range(10):
        row = i // 5
        col = i % 5
        
        img = images[i].squeeze().numpy()
        
        axes[row, col].imshow(img, cmap='gray')
        
        # Color the title based on correctness
        if predicted[i] == labels[i]:
            color = 'green'
            title = f'✓ Pred: {predicted[i].item()}, True: {labels[i].item()}'
        else:
            color = 'red'
            title = f'✗ Pred: {predicted[i].item()}, True: {labels[i].item()}'
        
        axes[row, col].set_title(title, color=color)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions.png')
    plt.show()

# Step 7: Save and Load Model Functions
def save_model():
    """Save the trained model"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'input_size': input_size,
        'num_classes': num_classes,
    }, 'digit_recognition_model.pth')
    print("Model saved as 'digit_recognition_model.pth'")

def load_model(filepath):
    """Load a saved model"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from '{filepath}'")

# Step 8: Main Execution
def main():
    print("=" * 50)
    print("HANDWRITTEN DIGIT RECOGNITION PROJECT")
    print("=" * 50)
    
    # Visualize some sample data
    print("\n1. Visualizing sample digits...")
    visualize_samples()
    
    # Train the model
    print("\n2. Training the model...")
    train_losses = train_model()
    
    # Plot training progress
    print("\n3. Plotting training progress...")
    plot_training_loss(train_losses)
    
    # Test the model
    print("\n4. Testing the model...")
    test_accuracy, test_loss = test_model()
    
    # Show some predictions
    print("\n5. Showing sample predictions...")
    test_predictions()
    
    # Save the model
    print("\n6. Saving the model...")
    save_model()
    
    print("\n" + "=" * 50)
    print("PROJECT COMPLETE!")
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")
    print("Files created:")
    print("- digit_recognition_model.pth (your trained model)")
    print("- sample_digits.png (sample training data)")
    print("- training_loss.png (training progress)")
    print("- predictions.png (model predictions)")
    print("=" * 50)

# Run the project
if __name__ == "__main__":
    main()
