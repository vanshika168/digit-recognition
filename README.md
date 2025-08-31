# Handwritten Digit Recognition with Logistic Regression

A machine learning project that recognizes handwritten digits (0-9) using logistic regression implemented in PyTorch.

## Project Overview

This project implements a simple but effective digit recognition system using:
- **Dataset**: MNIST (70,000 handwritten digit images)
- **Algorithm**: Logistic Regression
- **Framework**: PyTorch
- **Accuracy**: ~92-93% on test data

## What This Project Does

1. **Loads the MNIST dataset** - Famous collection of 28x28 pixel handwritten digits
2. **Preprocesses the data** - Normalizes pixel values for better training
3. **Trains a logistic regression model** - Learns to classify digits 0-9
4. **Evaluates performance** - Tests accuracy on unseen data
5. **Visualizes results** - Shows sample predictions and training progress

## Files in This Repository

- `digit_recognition.py` - Main project code
- `README.md` - This file
- `requirements.txt` - Required Python packages
- `sample_digits.png` - Sample training data visualization
- `training_loss.png` - Training progress chart
- `predictions.png` - Model predictions visualization
- `digit_recognition_model.pth` - Trained model (created after running)

## How to Run This Project

### Prerequisites
- Python 3.8 or higher
- Git (for cloning the repository)

### Installation Steps

1. **Clone this repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/digit-recognition.git
   cd digit-recognition
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the project**
   ```bash
   python digit_recognition.py
   ```

The script will:
- Download the MNIST dataset automatically
- Train the model (takes 2-3 minutes)
- Show visualizations
- Save the trained model
- Display final accuracy

## Understanding the Results

### What You'll See:
1. **Sample Digits**: Visual of training data
2. **Training Progress**: Loss decreasing over time (good!)
3. **Test Accuracy**: How well the model performs (~92-93%)
4. **Predictions**: Examples of what the model predicts vs. actual labels

### Expected Performance:
- **Training Time**: 2-3 minutes on most computers
- **Final Accuracy**: 92-93% (very good for logistic regression!)
- **Model Size**: Very small (~31KB)

## How It Works (Simple Explanation)

1. **Input**: 28x28 pixel image (784 numbers representing brightness)
2. **Processing**: Multiply each pixel by a learned weight, add bias
3. **Output**: 10 probability scores (one for each digit 0-9)
4. **Prediction**: Choose the digit with highest probability

### Mathematical Formula:
```
prediction = Softmax(W × pixels + b)
```
Where:
- W = weights learned during training
- pixels = flattened 784 pixel values
- b = bias terms
- Softmax = converts to probabilities

## Project Structure

```
digit-recognition/
│
├── digit_recognition.py     # Main code
├── README.md               # Documentation
├── requirements.txt        # Dependencies
├── data/                  # MNIST dataset (auto-downloaded)
├── sample_digits.png      # Visualizations (generated)
├── training_loss.png      # Training progress (generated)
├── predictions.png        # Predictions (generated)
└── digit_recognition_model.pth  # Trained model (generated)
```

## Learning Outcomes

After completing this project, you'll understand:
- How machine learning models learn from data
- Basic PyTorch operations and workflow
- Data preprocessing and normalization
- Training loops and optimization
- Model evaluation and visualization
- Saving and loading trained models

## Next Steps

To improve this project, you could:
1. **Try different algorithms**: Neural networks, CNNs, SVMs
2. **Experiment with hyperparameters**: Learning rate, batch size, epochs
3. **Add data augmentation**: Rotate, scale, or shift images
4. **Deploy the model**: Create a web app or mobile app
5. **Try other datasets**: CIFAR-10, Fashion-MNIST

## Common Issues and Solutions

### "ModuleNotFoundError"
- Make sure you installed all requirements: `pip install -r requirements.txt`

### Low Accuracy (<90%)
- This is normal! Logistic regression is simple but limited
- Try running for more epochs or adjusting learning rate

### Slow Training
- Normal on older computers
- Training should complete in under 5 minutes

## Technologies Used

- **Python**: Programming language
- **PyTorch**: Machine learning framework
- **Matplotlib**: Visualization
- **NumPy**: Numerical computations
- **Torchvision**: Computer vision datasets and utilities

## Author

Created as a learning project to understand:
- Machine learning fundamentals
- PyTorch framework
- Git and GitHub workflow
- Project documentation

## License

This project is open source and available under the MIT License.
