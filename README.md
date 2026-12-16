# Fashion CNN Enhancement

A Deep Learning project that explores the impact of image enhancement techniques on Convolutional Neural Network (CNN) performance. The project compares classification accuracy using original images and enhanced images across three popular datasets: Fashion-MNIST, MNIST, and CIFAR-10.

##  Project Overview

The main objective of this project is to investigate whether image enhancement techniques can improve image classification performance.

Two CNN models are trained and evaluated:

- **Original CNN:** Trained using the original dataset images.
- **Enhanced CNN:** Trained using images processed with image enhancement techniques.

Both models use the same CNN architecture, allowing a fair comparison of their performance.

##  Objectives

- Implement a CNN-based image classification system.
- Apply image enhancement techniques using OpenCV.
- Compare original and enhanced image datasets.
- Evaluate model performance using accuracy, loss, and confusion matrices.
- Generate visual reports and performance dashboards.

##  Tech Stack

- Python
- TensorFlow & Keras
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

##  Datasets

The project supports three datasets:

| Dataset | Description |
|---|---|
| Fashion-MNIST | Classification of clothing items |
| MNIST | Handwritten digit recognition |
| CIFAR-10 | Classification of everyday objects |

Each dataset contains 10 different classes.

##  Image Enhancement Techniques

The project applies different preprocessing techniques depending on the image type.

**For Grayscale Images:**
- Histogram Equalization
- Gaussian Blur

**For Color Images:**
- RGB to YUV Color Space Conversion
- Histogram Equalization on the luminance channel
- YUV to RGB Conversion
- Gaussian Blur

These techniques are implemented using OpenCV.

##  CNN Architecture

The same CNN architecture is used for both original and enhanced datasets.

| Layer | Configuration |
|---|---|
| Input Layer | Dataset-specific input shape |
| Conv2D | 32 filters, 3×3 kernel, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3 kernel, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | Feature extraction |
| Dense | 128 neurons, ReLU |
| Dropout | 0.3 |
| Output Layer | 10 neurons, Softmax |

**Training Configuration:**
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Batch Size: 64
- Maximum Epochs: 10
- Validation Split: 10%
- Early Stopping: Enabled
- Model Checkpointing: Enabled

## 📊 Results

The recorded Fashion-MNIST experiment produced the following results:

| Model | Test Accuracy |
|---|---:|
| Original CNN | 90.93% |
| Enhanced CNN | 89.97% |

**Observation:**

The original CNN achieved better accuracy than the enhanced CNN in this experiment.

This demonstrates that image enhancement does not always guarantee better classification performance. The effectiveness of enhancement depends on the dataset and the preprocessing techniques applied.

##  Visualizations

The project generates several visual reports:

### 1. Original vs Enhanced Images
Compares the input images before and after enhancement.

![Original vs Enhanced](original_vs_enhanced.png)

### 2. Accuracy Comparison

![Accuracy Comparison](Fashion-MNIST_accuracy_original.png)

### 3. Confusion Matrices

The confusion matrices help analyze classification performance across different classes.

![Original Confusion Matrix](Fashion-MNIST_confusion_matrix_original.png)

![Enhanced Confusion Matrix](Fashion-MNIST_confusion_matrix_enhanced.png)

### 4. Performance Dashboard

![Performance Dashboard](Fashion-MNIST_dashboard.png)

##  Project Structure

```text
Fashion-cnn-enhancement/
│
├── main.py
├── datasets.py
├── enhancement.py
├── model_utils.py
├── requirements.txt
│
├── best_original_model.keras
├── best_enhanced_model.keras
│
├── accuracy_original.png
├── accuracy_enhanced.png
├── loss_original.png
├── loss_enhanced.png
│
├── confusion_matrix_original.png
├── confusion_matrix_enhanced.png
├── original_vs_enhanced.png
│
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/samarthyaaa/Fashion-cnn-enhancement.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Fashion-cnn-enhancement
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Project

```bash
python main.py
```

Select your preferred dataset when prompted:

```text
1. Fashion-MNIST
2. MNIST
3. CIFAR-10
```

Enter the corresponding dataset number to start training and evaluation.

##  Generated Outputs

After execution, the project automatically generates:

- Trained CNN models.
- Original and enhanced image comparisons.
- Training and validation accuracy graphs.
- Training and validation loss graphs.
- Confusion matrices.
- Classification reports.
- Performance comparison dashboards.
- Final accuracy comparison reports.

##  Future Enhancements

- Experiment with advanced image enhancement techniques.
- Improve CNN architecture and hyperparameter tuning.
- Implement data augmentation.
- Compare additional deep learning architectures.
- Improve classification accuracy through advanced preprocessing.
- Perform detailed class-wise performance analysis.

## 👨‍💻 Author

**Samarthya Sharma**

GitHub: [@samarthyaaa](https://github.com/samarthyaaa)

---

⭐ If you find this project interesting, consider giving the repository a star!
