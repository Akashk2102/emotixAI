# Emotix AI – Deep Learning & Model Training Deep-Dive

## 1. The FER2013 Dataset

The **Facial Expression Recognition 2013 (FER2013)** dataset was introduced in the ICML 2013 Challenges in Representation Learning.

### Dataset Specifications:
- **Image Size**: $48 \times 48$ pixels, Grayscale.
- **Samples**: 35,887 total images:
  - 28,709 Training samples
  - 3,589 PublicTest samples (Validation)
  - 3,589 PrivateTest samples (Final Evaluation)
- **Classes (7 categories)**:
  `0: Angry`, `1: Disgust`, `2: Fear`, `3: Happy`, `4: Sad`, `5: Surprise`, `6: Neutral`

### Challenges & Label Subjectivity:
1. **Extreme Class Imbalance**:
   - `Happy` (~7,200 images) and `Neutral` (~4,900 images) dominate.
   - `Disgust` has only 436 samples in the entire training set.
2. **Human Benchmark Agreement**:
   - Studies show human accuracy on FER2013 is only **~65% to 68%** because human annotators frequently disagree on subtle expressions (e.g. slight fear vs surprise, neutral vs sadness).
   - Therefore, achieving **~65% validation accuracy** is effectively human-level performance!

---

## 2. Why ResNet-18 & Transfer Learning?

### The Residual Connection Principle:
In standard deep feedforward networks, adding more layers leads to degradation: gradients vanish during backpropagation ($\nabla L \to 0$).

ResNet introduces the **Identity Shortcut**:
$$\mathcal{H}(x) = \mathcal{F}(x, \{W_i\}) + x$$

When backpropagating the loss $\mathcal{E}$:
$$\frac{\partial \mathcal{E}}{\partial x} = \frac{\partial \mathcal{E}}{\partial \mathcal{H}} \left( \frac{\partial \mathcal{F}}{\partial x} + 1 \right)$$

Because the $+1$ term is always preserved, gradients can propagate cleanly back through all 18 layers without vanishing.

### Why Transfer Learning from ImageNet Works for Faces:
1. **Early Conv Layers**: ImageNet filters learn universal edge, boundary, and corner detection (Gabor filters).
2. **Mid Conv Layers**: Learn complex textures, gradients, and contour curves (eyebrow arches, mouth corners).
3. **Adapting Grayscale to RGB**:
   We replicate the 1-channel grayscale image into 3 channels:
   ```python
   # Shape: (48, 48) -> (3, 48, 48) -> Resized to (3, 224, 224)
   rgb_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)
   ```
   This allows us to leverage ImageNet pretrained filters without retraining the early conv layers from scratch.

---

## 3. Custom Classifier Head Design

The default ResNet-18 final layer is `Linear(512, 1000)`. We replace it with:
```python
self.backbone.fc = nn.Sequential(
    nn.Dropout(p=0.35),               # Prevents co-adaptation of neurons
    nn.Linear(512, 256),              # Dimensionality reduction
    nn.BatchNorm1d(256),              # Stabilizes feature distribution
    nn.ReLU(inplace=True),            # Non-linear activation
    nn.Dropout(p=0.25),               # Secondary regularization
    nn.Linear(256, 7)                 # 7 Emotion classes output
)
```

---

## 4. Hyperparameter Tuning Strategies

### 1. Label Smoothing Cross-Entropy Loss:
Standard one-hot loss forces logits to $\pm \infty$, leading to overconfidence on mislabeled images. With label smoothing ($\alpha = 0.1$):
$$y'_k = (1 - \alpha) y_k + \frac{\alpha}{K}$$
This softens target distributions, significantly improving generalization on noisy FER2013 data.

### 2. Cosine Annealing Learning Rate:
$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{T_{cur}}{T_{max}}\pi\right)\right)$$
Starts at $\eta = 10^{-4}$ and gradually decreases to $10^{-6}$, ensuring stable convergence into deep local minima.

### 3. Data Augmentation:
- `RandomHorizontalFlip(p=0.5)`
- `RandomRotation(degrees=10)`
- `RandomResizedCrop(224, scale=(0.85, 1.0))`
- `ColorJitter(brightness=0.2, contrast=0.2)`
