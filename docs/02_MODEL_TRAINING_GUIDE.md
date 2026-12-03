# Emotix AI – Deep Learning & Model Training Deep-Dive

## 1. Scope & Problem Framing

Emotix AI is a **visible facial expression classification** system. Given a detected face image, it predicts one of seven visible expression classes (`0: Angry`, `1: Disgust`, `2: Fear`, `3: Happy`, `4: Sad`, `5: Surprise`, `6: Neutral`). It classifies observable facial patterns only and does **not** claim to infer internal emotional states.

---

## 2. The FER2013 Dataset & Its Limitations

### Dataset Specifications:
- **Image Size**: $48 \times 48$ pixels, Grayscale.
- **Samples**: 35,887 total rows (`Training`: 28,709, `PublicTest`: 3,589, `PrivateTest`: 3,589).
- **Classes**: `Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`.

### Key Limitations:
1. **Severe Class Imbalance**: `Happy` (~7,215 train images) far outnumbers `Disgust` (~436 train images).
2. **Duplicate & Noisy Rows**: FER2013 contains duplicate pixel hashes across splits (risking data leakage) and blank/corrupted images. Our `training/eda.py` and `training/dataset.py` detect and remove corrupted/duplicate rows before splitting.
3. **Label Subjectivity**: Human agreement on FER2013 is roughly 65–68% due to subtle or ambiguous expressions.

### Why Accuracy Alone Is Misleading on Imbalanced Datasets:
If a dataset has 28% `Happy` and only 1.5% `Disgust`, a model that ignores `Disgust` completely can still achieve high overall accuracy while having **0% recall** on minority expressions. Therefore, we always report:
- **Macro F1-score** (weights every class equally regardless of frequency)
- **Per-class Precision, Recall, and F1-score**
- **Normalized Confusion Matrix**

And during training, we counter imbalance via:
- `class_weights` (`w_c = N / (K * N_c)`) in `nn.CrossEntropyLoss`
- or `WeightedRandomSampler` (`--imbalance_strategy weighted_sampler`).

---

## 3. Baseline CNN vs. ResNet-18 Transfer Learning

### Model A: Baseline CNN (`src/model/baseline_cnn.py`)
A 4-block CNN (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d`) trained from scratch on $48 \times 48$ inputs.
- **Pros**: Very small parameter count and fast forward pass.
- **Cons**: Must learn edge, contour, and facial-part detectors entirely from ~28k small noisy faces, which limits generalization.

### Model B: ResNet-18 Transfer Learning (`src/model/architecture.py`)
Pretrained on ImageNet (1.28M images) with residual skip connections:
$$\mathcal{H}(x) = \mathcal{F}(x, \{W_i\}) + x$$
- **Why it performs better on FER2013**: Early/mid convolutional layers already capture universal edges, curves, and textures, so fine-tuning with data augmentation (`RandomHorizontalFlip`, `RandomRotation`, `RandomResizedCrop`, `ColorJitter`), label smoothing (`0.1`), and `CosineAnnealingLR` generalizes better without overfitting.

---

## 4. Preprocessing Consistency (Training vs. Inference)

FER2013 images are grayscale, while webcam/uploaded images are RGB/BGR. Both training (`get_train_transforms` / `get_inference_transforms`) and API inference (`prepare_cv2_image`) apply:
1. Illumination normalization (CLAHE at inference for low-light faces)
2. Grayscale conversion replicated to 3 channels
3. Resize to model input size (`224x224` for ResNet-18, `48x48` for Baseline CNN)
4. ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
