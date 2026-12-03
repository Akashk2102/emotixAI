"""
Pytest suite for Emotix AI CNN architectures (Baseline CNN & ResNet-18).
"""

import torch
from src.model.architecture import BaselineEmotionCNN, EmotionResNet18, build_emotion_model
from src.model.utils import count_parameters


def test_baseline_cnn_forward_48_and_224():
    model = BaselineEmotionCNN(num_classes=7)
    model.eval()

    x_48 = torch.randn(2, 3, 48, 48)
    logits_48 = model(x_48)
    assert logits_48.shape == (2, 7)

    x_224 = torch.randn(2, 3, 224, 224)
    probs_224 = model.get_probabilities(x_224)
    assert probs_224.shape == (2, 7)
    assert torch.allclose(probs_224.sum(dim=1), torch.ones(2), atol=1e-5)


def test_resnet18_forward_and_probabilities():
    model = EmotionResNet18(num_classes=7, pretrained=False)
    model.eval()

    x = torch.randn(3, 3, 224, 224)
    logits = model(x)
    probs = model.get_probabilities(x)

    assert logits.shape == (3, 7)
    assert probs.shape == (3, 7)
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)


def test_build_emotion_model_factory():
    baseline = build_emotion_model(model_type="baseline", pretrained=False)
    resnet = build_emotion_model(model_type="resnet18", pretrained=False)

    b_total, _ = count_parameters(baseline)
    r_total, _ = count_parameters(resnet)

    assert b_total > 0
    assert r_total > b_total
