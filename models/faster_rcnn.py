# models/faster_rcnn.py
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def build_model(num_classes: int, pretrained=True):
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def freeze_backbone(model, freeze=True):
    for p in model.backbone.parameters():
        p.requires_grad = not (freeze)

def freeze_rpn(model, freeze=True):
    for p in model.rpn.parameters():
        p.requires_grad = not (freeze)

def only_roi_heads_trainable(model):
    freeze_backbone(model, True)
    freeze_rpn(model, True)
    for p in model.roi_heads.parameters():
        p.requires_grad = True

def load_state_dict_loose(model, path, device="cpu"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=False)
