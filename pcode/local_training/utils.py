# -*- coding: utf-8 -*-
import math
import numpy as np
import torch
import torch.nn as nn
import random
import torchvision.transforms as transforms

def get_num_classes(data_name):
    if data_name == "femnist":
        return 62
    elif data_name == "mnist":
        return 10
    elif data_name == "emnist":
        return 26

def get_proto(features, labels, num_classes, use_cosine = False):
    device = features.device
    prototypes = torch.zeros((num_classes, features.size(1)), device=device)
    class_counts = torch.zeros(num_classes, device=device)
    if(use_cosine):
        features = features / features.norm(dim=1, keepdim=True)
    
    for class_idx in range(num_classes):
        class_sample_idx = (labels == class_idx).nonzero(as_tuple=True)[0]
        if class_sample_idx.size(0) > 0:
            prototypes[class_idx] = features[class_sample_idx].mean(dim=0)
            class_counts[class_idx] = class_sample_idx.size(0)
    empty_classes = (class_counts == 0)
    if empty_classes.any():
        prototypes[empty_classes] = torch.zeros_like(features[0], device=device)
        
    return prototypes
# from edg
def euclidean_dist(x, y):
    # x: N x D
    # y: M x D
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    assert d == y.size(1)

    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)
    results = torch.pow(x - y, 2).sum(2)
    return results