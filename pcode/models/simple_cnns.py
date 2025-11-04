# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import torch.distributions as distributions
__all__ = ["simple_cnn"]


def _decide_num_classes(dataset):
    if "mnist" == dataset:
        return 10
    elif "femnist" == dataset:
        return 20
    elif "emnist" == dataset:
        return 26
    else:
        raise NotImplementedError(f"this dataset ({dataset}) is not supported yet.")




class SqueezeLastTwo(nn.Module):
    """A module which squeezes the last two dimensions, ordinary squeeze can be a problem for batch size 1"""
    def __init__(self):
        super(SqueezeLastTwo, self).__init__()

    def forward(self, x):
        return x.view(x.shape[0], x.shape[1])

class CNNfemnist(nn.Module):
    def __init__(
        self, dataset, w_conv_bias=True, w_fc_bias=False, save_activations=True, conf = None
    ):
        super(CNNfemnist, self).__init__()
        self.conf = conf
        # decide the num of classes.
        self.num_classes = _decide_num_classes(dataset)
        self.conv1 = nn.Conv2d(1, 64, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, 1, padding=1)

        self.bn0 = nn.GroupNorm(8, 64)
        self.bn1 = nn.GroupNorm(8, 128)
        self.bn2 = nn.GroupNorm(8, 128)
        self.bn3 = nn.GroupNorm(8, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.squeezeLastTwo = SqueezeLastTwo()
        
        self.fc1 = nn.Linear(128,64, bias=w_fc_bias)
        
        self.fc2 =  torch.nn.Linear(64, self.num_classes, bias=w_fc_bias)
        
        if("Evolve" in conf.training_method["method"]):
            self.fc1 = None
            self.fc2 = None

        if("Evp" in conf.training_method["method"]):
            self.fc2 = torch.nn.Linear(64, self.num_classes, bias=w_fc_bias)
        
        

    def feature(self, x):
        if(x.shape[1] != 1):
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn0(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn1(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn2(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn3(x)

        x = self.avgpool(x)
        x = self.squeezeLastTwo(x)
        return x
    
            
    def forward(self, x):
        feat = self.feature(x)
        feat = self.fc1(feat)
        return self.fc2(feat)
    
    def feature_foward(self,feat):
        feat = self.fc1(feat)
        return self.fc2(feat)


def simple_cnn(conf):
    dataset = conf.data

    if "mnist" == dataset:
        return CNNfemnist(dataset, w_conv_bias=conf.w_conv_bias, w_fc_bias=conf.w_fc_bias,conf = conf) 
    elif "femnist" == dataset:
        return CNNfemnist(
            dataset, w_conv_bias=conf.w_conv_bias, w_fc_bias=conf.w_fc_bias,conf = conf
        )
    elif "emnist" == dataset:
        return CNNfemnist(
            dataset, w_conv_bias=conf.w_conv_bias, w_fc_bias=conf.w_fc_bias,conf = conf
        )
    else:
        raise NotImplementedError(f"not supported yet.")
