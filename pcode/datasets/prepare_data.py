# -*- coding: utf-8 -*-
import os

import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np
import torch

from pcode.datasets.loader.femnist import define_femnist_folder
from pcode.datasets.loader.mnist import define_mnist_folder, define_emnist_folder

import pcode.utils.op_paths as op_paths

"""the entry for classification tasks."""



def _get_mnist(root, split, transform, target_transform, download):
    is_train = split == "train"
    transform = transforms.Compose([transforms.ToTensor()])
    return define_mnist_folder(
        root=root,
        is_train=is_train,
        transform=transform,
        target_transform=target_transform,
        download=download,
    )
    
def _get_emnist(root, split, transform, target_transform, download):
    is_train = split == "train"
    transform = transforms.Compose([transforms.ToTensor()])
    return define_emnist_folder(
        root=root,
        is_train=is_train,
        transform=transform,
        target_transform=target_transform,
        download=download,
    )
    
    
def _get_femnist(root, split, transform, target_transform, download):
    is_train = split == "train"
    transform = transforms.Compose([transforms.ToTensor()])
    return define_femnist_folder(
        root=root,
        is_train=is_train,
        transform=transform,
        target_transform=target_transform,
        download=download,
    )



def get_dataset(
    data_name,
    datasets_path,
    split="train",
    transform=None,
    target_transform=None,
    download=True,
):
    root = os.path.join(datasets_path, data_name)

    
    if data_name == "femnist": # not used
        return _get_femnist(root, split, transform, target_transform, download)
    elif data_name == "mnist":
        return _get_mnist(root, split, transform, target_transform, download)
    elif data_name == "emnist":
        return _get_emnist(root, split, transform, target_transform, download)