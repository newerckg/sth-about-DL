from torchvision.datasets import FashionMNIST
import numpy as np
from torchvision import transforms
import torch.utils.data as data
import matplotlib.pyplot as plt
from practice import LeNet

def train_val_data_process():
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=224), transforms.ToTensor()]),
                              download=True)
    tran_data, val_data = data.random_split(train_data, [round(0.8*len(train_data)),round(0.2*len(train_data))])

    train_dataloader = data.DataLoader(tran_data,
                                       batch_size=128,
                                       shuffle=True,
                                       num_workers=0)
    val_dataloader = data.DataLoader(tran_data,
                                       batch_size=128,
                                       shuffle=True,
                                       num_workers=0)

    return train_dataloader, val_dataloader

train_dataloader, val_dataloader = train_val_data_process()