import torch
import numpy as np
import pandas as pd

print(f'CUDA: {torch.cuda.is_available()}')
print(f'MPS: {torch.mps.is_available()}')

device = torch.device("mps")
# x = torch.rand(5, 3).to(device)

# 1. read from file
# 2. prepare data
# 3. prepare model
# 4. training

training_frame = pd.read_csv("mnist_test.csv", header=None) # because there is no header in the CSV
# print(training_frame.describe())

# iloc -> indexes, loc -> labels
y = training_frame.iloc[:,0] # all rows, only first column
# series -> 1 Dimensional Array
# print(type(y))
# print(y)

# get the single images
x = training_frame.iloc[:,1:] # all rows, all columns expect the first (solutions)
print(x.info())
