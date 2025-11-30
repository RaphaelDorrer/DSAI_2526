import torch
import torch.nn as nn
import pandas as pd

# same as before: build an ANN (similar to self-written)

# 1 read from file
# 2 prepare data
# 3 prepare model
# 4 training


# 1 read from file
df = pd.read_csv('mnist_train.csv', header=None)
print(df.describe())

# 2 prepare data
# get the solutions
y = df.iloc[:,0] # iloc vs loc? All rows, only first column; Lösung
print(type(y))
print(y)

# get the single images
x = df.iloc[:1,] # all lines, per line: all without first column
print(type(x))
print(x.info())

print('#'*40)
print('Implement in PyTorch')

'''
Implement a derived class from Dataset (torch)
IN CTOR:
+ value x as 60000:784 (all images from file, without solution)
+ value y as 60000:1 (all solutions)
'''

from torch.utils.data import Dataset, DataLoader
class MnistDataSet(Dataset):
    def __init__(self, file_path):
        df = pd.read_csv(file_path, header=None) # erste rausschmeißen
        self.y = df.iloc[:,0]
        X = df.iloc[:,1:]
        self.X = torch.Tensor(X.to_numpy()) # convert to a Tensor
        self.X /= 255.0 # Normalization to 0..1

    def __get_item(self, item):
        return self.X[item], self.y[item]

    def __len__(self):
        return self.X.size()[0]

mnist_data = MnistDataSet('mnist_train.csv')
print(len(mnist_data))

print(mnist_data.y[0]) # one Value

mnist_distribution = mnist_data.y.value_counts()
print(mnist_distribution.sort_index())


input_size = 784
hidden_size = [128,64]
output_size = 10

model = nn.Sequential(
    nn.Linear(input_size,hidden_size[0]),
    nn.ReLU(),
    nn.Linear(hidden_size[0], hidden_size[1]),
    nn.ReLU(),
    nn.Linear(hidden_size[1], output_size)
)
print(model)
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

data_loader = DataLoader(mnist_data, batch_size=10,shuffle=True)

model.train()

for image, target in data_loader:
    optimizer.zero_grad()

    output = model(image)

    loss = loss_function(output, target)

    loss.backward()

    optimizer.step()

# save the parameter of the model
import datetime
torch.save(model.state_dict, f'{datetime.datetime.now().strftime("%y%m%d")}_model.pt')

mnist_data = MnistDataSet('mnist_test.csv')
data_loader = DataLoader(mnist_data, batch_size=10,shuffle=True)

model.eval()

for image, target in data_loader:
    output = model(image)
    loss = loss_function(output, target)

    # your turn: find out how good the model works
    # with time measurement
