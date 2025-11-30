import matplotlib.pyplot as mp
import numpy as np
import scipy.special as scipy
from timeit import default_timer as timer


class NeuronalNet:
    def __init__(self, input_nodes: int, hidden_nodes: int, output_nodes: int, learning_rate: float):
        '''
        parameters:
        self.i_nodes: Number of input nodes
        self.h_nodes: Number of hidden nodes
        self.o_nodes: Number of output nodes
        self.learning_rate: Learning rate (float)

        create the weight-matrices
        init the matrices
        '''

        self.i_nodes = input_nodes
        self.h_nodes = hidden_nodes
        self.o_nodes = output_nodes
        self.learning_rate = learning_rate

        # create the matrices                      height         width
        self.w_input_hidden = np.random.rand(self.h_nodes, self.i_nodes) - 0.5
        self.w_hidden_output = np.random.rand(self.o_nodes, self.h_nodes) - 0.5

        # output dimensions of the weight matrices
        print(self.w_input_hidden.shape)
        print(self.w_hidden_output.shape)

        self.activation_function = lambda x: scipy.expit(x)  # sigmoid
        pass

    def train(self, input_list, target_list):
        # reconstruction to 2-dimensional arrays
        inputs = np.array(input_list, ndmin=2).T
        targets = np.array(target_list, ndmin=2).T  # array size 10

        hidden_inputs = np.dot(self.w_input_hidden, inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs = np.dot(self.w_hidden_output, hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        # start back propagation
        output_errors = targets - final_outputs
        hidden_errors = np.dot(self.w_hidden_output.T, output_errors)

        self.w_hidden_output += self.learning_rate * np.dot(output_errors * final_outputs * (1 - final_outputs),
                                                            np.transpose(hidden_outputs))
        self.w_input_hidden += self.learning_rate * np.dot(hidden_errors * hidden_outputs * (1 - hidden_outputs),
                                                           np.transpose(inputs))

        pass

    def query(self, input_field):
        '''
        What are the steps in query?

        1. I * W_IH -> X_H
        2. O_H = sigmoid(X_H)
        3. O_H * W_HO -> X_O
        4. O = sigmoid(X_O)
        '''

        # change array to vector?
        inputs = np.array(input_field, ndmin=2).T
        # hidden_inputs means X_H
        hidden_inputs = np.dot(self.w_input_hidden, inputs)  # scalar product -> multiplication of two matrices
        # hidden_outputs means O_H
        hidden_outputs = self.activation_function(hidden_inputs)

        # your turn: final
        final_inputs = np.dot(self.w_hidden_output, hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        return final_outputs


if __name__ == "__main__":
    # 784 = 28x28 pixel image
    # 1000 = nodes in hidden layer
    # 10 -> 10 digits tp find
    net = NeuronalNet(784, 10000, 10, 0.9)
    # HN: 1.000 -> 23s
    #     10.000 ->

    test_file = open('mnist_test.csv')
    test_data = test_file.readlines()
    test_file.close()

    # matrix = np.matrix(net.w_hidden_output)
    # with open('w_hidden_output.txt', "r+") as f:
    #    for line in matrix:
    #        np.savetxt(f, line, fmt="%.2f")

    training_file = open('mnist_train.csv')
    training_data = training_file.readlines()
    training_file.close()

    '''
    score_card = []
    for record in training_data:
        values = record.split(',')
        expected_result = int(values[0])
        inputs = (np.asarray(values[1:], dtype=float) / 255 * 0.99) + 0.01
        result = net.query(inputs)

        calc_digit = np.argmax(result)

        if expected_result == calc_digit:
            score_card.append(1)
        else:
            score_card.append(0)

    score_card_field = np.array(score_card)
    print(f'Performance is {score_card_field.sum() / score_card_field.size}')
    '''

    # print(f'{len(test_data[0])}')
    # print(f'{type(test_data[0])}')

    # change the index here for different pictures
    values = test_data[0].split(',')

    # print(f'{values}')
    # print(f'{len(values)}')
    # print(f'{type(values)})')

    # first value is always the solution
    demo_data = np.array(values[1:], dtype=float).reshape((28, 28))

    mp.imshow(demo_data, cmap='Greys', interpolation=None)
    # mp.show()

    start = timer()

    for i in training_data:
        training_value = i.split(',')

        # change all values from 0-255 to 0.0-1.0
        input_data = (np.asarray(training_value[1:], dtype=float) / 255.0 * 0.99) + 0.01
        targets = np.zeros(10, dtype=float) + 0.01
        targets[int(training_value[0])] = 0.99

        net.train(input_data, targets)

    end = timer()
    print(f"Time spent training: {end - start}s")

    # test if training works
    print("--- Querying 7 ---")
    values = test_data[0].split(',')
    input_data = (np.asarray(values[1:], dtype=float) / 255.0 * 0.99) + 0.01
    results = net.query(input_data)
    print(results)
    print(f'Result: {np.argmax(results)}')

    print("--- Querying 2 ---")
    values = test_data[1].split(',')
    input_data = (np.asarray(values[1:], dtype=float) / 255.0 * 0.99) + 0.01
    results = net.query(input_data)
    print(results)
    print(f'Result: {np.argmax(results)}')

    print("--- Querying 1 ---")
    values = test_data[2].split(',')
    input_data = (np.asarray(values[1:], dtype=float) / 255.0 * 0.99) + 0.01
    results = net.query(input_data)
    print(results)
    print(f'Result: {np.argmax(results)}')

    print("--- Querying 0 ---")
    values = test_data[3].split(',')
    input_data = (np.asarray(values[1:], dtype=float) / 255.0 * 0.99) + 0.01
    results = net.query(input_data)
    print(results)
    print(f'Result: {np.argmax(results)}')

    pass