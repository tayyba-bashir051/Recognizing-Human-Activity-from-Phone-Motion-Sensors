#Recurrent layers written by hand: RNNCell, LSTMCell, LSTM, BiLSTM and Attention
#Shapes: B = batch size, T = time steps (128), D = input size (9), H = hidden size (64)

import math
import torch
import torch.nn as nn


def uniform_parameter(shape, hidden_size):
    #Random values in [-1/sqrt(H), 1/sqrt(H)], wrapped as a trainable parameter
    bound = 1 / math.sqrt(hidden_size)
    values = torch.empty(shape).uniform_(-bound, bound)
    return nn.Parameter(values)


class RNNCell(nn.Module):
    #Plain RNN cell: h_t = tanh(W x_t + U h_(t-1) + b)

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = uniform_parameter((hidden_size, input_size), hidden_size)
        self.U = uniform_parameter((hidden_size, hidden_size), hidden_size)
        self.b = uniform_parameter((hidden_size,), hidden_size)

    def forward(self, x, h):
        #x: (B, D), h: (B, H)
        #Each row is one window, so W x becomes x @ W.T
        h_new = torch.tanh(x @ self.W.T + h @ self.U.T + self.b)
        return h_new


class LSTMCell(nn.Module):
    #LSTM cell with all four gates stacked in one matrix,
    #in the order: input, forget, cell candidate, output

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = uniform_parameter((4 * hidden_size, input_size), hidden_size)
        self.U = uniform_parameter((4 * hidden_size, hidden_size), hidden_size)
        self.b = uniform_parameter((4 * hidden_size,), hidden_size)

    def forward(self, x, h, c):
        #x: (B, D), h: (B, H), c: (B, H)
        H = self.hidden_size

        #All four gates in one go: (B, 4H)
        gates = x @ self.W.T + h @ self.U.T + self.b

        #Split into four pieces of size H
        i = torch.sigmoid(gates[:, 0:H])          # input gate
        f = torch.sigmoid(gates[:, H:2 * H])      # forget gate
        g = torch.tanh(gates[:, 2 * H:3 * H])     # cell candidate
        o = torch.sigmoid(gates[:, 3 * H:4 * H])  # output gate

        #Keep part of the old memory, add part of the new candidate
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class LSTM(nn.Module):
    #Runs an LSTMCell over every time step and returns all hidden states

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = LSTMCell(input_size, hidden_size)

    def forward(self, x):
        #x: (B, T, D)
        batch_size = x.shape[0]
        num_steps = x.shape[1]

        #Start from zero memory
        h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        c = torch.zeros(batch_size, self.hidden_size, device=x.device)

        outputs = []
        for t in range(num_steps):
            h, c = self.cell(x[:, t, :], h, c)
            outputs.append(h)

        #List of T tensors (B, H) -> one tensor (B, T, H)
        return torch.stack(outputs, dim=1)


class BiLSTM(nn.Module):
    #Two LSTMs with separate weights: one reads forwards, one reads backwards

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.forward_lstm = LSTM(input_size, hidden_size)
        self.backward_lstm = LSTM(input_size, hidden_size)

    def forward(self, x):
        #x: (B, T, D)
        h_forward = self.forward_lstm(x)

        #Read the window reversed in time (x_128 ... x_1)
        x_reversed = torch.flip(x, dims=[1])
        h_backward = self.backward_lstm(x_reversed)

        #Flip the outputs back so position t lines up with x_t
        h_backward = torch.flip(h_backward, dims=[1])

        #Join both directions at every time step: (B, T, 2H)
        return torch.cat([h_forward, h_backward], dim=2)


class Attention(nn.Module):
    #Gives each time step a weight, then takes the weighted average of the hidden states
    #e_t = v . tanh(Wa h_t + ba),  alpha = softmax(e),  context = sum of alpha_t * h_t

    def __init__(self, input_size, attention_size, hidden_size):
        super().__init__()
        self.Wa = uniform_parameter((attention_size, input_size), hidden_size)
        self.ba = uniform_parameter((attention_size,), hidden_size)
        self.v = uniform_parameter((attention_size,), hidden_size)

    def forward(self, h):
        #h: (B, T, 2H)
        #One score per time step: (B, T, 64) @ (64,) -> (B, T)
        scores = torch.tanh(h @ self.Wa.T + self.ba) @ self.v

        #Turn the scores into weights that are positive and add up to 1 over time
        alpha = torch.softmax(scores, dim=1)

        #Weighted average over time: (B, T, 1) * (B, T, 2H) summed over T -> (B, 2H)
        context = (alpha.unsqueeze(2) * h).sum(dim=1)
        return context, alpha
