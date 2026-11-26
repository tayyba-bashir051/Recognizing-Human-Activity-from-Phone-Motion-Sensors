#Full network: BiLSTM -> Attention -> Linear
#Running this file prints the parameter count and checks the output shapes

import torch
import torch.nn as nn
from layers import BiLSTM, Attention, LSTM

INPUT_SIZE = 9       #sensor channels
HIDDEN_SIZE = 64     #LSTM hidden size per direction
ATTENTION_SIZE = 64  #size of the attention layer
NUM_CLASSES = 6      #activities


class HARNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.bilstm = BiLSTM(INPUT_SIZE, HIDDEN_SIZE)
        self.attention = Attention(2 * HIDDEN_SIZE, ATTENTION_SIZE, HIDDEN_SIZE)
        self.classifier = nn.Linear(2 * HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        #x: (B, 128, 9)
        h = self.bilstm(x)                     # (B, 128, 128)
        context, alpha = self.attention(h)     # (B, 128) and (B, 128)
        logits = self.classifier(context)      # (B, 6)
        return logits, alpha


def count_parameters(model):
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total = total + p.numel()
    return total


def main():
    torch.manual_seed(0)
    model = HARNet()

    #Parameter count by hand
    D = INPUT_SIZE
    H = HIDDEN_SIZE
    A = ATTENTION_SIZE
    C = NUM_CLASSES

    one_lstm = 4 * H * D + 4 * H * H + 4 * H
    attention = A * 2 * H + A + A
    linear = 2 * H * C + C
    by_hand = 2 * one_lstm + attention + linear

    print("Parameter count by hand")
    print("  One LSTM:  W (4H x D) + U (4H x H) + b (4H)")
    print("           =", 4 * H * D, "+", 4 * H * H, "+", 4 * H, "=", one_lstm)
    print("  BiLSTM:    2 x", one_lstm, "=", 2 * one_lstm)
    print("  Attention: Wa (64 x 2H) + ba (64) + v (64)")
    print("           =", A * 2 * H, "+", A, "+", A, "=", attention)
    print("  Linear:    weights (2H x 6) + bias (6)")
    print("           =", 2 * H * C, "+", C, "=", linear)
    print("  Total:    ", 2 * one_lstm, "+", attention, "+", linear, "=", by_hand)
    print()
    print("Trainable parameters counted by PyTorch:", count_parameters(model))
    print("Matches 46,982?", count_parameters(model) == 46982)
    print()

    #Shape checks on a small random batch
    batch_size = 4
    x = torch.randn(batch_size, 128, INPUT_SIZE)

    lstm_out = LSTM(INPUT_SIZE, HIDDEN_SIZE)(x)
    bilstm_out = model.bilstm(x)
    logits, alpha = model(x)

    print("Shape checks (batch of", batch_size, "windows)")
    print("  LSTM output:     ", tuple(lstm_out.shape), "expected (4, 128, 64)")
    print("  BiLSTM output:   ", tuple(bilstm_out.shape), "expected (4, 128, 128)")
    print("  logits:          ", tuple(logits.shape), "expected (4, 6)")
    print("  attention alpha: ", tuple(alpha.shape), "expected (4, 128)")
    print()

    #Attention weights should be positive and add up to 1 for every window
    print("Attention checks")
    print("  all weights positive:", bool((alpha > 0).all()))
    print("  sum of weights per window:", alpha.sum(dim=1).tolist())


if __name__ == "__main__":
    main()
