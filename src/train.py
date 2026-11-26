#Train HARNet and keep the epoch with the lowest validation loss
#Saves: the best model, the training history, the training curves and Table 2

import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from prepare import prepare_data
from model import HARNet, count_parameters

#Training settings (fixed by the assignment)
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 30
CLIP_NORM = 1.0


def evaluate(model, X, y, device):
    #Mean loss and accuracy over a whole set, without training
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for start in range(0, len(X), 256):
            xb = X[start:start + 256].to(device)
            yb = y[start:start + 256].to(device)
            logits, alpha = model(xb)
            total_loss = total_loss + F.cross_entropy(logits, yb, reduction="sum").item()
            correct = correct + (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / len(X), correct / len(X)


def train_one_epoch(model, optimizer, X, y, device):
    model.train()

    #New random order of the training windows every epoch
    order = torch.randperm(len(X))
    total_loss = 0.0

    for start in range(0, len(X), BATCH_SIZE):
        batch_index = order[start:start + BATCH_SIZE]
        xb = X[batch_index].to(device)
        yb = y[batch_index].to(device)

        logits, alpha = model(xb)
        loss = F.cross_entropy(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        #Clip gradients between backward() and step()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        optimizer.step()

        total_loss = total_loss + loss.item() * len(yb)

    return total_loss / len(X)


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["epoch"], history["train_loss"], label="training loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["val_accuracy"], color="green")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Validation accuracy")

    fig.tight_layout()
    fig.savefig("results/figures/training_curves.png", dpi=130)
    print("Saved results/figures/training_curves.png")


def main():
    #We train on the CPU (no GPU on this laptop)
    device = torch.device("cpu")
    hardware = "CPU: Intel Core i5-6300U @ 2.40 GHz, 8 GB RAM (no GPU)"
    print("Training on", hardware)

    data = prepare_data()
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    torch.manual_seed(0)
    model = HARNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    #Loss before any training should be close to log(6) = 1.79
    initial_loss, initial_acc = evaluate(model, X_train, y_train, device)
    print("Initial training loss:", round(initial_loss, 4), "(log 6 = 1.7918)")
    print()

    rows = []
    best_val_loss = float("inf")
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(model, optimizer, X_train, y_train, device)
        val_loss, val_acc = evaluate(model, X_val, y_val, device)

        rows.append({"epoch": epoch, "train_loss": train_loss,
                     "val_loss": val_loss, "val_accuracy": val_acc})

        #Keep the parameters from the epoch with the lowest validation loss
        saved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), "results/best_model.pt")
            saved = "  <- best so far, saved"

        print("Epoch", epoch, "/", EPOCHS,
              "| train loss", round(train_loss, 4),
              "| val loss", round(val_loss, 4),
              "| val acc", round(val_acc, 4),
              "|", round(time.time() - epoch_start, 1), "s", saved)

    training_minutes = (time.time() - start_time) / 60
    print()
    print("Training took", round(training_minutes, 1), "minutes")
    print("Best epoch:", best_epoch, "with validation loss", round(best_val_loss, 4))

    #Training history
    history = pd.DataFrame(rows)
    history.to_csv("results/tables/training_history.csv", index=False)
    plot_history(history)

    #Table 2 - network and training
    best_row = history[history["epoch"] == best_epoch].iloc[0]
    table2 = pd.DataFrame({
        "item": [
            "Trainable parameters",
            "Initial loss (before training)",
            "Best epoch (lowest validation loss)",
            "Training loss at best epoch",
            "Validation loss at best epoch",
            "Validation accuracy at best epoch",
            "Training time (minutes)",
            "Hardware",
        ],
        "value": [
            count_parameters(model),
            round(initial_loss, 4),
            best_epoch,
            round(best_row["train_loss"], 4),
            round(best_row["val_loss"], 4),
            round(best_row["val_accuracy"], 4),
            round(training_minutes, 1),
            hardware,
        ],
    })
    table2.to_csv("results/tables/table2_training.csv", index=False)
    print("Saved results/tables/table2_training.csv")
    print("Saved best model to results/best_model.pt")


if __name__ == "__main__":
    main()
