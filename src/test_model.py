#Test the saved model once on the test windows
#Then looks at the attention weights
#Saves: test accuracy, confusion matrix, Table 3, confusion matrix heat-map and attention plots

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from prepare import prepare_data
from model import HARNet
from metrics import accuracy, confusion_matrix, per_class_accuracy

SHORT_NAMES = ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]


def predict(model, X):
    #Predicted class and attention weights for every window
    model.eval()
    all_preds = []
    all_alphas = []
    with torch.no_grad():
        for start in range(0, len(X), 256):
            logits, alpha = model(X[start:start + 256])
            all_preds.append(logits.argmax(dim=1))
            all_alphas.append(alpha)
    preds = torch.cat(all_preds).numpy()
    alphas = torch.cat(all_alphas).numpy()
    return preds, alphas


def plot_confusion_matrix(C, names):
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(C, cmap="Blues")
    fig.colorbar(image)

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted activity")
    ax.set_ylabel("true activity")
    ax.set_title("Test confusion matrix")

    #Write the count in every cell (white text on dark cells)
    for j in range(6):
        for k in range(6):
            if C[j, k] > C.max() / 2:
                color = "white"
            else:
                color = "black"
            ax.text(k, j, C[j, k], ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig("results/figures/confusion_matrix.png", dpi=130)
    print("Saved results/figures/confusion_matrix.png")


def plot_attention_examples(raw_X, y_test, preds, alphas, names):
    #One correctly classified window per activity:
    #body acceleration on top, attention weights underneath on the same time axis
    t = np.arange(128) / 50
    fig, axes = plt.subplots(2, 6, figsize=(22, 6), sharex=True)

    for k in range(6):
        #First test window of this activity that the model got right
        correct_windows = np.flatnonzero((y_test == k) & (preds == k))
        i = correct_windows[0]

        axes[0, k].plot(t, raw_X[i, :, 0], label="body_acc_x")
        axes[0, k].plot(t, raw_X[i, :, 1], label="body_acc_y")
        axes[0, k].plot(t, raw_X[i, :, 2], label="body_acc_z")
        axes[0, k].set_title(names[k], fontsize=10)

        axes[1, k].plot(t, alphas[i], color="red")
        axes[1, k].axhline(1 / 128, color="gray", linestyle="--", linewidth=1)
        axes[1, k].set_xlabel("time (s)")

    axes[0, 0].set_ylabel("body acc (g)")
    axes[1, 0].set_ylabel("attention weight")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Attention over one test window per activity (dashed line = flat attention 1/128)")
    fig.tight_layout()
    fig.savefig("results/figures/attention_examples.png", dpi=130)
    print("Saved results/figures/attention_examples.png")


def plot_average_attention(y_test, alphas, names):
    #Average attention curve of every activity on one figure
    t = np.arange(128) / 50
    fig, ax = plt.subplots(figsize=(10, 5))

    for k in range(6):
        mean_alpha = alphas[y_test == k].mean(axis=0)
        ax.plot(t, mean_alpha, label=names[k])

    ax.axhline(1 / 128, color="gray", linestyle="--", linewidth=1, label="flat (1/128)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("average attention weight")
    ax.set_title("Average attention per activity (all test windows)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/figures/average_attention.png", dpi=130)
    print("Saved results/figures/average_attention.png")


def main():
    data = prepare_data()
    X_test = data["X_test"]
    y_test = data["y_test"].numpy()
    names = data["activity_names"]

    #Load the parameters from the best epoch
    model = HARNet()
    model.load_state_dict(torch.load("results/best_model.pt"))

    preds, alphas = predict(model, X_test)

    #Metrics
    test_acc = accuracy(y_test, preds)
    C = confusion_matrix(y_test, preds)
    class_acc = per_class_accuracy(C)

    print("Test accuracy:", round(test_acc, 4))
    print()

    C_table = pd.DataFrame(C, index=names, columns=names)
    print("Confusion matrix (rows = true, columns = predicted)")
    print(C_table.to_string())
    print()

    print("Per-class accuracy")
    for k in range(6):
        print("  ", names[k], round(class_acc[k], 4))
    print()

    #Checks: all 2947 windows counted, each row adds up to that activity's test count
    print("Confusion matrix total:", C.sum(), "(expected 2947)")
    print("Row sums:", C.sum(axis=1).tolist(), "(expected [496, 471, 420, 491, 532, 537])")
    print()

    #Save tables and figure
    C_table.to_csv("results/tables/confusion_matrix.csv")

    test_acc_table = pd.DataFrame({"item": ["Test accuracy"], "value": [round(test_acc, 4)]})
    test_acc_table.to_csv("results/tables/test_accuracy.csv", index=False)

    plot_confusion_matrix(C, names)
    print()

    #Attention: how peaked is it? Mean of the largest weight in each window
    #(flat attention would give 1/128 = 0.0078)
    max_alpha = alphas.max(axis=1)
    mean_max_alpha = []
    for k in range(6):
        mean_max_alpha.append(float(max_alpha[y_test == k].mean()))
    mean_max_alpha = np.array(mean_max_alpha)

    print("Mean of max attention weight per activity (flat = 0.0078)")
    for k in range(6):
        print("  ", names[k], round(mean_max_alpha[k], 4))
    print()

    #Table 3: per-class accuracy and mean of max attention
    table3 = pd.DataFrame([class_acc.round(4), mean_max_alpha.round(4)],
                          columns=SHORT_NAMES,
                          index=["Per-class accuracy", "Mean of max alpha"])
    table3.to_csv("results/tables/table3_test_results.csv")
    print("Saved tables to results/tables")

    #Attention plots use the raw (unscaled) signals so the axis is in g
    raw_X = data["raw"]["test"]["X"]
    plot_attention_examples(raw_X, y_test, preds, alphas, names)
    plot_average_attention(y_test, alphas, names)


if __name__ == "__main__":
    main()
