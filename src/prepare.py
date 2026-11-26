
#Load and prepare the HAR data
#Other files (train.py, test_model.py, the app) call prepare_data()
#Running this file directly prints the data checks and saves the data tables

import numpy as np
import pandas as pd
import torch
from load_data import load_raw, CHANNELS

#Validation volunteers (same for every group)
VAL_SUBJECTS = [3, 15, 25, 30]

#Windows per activity from the assignment table
EXPECTED_TRAIN_COUNTS = [1226, 1073, 986, 1286, 1374, 1407]
EXPECTED_TEST_COUNTS = [496, 471, 420, 491, 532, 537]


def prepare_data(data_dir="data"):
    raw = load_raw(data_dir)
    train = raw["train"]
    test = raw["test"]

    #Labels 1..6 -> 0..5
    train_labels = train["y"] - 1
    test_labels = test["y"] - 1

    #Validation split by person
    is_val = np.isin(train["subject"], VAL_SUBJECTS)
    is_train = ~is_val

    X_train = train["X"][is_train]
    y_train = train_labels[is_train]
    X_val = train["X"][is_val]
    y_val = train_labels[is_val]
    X_test = test["X"]
    y_test = test_labels

    #Standardise each channel with training mean and std only
    #(average over windows and time steps -> 9 numbers)
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1))

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    #Convert to tensors
    data = {
        "X_train": torch.tensor(X_train, dtype=torch.float32),
        "y_train": torch.tensor(y_train, dtype=torch.long),
        "X_val": torch.tensor(X_val, dtype=torch.float32),
        "y_val": torch.tensor(y_val, dtype=torch.long),
        "X_test": torch.tensor(X_test, dtype=torch.float32),
        "y_test": torch.tensor(y_test, dtype=torch.long),
        #extra info for the report, plots and app
        "subjects_train": train["subject"][is_train],
        "subjects_val": train["subject"][is_val],
        "subjects_test": test["subject"],
        "mean": mean,
        "std": std,
        "activity_names": raw["activity_names"],
        "raw": raw,
    }
    return data


def main():
    data = prepare_data()
    raw = data["raw"]
    names = data["activity_names"]

    #Shapes of the raw arrays
    print("Raw array shapes")
    for split in ["train", "test"]:
        for key in ["X", "y", "subject"]:
            print("  ", split, key, raw[split][key].shape)
    print()

    #Windows per activity, checked against the assignment table
    train_labels = raw["train"]["y"] - 1
    test_labels = raw["test"]["y"] - 1

    rows = []
    for k in range(6):
        n_train = int((train_labels == k).sum())
        n_test = int((test_labels == k).sum())
        matches = n_train == EXPECTED_TRAIN_COUNTS[k] and n_test == EXPECTED_TEST_COUNTS[k]
        rows.append({"label": k, "activity": names[k], "train_windows": n_train,
                     "test_windows": n_test, "matches_table": matches})
    counts = pd.DataFrame(rows)

    print("Windows per activity (labels now 0..5)")
    print(counts.to_string(index=False))
    print("Total: train", len(train_labels), ", test", len(test_labels))
    print()

    #Windows and volunteers in each set
    train_people = sorted(set(data["subjects_train"].tolist()))
    val_people = sorted(set(data["subjects_val"].tolist()))
    test_people = sorted(set(data["subjects_test"].tolist()))

    split_table = pd.DataFrame({
        "set": ["train", "validation", "test"],
        "windows": [len(data["y_train"]), len(data["y_val"]), len(data["y_test"])],
        "volunteers": [len(train_people), len(val_people), len(test_people)],
        "volunteer_ids": [train_people, val_people, test_people],
    })

    print("Split by person")
    print(split_table.to_string(index=False))

    #Nobody should appear in two sets
    overlap = (set(train_people) & set(val_people)) | (set(train_people) & set(test_people)) | (set(val_people) & set(test_people))
    if overlap:
        print("Volunteers in more than one set:", sorted(overlap))
    else:
        print("Volunteers in more than one set: none")
    print()

    #Mean and std of each channel (training only)
    stats = pd.DataFrame({
        "channel": CHANNELS,
        "mean": data["mean"],
        "std": data["std"],
    })
    stats = stats.round(5)

    print("Channel mean and std (training windows)")
    print(stats.to_string(index=False))

    #After standardising, training data should be about mean 0, std 1
    X_train = data["X_train"]
    print("After standardising: mean =", round(X_train.mean().item(), 4), ", std =", round(X_train.std().item(), 4))
    print()

    #Final tensors
    print("Tensors")
    for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        print("  ", key, tuple(data[key].shape), data[key].dtype)
    print()

    #Save tables
    counts.to_csv("results/tables/windows_per_activity.csv", index=False)
    split_table.to_csv("results/tables/table1_split.csv", index=False)
    stats.to_csv("results/tables/table1_channel_stats.csv", index=False)
    print("Saved tables to results/tables")


if __name__ == "__main__":
    main()
