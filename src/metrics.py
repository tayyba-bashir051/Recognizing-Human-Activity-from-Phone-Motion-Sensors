#Accuracy, confusion matrix and per-class accuracy, written by hand

import numpy as np


def accuracy(y_true, y_pred):
    #Share of windows where the prediction equals the true label
    correct = np.sum(y_true == y_pred)
    return correct / len(y_true)


def confusion_matrix(y_true, y_pred, num_classes=6):
    #C[j, k] = number of windows with true activity j predicted as k
    #Rows are true activities, columns are predictions
    C = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(len(y_true)):
        C[y_true[i], y_pred[i]] += 1
    return C


def per_class_accuracy(C):
    #For each activity: correct windows / all windows of that activity
    #(diagonal of C divided by the row sum)
    correct = np.diag(C)
    totals = C.sum(axis=1)
    return correct / totals
