#Web app: pick a test window or upload a CSV, and see what the trained network predicts
#Run from the repository root with:  streamlit run app/app.py

import sys
sys.path.append("src")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from load_data import CHANNELS
from prepare import prepare_data
from model import HARNet

ICONS = {
    "WALKING": "🚶",
    "WALKING_UPSTAIRS": "🚶⬆️",
    "WALKING_DOWNSTAIRS": "🚶⬇️",
    "SITTING": "🪑",
    "STANDING": "🧍",
    "LAYING": "🛌",
}


@st.cache_resource
def load_model_and_data():
    #Runs only once; Streamlit keeps the result for every later click
    data = prepare_data()
    model = HARNet()
    model.load_state_dict(torch.load("results/best_model.pt"))
    model.eval()
    return model, data


def plot_signals_and_attention(raw_window, alpha):
    #Three signal groups on top, attention at the bottom, all on the same time axis
    t = np.arange(128) / 50
    peak_time = t[int(alpha.argmax())]
    fig, axes = plt.subplots(4, 1, figsize=(9, 6), sharex=True)

    groups = [("body acc", 0), ("gyro", 3), ("total acc", 6)]
    for row in range(3):
        first = groups[row][1]
        for c in range(first, first + 3):
            axes[row].plot(t, raw_window[:, c], linewidth=1, label=CHANNELS[c][-1])
        axes[row].set_ylabel(groups[row][0])
    axes[0].legend(fontsize=7, loc="upper right", ncol=3)

    axes[3].fill_between(t, alpha, color="red", alpha=0.3)
    axes[3].plot(t, alpha, color="red")
    axes[3].set_ylabel("attention")
    axes[3].set_xlabel("time (s)")

    #Dotted line where the network looked the most
    for row in range(4):
        axes[row].axvline(peak_time, color="red", linestyle=":", linewidth=1.5)

    fig.tight_layout()
    return fig


def plot_probabilities(probs, names):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    colors = ["lightgray"] * 6
    colors[int(probs.argmax())] = "tab:blue"
    ax.barh(names, probs, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    ax.set_xticks([])
    for k in range(6):
        ax.text(probs[k] + 0.02, k, str(round(probs[k] * 100, 1)) + "%", va="center", fontsize=9)
    for side in ["top", "right", "bottom"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def explain_attention(alpha):
    #One short sentence about where the network looked
    peak_time = round(int(alpha.argmax()) / 50, 2)
    if alpha.max() > 0.05:
        return "👀 Looked mostly at one moment (" + str(peak_time) + " s), probably a step."
    else:
        return "👀 Looked evenly at the whole window: the posture is the same at every moment."


st.set_page_config(page_title="Human Activity Recognition", page_icon="🏃", layout="wide")

model, data = load_model_and_data()
names = data["activity_names"]
raw_test = data["raw"]["test"]

#Sidebar: choose the input window
st.sidebar.title("🏃 Choose a window")
source = st.sidebar.radio("Input", ["Pick a test window", "Random test window", "Upload a CSV file"])

raw_window = None
true_activity = None

if source == "Pick a test window":
    activity = st.sidebar.selectbox("True activity", names)
    windows_of_activity = np.flatnonzero(raw_test["y"] == names.index(activity) + 1)
    number = st.sidebar.slider("Example number", 1, len(windows_of_activity), 1)
    index = windows_of_activity[number - 1]

elif source == "Random test window":
    #Keep the same random window until the button is pressed again
    pressed = st.sidebar.button("🎲 Pick another one")
    if pressed or "random_index" not in st.session_state:
        st.session_state["random_index"] = np.random.randint(len(raw_test["y"]))
    index = st.session_state["random_index"]

else:
    uploaded = st.sidebar.file_uploader("CSV: 128 rows, 9 columns with a header", type="csv")
    st.sidebar.caption("Columns in the UCI order, raw values. Example: app/sample_window.csv")
    if uploaded is not None:
        table = pd.read_csv(uploaded)
        if table.shape == (128, 9):
            raw_window = table.to_numpy(dtype=np.float32)
        else:
            st.sidebar.error("Expected 128 rows and 9 columns, got "
                             + str(table.shape[0]) + " rows and " + str(table.shape[1]) + " columns.")

if source != "Upload a CSV file":
    raw_window = raw_test["X"][index]
    true_activity = names[raw_test["y"][index] - 1]

test_accuracy = pd.read_csv("results/tables/test_accuracy.csv")["value"][0]
st.sidebar.divider()
st.sidebar.caption("BiLSTM + attention written by hand in PyTorch. Test accuracy "
                   + str(round(test_accuracy * 100, 2)) + "% on 9 unseen volunteers.")

#Main page
st.title("🏃 What is this person doing?")
st.caption("2.56 seconds of phone motion (9 sensor signals) → bidirectional LSTM with attention → one of 6 activities")

if raw_window is None:
    st.info("Upload a CSV file in the sidebar to get a prediction.")
    st.stop()

#Standardise with the training mean and std, exactly like in training
window = (raw_window - data["mean"]) / data["std"]
x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)   # (1, 128, 9)

with torch.no_grad():
    logits, alpha = model(x)
probs = torch.softmax(logits, dim=1)[0].numpy()
alpha = alpha[0].numpy()
predicted = names[int(probs.argmax())]

#Top row: prediction, confidence and whether it was right
col1, col2, col3 = st.columns(3)
col1.metric("Prediction", ICONS[predicted] + " " + predicted)
col2.metric("Confidence", str(round(float(probs.max()) * 100, 1)) + "%")
if true_activity is None:
    col3.metric("True activity", "unknown")
elif predicted == true_activity:
    col3.metric("True activity", "✅ " + true_activity)
else:
    col3.metric("True activity", "❌ " + true_activity)

#Bottom row: signals with attention, and the probabilities
left, right = st.columns([3, 2])
with left:
    st.pyplot(plot_signals_and_attention(raw_window, alpha))
with right:
    st.markdown("**Probability of each activity**")
    st.pyplot(plot_probabilities(probs, names))
    st.info(explain_attention(alpha))
