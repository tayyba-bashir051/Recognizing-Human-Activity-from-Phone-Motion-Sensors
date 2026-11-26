# Recognizing Human Activity from Phone Motion Sensors

A recurrent neural network that reads **2.56 seconds of smartphone motion signals** and recognises what the person is doing: walking, walking upstairs, walking downstairs, sitting, standing or laying.

Every recurrent layer is **written by hand in PyTorch** from its equations: an RNN cell, an LSTM cell, a bidirectional LSTM and an attention layer. No `nn.LSTM`, `nn.RNN` or scikit-learn.

> **The question:** when the network decides what someone is doing, which moments of the window does it pay attention to, and which activities can it not tell apart?

![App screenshot](results/figures/app_screenshot.png)

## Links

| | 📝 Medium blog | 💼 LinkedIn post |
|---|---|---|
| **Tayyba Bashir** | [Read the blog](https://medium.com/@Tayyba_Bashir/what-does-a-neural-network-look-at-when-you-walk-e737773752e2) | [See the post](https://lnkd.in/p/dVqZKkhC) |
| **Moomal Eman** | [Read the blog](https://medium.com/@moomaleman41/where-does-an-lstm-look-teaching-a-network-to-recognise-what-you-are-doing-from-your-phone-38e350c5f79e?sharedUserId=moomaleman41) | [See the post](https://www.linkedin.com/feed/update/urn:li:activity:7531757641715597312/) |

## Results at a glance

| | |
|---|---|
| **Test accuracy** | **91.25%** on 2,947 windows from 9 volunteers the model never saw |
| Trainable parameters | 46,982 |
| Best epoch (lowest validation loss) | 8 of 30 |
| Hardest pair | Sitting ↔ Standing (72% of all errors) |
| Easiest activity | Laying (537 / 537 correct) |
| Training time | 16.5 minutes on a laptop CPU (Intel Core i5-6300U, no GPU) |

| | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|
| Per-class accuracy | 0.891 | 0.985 | 0.974 | 0.815 | 0.821 | 1.000 |
| Mean of max attention | 0.301 | 0.255 | 0.267 | 0.012 | 0.014 | 0.011 |

**Main findings**
- For **moving** activities the attention is sharp: the network looks almost only at one or two moments, the steps. For **still** activities it spreads its attention evenly over the whole window, because the posture is the same at every moment.
- **Sitting and standing** are hard to tell apart from a phone on the waist: in both, the body is still and the hips are upright.
- **Laying** is easy because gravity points along a different axis of the phone when the person lies down.

The full report, with all figures, tables and answers to the analysis questions, is in **[results/analysis.md](results/analysis.md)**.

## Dataset

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (UCI Machine Learning Repository, CC BY 4.0). 30 volunteers wore a Samsung Galaxy S II on the waist. The signals were recorded at 50 Hz and cut into windows of 128 samples (2.56 s).

We use the **9 raw signals** (body acceleration, gyroscope and total acceleration, each in x, y and z), not the 561 hand-made features.

| | Train | Validation | Test |
|---|---|---|---|
| Windows | 5,891 | 1,461 | 2,947 |
| Volunteers | 17 | 4 (volunteers 3, 15, 25, 30) | 9 |

The validation set is split **by person**, so no volunteer appears in more than one set.

## The network

```
input (128 time steps × 9 signals)
  → bidirectional LSTM (64 + 64 hidden units)   → (128 × 128)
  → attention over time                          → (128)   + attention weights α (128)
  → linear layer                                 → 6 activity scores
```

Training: cross-entropy loss, Adam (learning rate 0.001), batch size 64, 30 epochs, gradient clipping at norm 1.0. The parameters from the epoch with the lowest validation loss are kept.

## How to run

### 1. Install the libraries
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
1. Download the zip from the [UCI page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Do **not** use the Kaggle copy: it does not contain the raw signals.
2. Unzip it into `data/`. It contains `UCI HAR Dataset.zip`; unzip that one into `data/` too.

### 3. Run everything (from the repository root)
```bash
python src/load_data.py      # check that the data loads
python src/prepare.py        # prepare the data, save the data tables
python src/plot_windows.py   # figure: one example window per activity
python src/model.py          # parameter count and shape checks
python src/train.py          # train the network (about 15-20 min on a CPU)
python src/test_model.py     # test once, confusion matrix and attention plots
```
A trained model is already included (`results/best_model.pt`), so you can skip `train.py` and go straight to `test_model.py` or the app.

### 4. Start the web app
```bash
streamlit run app/app.py
```
Then open http://localhost:8501. Pick a test window, get a random one, or upload a CSV (128 rows × 9 columns, example in `app/sample_window.csv`). The app shows the signals, the predicted activity with the probabilities of all six, and the attention weights over time.

## Project structure

```
data/                  the unzipped dataset (not committed)
src/load_data.py       the given loader
src/plot_windows.py    the given plotting helper
src/prepare.py         load, relabel, split by person, standardise, convert to tensors
src/layers.py          RNNCell, LSTMCell, LSTM, BiLSTM, Attention (written by hand)
src/model.py           HARNet: BiLSTM -> attention -> linear
src/train.py           training loop with gradient clipping, keeps the best epoch
src/metrics.py         accuracy, confusion matrix, per-class accuracy (written by hand)
src/test_model.py      test results and attention plots
results/analysis.md    full report and answers to the analysis questions
results/figures/       all figures
results/tables/        all tables (CSV)
results/best_model.pt  the trained model
app/app.py             Streamlit web app
```

## Technologies

Python, PyTorch, NumPy, pandas, Matplotlib, Streamlit

## Team Members

- Tayyba Bashir
- Moomal Eman
