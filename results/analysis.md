# Analysis

## Example windows (one per activity)

![Example windows](figures/example_windows.png)

The moving activities (walking, upstairs, downstairs) show large signals that repeat with every step: body acceleration swings up to about ±0.5 g and the gyroscope up to ±1–2 rad/s. The still activities (sitting, standing, laying) are almost flat. Their body acceleration stays mostly within a few hundredths of a g and the gyroscope within a few tenths of a rad/s, with no repeating pattern. Sitting, standing and laying look very similar in these signals, which hints that they will be harder to tell apart than the moving activities.

*Note: each panel has its own y-axis scale, so the still activities look wiggly even though their values are about 10 times smaller.*

## Data

All 6 activities have exactly the number of train and test windows given in the assignment (see `tables/windows_per_activity.csv`).

| | Train | Validation | Test |
|---|---|---|---|
| Windows | 5,891 | 1,461 | 2,947 |
| Volunteers | 17 | 4 (3, 15, 25, 30) | 9 |

No volunteer appears in more than one set.

Mean and standard deviation of each channel, computed on the training windows only and used to standardise all three sets:

| Channel | Mean | Std |
|---|---|---|
| body_acc_x | -0.00070 | 0.19890 |
| body_acc_y | -0.00027 | 0.12258 |
| body_acc_z | -0.00032 | 0.10899 |
| body_gyro_x | -0.00076 | 0.40147 |
| body_gyro_y | -0.00077 | 0.38923 |
| body_gyro_z | -0.00029 | 0.26513 |
| total_acc_x | 0.79997 | 0.41944 |
| total_acc_y | 0.02070 | 0.38310 |
| total_acc_z | 0.07647 | 0.37673 |

## Network

BiLSTM (64 hidden units per direction) → attention → `nn.Linear(128, 6)`.

Number of trainable parameters, by hand (D = 9 inputs, H = 64 hidden units):

| Part | Calculation | Parameters |
|---|---|---|
| One LSTM | W (4H × D) + U (4H × H) + b (4H) = 2,304 + 16,384 + 256 | 18,944 |
| BiLSTM (two LSTMs) | 2 × 18,944 | 37,888 |
| Attention | Wa (64 × 2H) + ba (64) + v (64) = 8,192 + 64 + 64 | 8,320 |
| Linear layer | weights (2H × 6) + bias (6) = 768 + 6 | 774 |
| **Total** | 37,888 + 8,320 + 774 | **46,982** |

PyTorch counts the same number (46,982). The LSTM returns shape (B, 128, 64) and the BiLSTM (B, 128, 128), and the attention weights of every window are positive and add up to 1.

## Training

![Training curves](figures/training_curves.png)

| | |
|---|---|
| Trainable parameters | 46,982 |
| Initial loss (before training) | 1.8049 (log 6 = 1.7918) |
| Best epoch (lowest validation loss) | 8 |
| Training / validation loss at best epoch | 0.1166 / 0.1092 |
| Validation accuracy at best epoch | 96.3% |
| Training time and hardware | 16.5 minutes on CPU (Intel Core i5-6300U, 8 GB RAM, no GPU) |

The training loss drops quickly in the first two epochs and then keeps going down slowly. The validation loss is much noisier and jumps up at some epochs (for example 11, 14 and 29), because it comes from only four people. For that reason we keep the parameters from the epoch with the lowest validation loss (epoch 8) instead of the last epoch.

## Test results

The saved model (best epoch 8) was tested once on the 2,947 test windows from 9 volunteers the model had never seen.

**Test accuracy: 91.25%**

| | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|
| Per-class accuracy | 0.8911 | 0.9851 | 0.9738 | 0.8147 | 0.8214 | 1.0000 |
| Mean of max α | 0.3013 | 0.2552 | 0.2670 | 0.0122 | 0.0137 | 0.0108 |

![Confusion matrix](figures/confusion_matrix.png)

Most mistakes are SITTING and STANDING confused with each other (90 sitting windows predicted as standing, 95 standing windows predicted as sitting). LAYING is recognised perfectly (537 out of 537). A smaller group of errors is WALKING predicted as walking upstairs (23) or downstairs (28). The moving and still activities are almost never mixed up with each other.

## Attention

### One window per activity

![Attention examples](figures/attention_examples.png)

For the moving activities the attention is very sharp: almost all of the weight sits on one or two short moments, and these line up with the big spikes in body acceleration (the moment a foot hits the ground). Everything else in the window gets almost zero weight. For the still activities the attention is spread out almost evenly over the whole window, close to the flat value 1/128 (dashed line).

### Average attention per activity

![Average attention](figures/average_attention.png)

When the curves are averaged over all test windows, every activity looks fairly flat in the middle. For the moving activities this is because the step happens at a different time in every window, so the sharp peaks land in different places and average out. For all activities the attention drops near the very start and end of the window.

### How peaked is the attention?

| | Walk | Up | Down | Sit | Stand | Lay |
|---|---|---|---|---|---|---|
| Mean of max α | 0.3013 | 0.2552 | 0.2670 | 0.0122 | 0.0137 | 0.0108 |

Flat attention would give 1/128 ≈ 0.0078. For the moving activities the largest weight is about 0.25–0.30 on average, so a single time step gets around a quarter of all the attention. For the still activities the largest weight is only about 0.011–0.014, barely above flat.

## Answers to the analysis questions

### Why is the validation set chosen by person rather than by random windows?

Each window overlaps its neighbour by 50%, so two neighbouring windows share half of their samples. If we picked validation windows at random, almost every validation window would have a near-copy in the training set. The model would look better than it really is, because it would partly be "remembering" data it has already seen. Also, every person walks and sits in their own way. The real question is how well the model works on **new people**, and the test set is made of new people. Taking whole people out for validation copies that situation, so the validation loss gives an honest picture and helps us pick the right epoch.

### Which two activities are confused most often, and why?

**SITTING and STANDING.** 90 sitting windows were predicted as standing and 95 standing windows as sitting. Together these are 185 of the 258 test errors (about 72%).

In the example windows plot, both activities are almost flat lines: the body is not moving, so body acceleration and the gyroscope show nearly nothing (both have an average spread of only about 0.01 g within a window). The phone is on the waist, and in both positions the waist stays upright, so gravity points in almost the same direction. The average `total_acc_x` is 0.95 g for sitting and 1.00 g for standing, a very small difference. The only clue is a slight tilt of the hips, which also changes from person to person. A waist-worn phone simply cannot "see" whether the legs are bent or straight.

### LAYING is recognised almost perfectly. Which signal makes it easy, and why?

The **total acceleration** signals (`total_acc_x/y/z`), because they include **gravity**. When a person is upright (standing, sitting or walking), gravity pulls along the phone's x-axis, so `total_acc_x` is about 1 g. When the person lies down, the phone turns sideways with the body and gravity now pulls along the other axes:

| | total_acc_x | total_acc_y | total_acc_z |
|---|---|---|---|
| Upright activities (average) | about 0.95–1.00 g | about −0.3 to 0.15 g | about −0.15 to 0.15 g |
| LAYING | **0.07 g** | **0.65 g** | **0.56 g** |

No other activity looks like this, so the model can spot LAYING immediately. It got all 537 test windows right.

### Is the attention more peaked for moving or for still activities?

**For moving activities, much more.** The mean of the largest attention weight is 0.26–0.30 for walking, upstairs and downstairs, compared with only 0.011–0.014 for sitting, standing and laying (flat attention would be 0.0078).

This tells us **where the useful information is**:
- **Moving activities:** the useful information is in a few short moments, the steps, where the foot hits the ground and the acceleration spikes. The shape of these spikes tells walking, upstairs and downstairs apart, so the model looks almost only at them and ignores the rest.
- **Still activities:** the useful information is the body's posture (the direction of gravity), and that is the same at every moment of the window. No moment is more useful than another, so the model spreads its attention evenly over the whole window.

### Why is a bidirectional LSTM allowed here, and when would it not be?

Here the whole 2.56-second window has already been recorded before the model makes its decision, and we only want one label for the full window. So reading it backwards uses no information "from the future". Everything is already there.

It would **not** be allowed when the model has to make a decision **at each moment, as the data arrives**, without waiting for what comes next. Examples are predicting the next value of a signal (forecasting), predicting the next word while someone is typing, or a fall detector that must react immediately. In those tasks the future samples do not exist yet, so a backward LSTM would be "cheating", and in real use it could not work.

### Why does an LSTM keep information over 128 steps better than a plain RNN? What does gradient clipping guard against?

In a plain RNN, the memory is completely rewritten at every step: `h_t = tanh(W x_t + U h_(t-1) + b)`. To carry information from step 1 to step 128, it has to pass through 127 multiplications by `U` and 127 tanh squashes. During training the gradient travels back along the same path, so it gets multiplied by these terms over and over. Usually it shrinks towards zero (the **vanishing gradient**), and the network cannot learn anything that depends on the far past.

The LSTM has a separate cell memory updated as `c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t`. This is mostly an **addition**: the old memory is kept (scaled by the forget gate `f_t`) and new information is added on top. When `f_t` is close to 1, the memory passes from one step to the next almost unchanged, and so does the gradient. There is no repeated squashing on this path. The gates learn when to keep, add or forget information, so useful information can survive across all 128 steps.

**Gradient clipping** guards against the opposite problem, **exploding gradients**. Over many time steps the gradient can sometimes grow very large, and one huge update can throw the weights far off and ruin training. Clipping checks the total size (norm) of all gradients, and if it is larger than 1.0 it scales them down to size 1.0 while keeping their direction. The model still moves the right way, just not too far in one step.

## Web app

![App screenshot](figures/app_screenshot.png)

The Streamlit app (`streamlit run app/app.py`) lets the user pick a test window, get a random one or upload a CSV file. It shows the 9 signals, the predicted activity with the probability of every activity, and the attention weights over time. A dotted red line marks the moment the network looked at most.
