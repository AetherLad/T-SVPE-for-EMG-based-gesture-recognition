# T-SVPE-for-EMG-based-gesture-recognition
Code for CNN-based gesture recognition using EMG signals recorded with T-SVPE.
This project contains two scripts:

1. **`prepare_gesture_csv.py`** prepares and processes the raw EMG data. It segments the signal and creates the training and test sets.
2. **`gesture_cnn.py`** trains the CNN model and evaluates it on both test sets.

Run the data preparation script first, then use its output to run the CNN script.
