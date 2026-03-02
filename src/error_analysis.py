from sklearn.metrics import confusion_matrix
import numpy as np

def analyze_errors(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    false_negatives = np.where((y_true == 1) & (y_pred == 0))[0]

    return cm, false_negatives[:5]