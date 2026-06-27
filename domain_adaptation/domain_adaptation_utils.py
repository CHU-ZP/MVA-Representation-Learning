"""Utilities for the domain adaptation notebook."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

def SA(XTrainS,XTestS,XTrainT,XTestT,d=10):
  """
  Subspace Alignment (SA)

  Input
  XTrainS : Input training source data [NTrS,D]
  XTestS : Input test source data [NTeS,D]
  XTrainT : Input training target data [NTrT,D]
  XTestT : Input test target data [NTeT,D]
  d : number of PCA components

  Output
  XTrainSp : projected and transformed source training data [NTrS,d]
  XTestSp : projected and transformed source test data [NTeS,d]
  XTrainTp : projected training target data [NTrT,d]
  XTestTp : projected test target data [NTeT,d]
  """

  pcaS = PCA(n_components=d).fit(XTrainS)
  pcaT = PCA(n_components=d).fit(XTrainT)

  Ps = pcaS.components_.T
  Pt = pcaT.components_.T

  # Alignment Matrix: solution of $$F(M) = || P_S M - P_T ||_F^2$$
  M = np.dot(Ps.T, Pt)

  # Source Transform = Ps * M
  Ps_aligned = np.dot(Ps, M)

  # Source X * (Ps * M)
  XTrainSp = np.dot(XTrainS, Ps_aligned)
  XTestSp  = np.dot(XTestS,  Ps_aligned)

  # Target:  X * Pt
  XTrainTp = np.dot(XTrainT, Pt)
  XTestTp  = np.dot(XTestT,  Pt)


  return XTrainSp,XTestSp,XTrainTp,XTestTp

def Baselines(XTrainS, yTrainS, XTestS, yTestS, XTestT, yTestT):
    """
    Trains a classifier on Source data and evaluates on Source and Target data.

    Args:
        XTrainS, yTrainS: Source training data and labels
        XTestS, yTestS:   Source test data and labels
        XTestT, yTestT:   Target test data and labels

    Returns:
        acc_source: Accuracy on Source test set
        acc_target: Accuracy on Target test set
    """

    clf = LogisticRegression(max_iter=1000, random_state=42)

    # Source Training
    print("Training classifier on Source Domain...")
    clf.fit(XTrainS, yTrainS)

    # Source Testing
    y_pred_source = clf.predict(XTestS)
    acc_source = accuracy_score(yTestS, y_pred_source)

    # Target Testing
    y_pred_target = clf.predict(XTestT)
    acc_target = accuracy_score(yTestT, y_pred_target)

    print(f"Accuracy on Source (Validation): {acc_source:.4f}")
    print(f"Accuracy on Target (No Adaptation): {acc_target:.4f}")

    return acc_source, acc_target
