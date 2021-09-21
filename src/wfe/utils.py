import matplotlib.pyplot as plt
import numpy as np
import torch

def subplots(elems, n_cols=None, usizex=3, usizey=3 ):
    
    if type(elems)==int:
        elems = np.arange(elems) 

    n_elems = len(elems)
    
    if n_cols is None:
        n_cols = n_elems if n_elems<=15 else 15
    
    n_rows = n_elems//n_cols + int(n_elems%n_cols!=0)
    fig = plt.figure(figsize=(n_cols*usizex, n_rows*usizey))
    
    for i in range(n_elems):
        ax = fig.add_subplot(n_rows, n_cols, i+1)
        yield ax, elems[i]

def get_bbox(fi, val):
    """
    fi: a 2D array
    val: a value in fi
    
    returns: the corners of the bounding box containing exactly all values of fi=val
    """
    if np.sum(fi==val)==0:
        return np.zeros([len(fi.shape)]*2)
    idxs = np.argwhere(fi==val)
    c1 = idxs.min(axis=0)
    c2 = idxs.max(axis=0)+1
    return np.r_[[c1, c2]]

def get_bbox_tensor(fi, val):
    if (fi==val).sum()==0:
        return torch.zeros([len(fi.shape)]*2)    
    idxs = torch.nonzero(fi==val)
    c1 = idxs.min(axis=0).values
    c2 = idxs.max(axis=0).values + 1
    return [c1, c2]


def cross_entropy(probs, target, eps=1e-5):
    """
    probs: array of size [n_predictions, n_classes]
    target: array of size [n_predictions] with the class predictions
    eps: small value added for numerica stability
    returns: mean log loss
    """
    return -np.mean([np.log(p[l] + eps) for p,l in zip(probs, target)])
