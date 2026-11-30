
from OpenMiChroM.Optimization import CustomMiChroMTraining 
# type: ignore
import matplotlib
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns
from sklearn.preprocessing import normalize
from scipy.stats import linregress
import math
import numpy as np
import pandas as pd
from pandas import read_csv
import h5py
import hdf5plugin  
import sys
from scipy import sparse
from pathlib import Path
import glob
from os import path
import os
import scipy as sc
import argparse
import random
import fileinput
import itertools
import linecache
from itertools import islice
from scipy.spatial import distance 
from scipy.stats import pearsonr
from scipy import stats
from scipy import signal
from scipy.optimize import curve_fit
import matplotlib.ticker as ticker
from numpy import linalg as LA
from scipy.sparse.linalg import svds

kBinv=1/sc.constants.R*1000

folder = "/path/to/project/michrom/resolution"
os.chdir(folder)
save = "/path/to/project/michrom/resolution/analysis"

res = 10
chr = 17

cells_centromeres = {
    "GM12878.insitu" : {
        "1": [12140, 14251],
        "2": [9026, 9531],
        "3": [9049, 9349],
        "4": [4931, 5265],
        "5": [4639, 4939],
        "6": [5876, 6187],
        "7": [5804, 6195],
        "8": [4385, 4683],
        "9": [4733, 6546],
        "10": [3917, 4235],
        "11": [5161, 5469],
        "12": [3487, 3785],
        "13": [1, 1901],
        "14": [1, 1899],
        "15": [1, 2000],
        "16": [3530, 4638],
        "17": [2228, 2526],
        "18": [1543, 1851],
        "19": [2465, 2773],
        "20": [2633, 2941],
        "21": [1, 1433],
        "22": [1, 1598]
    },
    "GM12878.intact": {
        "17": [2228, 2526]
    },
    "HCT116.insitu": {
        "17": [2274, 2667]
    },
    "HCT116.intact": {
        "17": [2274, 2667]
    },
    "HCT116.intact.tecsas": {
        "17": [2274, 2667]
    },
    "TCell.intact": {
        "17": [2274, 2662]
    },
    "A549.insitu": {
        "17": [2321, 2659]
    },
    "A549.insitu.tecsas": {
        "17": [2321, 2659]
    },
    "MusStem.insitu": {
        "17": [1, 299]
    },
    "IMR90.insitu": {
        "17": [2273, 2667]
    },
    "IMR90.intact": {
        "17": [2273, 2667]
    },
}

REDMAP = LinearSegmentedColormap.from_list("bright_red", [(1,1,1),(1,0,0)])

def knight_ruiz_balance(matrix, tol=1e-5, max_iter=100):
        R"""
        Perform the Knight-Ruiz matrix balancing.
        """
        A = np.array(matrix, dtype=float)
        n = A.shape[0]
        row_scaling = np.ones(n)
        col_scaling = np.ones(n)

        for _ in range(max_iter):
            row_scaling = np.sqrt(np.sum(A, axis=1))
            A /= row_scaling[:, None]
            col_scaling = np.sqrt(np.sum(A, axis=0))
            A /= col_scaling

            if np.all(np.abs(row_scaling - 1) < tol) and np.all(np.abs(col_scaling - 1) < tol):
                break

        return A
    
def normalize_matrix(matrix):
        R"""
        Normalize the matrix for simulation optimization. Here the first neighbor should have the probability of contact P=1.0.
        """
        matrix = np.nan_to_num(matrix, nan=0, posinf=0, neginf=0)
        np.fill_diagonal(matrix,0.0)

        max_values = np.amax(np.triu(matrix), axis=1)
        
        # To avoid division by zero, replace zeros with ones
        max_values[max_values == 0] = 1e-7
        
        normalized_matrix = np.triu(matrix) / max_values[:, np.newaxis]
        
        matrix = normalized_matrix + np.triu(normalized_matrix,k=1).T
        np.fill_diagonal(matrix,1.0)

        return matrix
    
def normalize_1st_neighbor_2(matrix):
    R"""
    Normalize the matrix for simulation optimization. Here the first neighbor should have the probability of contact P=1.0.
    """
    intra = np.nan_to_num(matrix, copy=False, nan=0.0)
    Exp = intra

    normalized = np.zeros(np.shape(Exp))

    limit = len(Exp)-1 if len(Exp) <= len(intra) else len(intra)-1
    for i in range(limit):
        first = intra[i,i+1]
        
        if first != 0.0:
            normalized[i,:] = Exp[i,:] / first
        else:
            normalized[i,:] = np.zeros(len(Exp[i,:]))

    first = intra[limit,limit-1]

    if first != 0.0:
        normalized[i,:] = Exp[i,:] / first
    else:
        normalized[i,:] = np.zeros(len(Exp[i,:]))

    normalized[normalized > 1] = 1 

    np.fill_diagonal(normalized, 1.0)

    return normalized
        
def get_HiC_h5(file_name, normalization='first_neighbor'):
    R"""
    Receives the experimental Hi-C map (Full dense matrix) in a text format and performs the data normalization from Hi-C frequency/counts/reads to probability.
    
    Args:
        HiC (file, required):
            Experimental Hi-C map (Full dense matrix) in a text format.
        normalization (text, optional):
            The normalization procedure to perform on the Hi-C matrix. Use :code:`None, first_neighbor, knight_ruiz, maximum`. (Default value: :code:`first_neighbor`).
    """
    
    # open .h5
    # matrix = open_h5(file_name)
    allmap = np.loadtxt(file_name)
    
    # convert h5 to dense
    # matrix = matrix.todense()
    
    r = np.triu(allmap, k=1)
    r[np.isnan(r)] = 0.0
    r[np.isinf(r)] = 0.0
    
    # normalize hic by the maximum value of the matrix
    if normalization == 'maximum':
        r = normalize(r, axis=1, norm='max')
        
        # Rescale max element if found in the dense matrix
        for i in range(len(r)-1):
                maxElem = r[i][i+1]
                if (maxElem != np.max(r[i])):
                    for j in range(len(r[i])):
                        if maxElem != 0.0:
                            r[i][j] = float(r[i][j] / maxElem)
                        else:
                            r[i][j] = 0.0 
                        if r[i][j] > 1.0:
                            # print("Found element > 1.0: ",i,j,r[i][j])
                            r[i][j] = np.mean(np.diag(r,k=i)) # 0.5
    
    # normalize by the Knight-Ruiz balance
    if normalization == 'knight_ruiz':
        r = knight_ruiz_balance(r)

    # normalize hic by the first neighbor
    if normalization == 'first_neighbor':
        r = normalize_matrix(r)
    
        # Rescale max element if found in the dense matrix
        for i in range(len(r)-1):
                maxElem = r[i][i+1]
                if (maxElem != np.max(r[i])):
                    for j in range(len(r[i])):
                        if maxElem != 0.0:
                            r[i][j] = float(r[i][j] / maxElem)
                        else:
                            r[i][j] = 0.0 
                        if r[i][j] > 1.0:
                            # print("Found element > 1.0: ",i,j,r[i][j])
                            r[i][j] = np.mean(np.diag(r,k=i)) # 0.5
    
    if normalization == 'first_neighbor_2':
        r = normalize_1st_neighbor_2(r)

    r = r+r.T + np.diag(np.ones(len(r)))

    diag_means = [np.mean(np.diag(r, k=i)) for i in range(np.shape(r)[0])]
    diag_std = [np.std(np.diag(r, k=i)) for i in range(np.shape(r)[0])]

    # scale1 = np.array(diag_means)
    scale = np.array(diag_means)/np.max(np.array(diag_means))
    error = np.array(diag_std)

    return r, scale, error

def getHiC(filename):
    allmap = np.loadtxt(filename)

    from sklearn.preprocessing import normalize
    
    r=np.triu(allmap, k=1)
    r[np.isnan(r)]= 0.0
    # normaliza pelo maior valor
    r = normalize(r, axis=1, norm='max')
    rd = np.transpose(r)
    r=r+rd + np.diag(np.ones(len(r)))
    
    D1=[]
    err = [] 
    for i in range(0,np.shape(r)[0]):
        D1.append((np.mean(np.diag(r,k=i))))
        err.append((np.std(np.diag(r,k=i))))
    D=D1/np.max(D1)
    err = np.array(err)

    return(r,D,err)

def join_sim_exp_hic(filedense_sim, filedense_exp, centromere=[782,846]):
    dense_sim = np.loadtxt(filedense_sim)
    dense_sim1 = np.tril(dense_sim, k=-1)
    dense_sim1 = normalize(dense_sim1, axis=1, norm='max') 
    dense_exp = np.loadtxt(filedense_exp)
    r=np.triu(dense_exp, k=1) 
    r[np.isnan(r)]= 0.0
    r = normalize(r, axis=1, norm='max') 
    # rd = np.transpose(r) 
    # r=r+rd #+ np.diag(np.ones(len(r)))

    data = np.triu(r, k=1) + np.tril(dense_sim, k=-1) + np.diag(np.ones(len(r)))

    # centromere=[782,846]
    data[centromere[0]:centromere[1],:] = 0
    data[:,centromere[0]:centromere[1]] = 0

    return data

def join_sim_exp_hic_new(filedense_sim, filedense_exp, centromere=[782,846]):
    dense_sim = np.loadtxt(filedense_sim)
    dense_sim = np.tril(dense_sim, k=-1)
    dense_sim = normalize(dense_sim, axis=1, norm='max') 
    dense_exp = np.loadtxt(filedense_exp)
    dense_exp = np.triu(dense_exp, k=1) 
    dense_exp[np.isnan(dense_exp)]= 0.0
    dense_exp = normalize(dense_exp, axis=1, norm='max') 
    # r = normalize(r, axis=1, norm='max') 
    # rd = np.transpose(r) 
    # r=r+rd #+ np.diag(np.ones(len(r)))

    data = np.triu(dense_exp, k=1) + np.tril(dense_sim, k=-1) + np.diag(np.ones(len(dense_exp)))

    # centromere=[782,846]
    data[centromere[0]:centromere[1],:] = 0
    data[:,centromere[0]:centromere[1]] = 0

    return data

def max_norm_matrix(dense):

    dense[np.isinf(dense)]= 0.0
    dense[np.isnan(dense)]= 0.0

    # print("Maximum value: ", dense.max())

    np.fill_diagonal(dense,0.0)
    dense=np.triu(dense, k=-np.shape(dense)[0])

    dense = normalize(dense, axis=0, norm='max')
    # dense=dense+np.transpose(dense)

    np.fill_diagonal(dense,1.0)
    return dense

def getHiC_matrix_2(r):

    r = np.triu(r, k=1)
    r[np.isnan(r)] = 0.0
    r[np.isinf(r)] = 0.0
    
    print("Maximum value: ", r.max())
    
    r = normalize(r, axis=1, norm='max')
    r = r+r.T + np.diag(np.ones(len(r)))
    
    print("Maximum value: ", r.max())

    #   diag_means = [np.mean(np.diag(r, k=i))[np.diag(r, k=i) != 0]
    #                 for i in range(np.shape(r)[0])]
    #   diag_std   = [np.std(np.diag(r, k=i))[np.diag(r, k=i) != 0]
    #                 for i in range(np.shape(r)[0])]

    diag_means = [0] * np.prod(r.shape[0])
    diag_std =  [0] * np.prod(r.shape[0])

    for i in range(np.shape(r)[0]):
        diag = np.diag(r, k=i)
        non_zero_diag = diag[diag != 0.]  # Filter out zeros
        if non_zero_diag.size > 0.:
            mean = np.mean(non_zero_diag)
            diag_means[i] = mean
        
    #   r[r > 50*r.mean()] = 0
    #   for i in range(np.shape(r)[0]):
    #     diag = np.diag(r, k=i)
    #     non_zero_diag = diag[diag != 0.]  # Filter out zeros
    #     if non_zero_diag.size > 0.:
    #         std  = np.std(non_zero_diag)
    #         diag_std[i] = std

    # #   r[r > 50*r.mean()] = 0
    # mean_r = 50*r.mean()
    # #   print(mean_r, r.mean())
    # threshold = 0 #diag.shape[0] // 2
    # #   mask = np.arange(diag.shape[0]) > threshold
    # for i in range(np.shape(r)[0]):
    #     diag = np.diag(r, k=i)
    #     diag.flags.writeable = True
    #     for j in range(threshold,diag.shape[0]):
    #         if diag[j] > mean_r:
    #             diag[j] = 0.
    #     non_zero_diag = diag[diag != 0.]  # Filter out zeros
    #     if non_zero_diag.size > 0.:
    #         std  = np.std(non_zero_diag)
    #         diag_std[i] = std
        
    scale1 = np.array(diag_means)
    error = np.array(diag_std)

    scale = scale1/np.max(scale1)

    return r, scale, error

def getHiC_matrix_1(r):

    r = np.triu(r, k=1)
    r[np.isnan(r)] = 0.0
    r[np.isinf(r)] = 0.0
    
    print("Maximum value: ", r.max())
    
    r = normalize(r, axis=1, norm='max')
    r = r+r.T + np.diag(np.ones(len(r)))

    #   diag_means = [np.mean(np.diag(r, k=i))[np.diag(r, k=i) != 0]
    #                 for i in range(np.shape(r)[0])]
    #   diag_std   = [np.std(np.diag(r, k=i))[np.diag(r, k=i) != 0]
    #                 for i in range(np.shape(r)[0])]

    diag_means = [0] * np.prod(r.shape[0])
    diag_std =  [0] * np.prod(r.shape[0])

    # for i in range(np.shape(r)[0]):
    #     diag = np.diag(r, k=i)
    #     non_zero_diag = diag[diag != 0.]  # Filter out zeros
    #     if non_zero_diag.size > 0.:
    #         mean = np.mean(non_zero_diag)    
    #         diag_means[i] = mean
        
    # r[r > 50*r.mean()] = 0
    for i in range(np.shape(r)[0]):
        diag = np.diag(r, k=i)
        non_zero_diag = diag[diag != 0.]  # Filter out zeros
    if non_zero_diag.size > 0.:
        std  = np.std(non_zero_diag)
        diag_std[i] = std

    #   r[r > 50*r.mean()] = 0
    # mean_r = 50*r.mean()
    # #   print(mean_r, r.mean())
    # threshold = 0 #diag.shape[0] // 2
    # #   mask = np.arange(diag.shape[0]) > threshold
    # for i in range(np.shape(r)[0]):
    #     diag = np.diag(r, k=i)
    #     diag.flags.writeable = True
    #     for j in range(threshold,diag.shape[0]):
    #         if diag[j] > mean_r:
    #             diag[j] = 0.
    #     non_zero_diag = diag[diag != 0.]  # Filter out zeros
    #     if non_zero_diag.size > 0.:
    #         std  = np.std(non_zero_diag)
    #         diag_std[i] = std
        
    scale1 = np.array(diag_means)
    error = np.array(diag_std)

    scale = scale1/np.max(scale1)

    return r, scale, error

def calc_phi_exp_IC(r):
    
    r = np.triu(r, k=1)
    r[np.isnan(r)] = 0.0
    r[np.isinf(r)] = 0.0
    r = normalize(r, axis=1, norm='max')
    r = r+r.T + np.diag(np.ones(len(r)))

    # phi = np.zeros(np.shape(r)[0])
    # std = np.zeros(np.shape(r)[0])
    # for i in range(np.shape(r)[0]):
    #     phi[i] =  np.mean(np.diagonal(r, offset=(i)))
    #     std[i]  = np.std(np.diagonal(r, offset=(i)))
    
    n = r.shape[0]
    # Get all indices and values
    rows, cols = np.indices((n, n))
    distances = cols - rows
    mask = distances > 0 # Upper triangle only
    
    vals = r[mask]
    dists = distances[mask]
    
    # Calculate mean and std grouped by distance
    phi = np.array([np.mean(vals[dists == i]) for i in range(n)])
    std = np.array([np.std(vals[dists == i]) for i in range(n)])
        
    return phi, std

def smooth_data(data, window_size=5):
    if window_size < 2:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='same')

def log_bin_smoothing(phi, std):
    indices = np.arange(len(std))
    # Create bins that are equally spaced in log-space
    bins = np.logspace(0, np.log10(len(std)), num=50) 
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # Use pandas or numpy to digitize and aggregate
    bin_indices = np.digitize(indices, bins)
    smoothed_std = np.array([std[bin_indices == i].mean() for i in range(1, len(bins))])
    smoothed_phi = np.array([phi[bin_indices == i].mean() for i in range(1, len(bins))])
    
    return bin_centers, smoothed_phi, smoothed_std

def fill_hic_nas(hic_norm):
    """Calculates diagonal strength and fills NAs based on mean decay."""
    # 1. Identify NA indices (where neighbors are zero or very low)
    diag1 = np.diag(hic_norm, k=1)
    diag2 = np.diag(hic_norm, k=2)
    NA_index = np.union1d(np.where(diag1 == 0.0)[0], np.where(diag2 <= 0.001)[0])
    
    # 2. Calculate average diagonal strength (mean of each offset)
    num_bins = hic_norm.shape[0]
    diagonal_strength = np.array([np.mean(np.diagonal(hic_norm, offset=i)) for i in range(num_bins)])
    
    # 3. Fill the matrix
    hic_filled = np.copy(hic_norm)
    for NA in NA_index:
        if NA == 0:
            hic_filled[0, :] = diagonal_strength
        else:
            # Impute the row and column using the global diagonal averages
            hic_filled[NA, NA:] = diagonal_strength[0 : num_bins - NA]
            hic_filled[:NA, NA] = diagonal_strength[0 : NA][::-1]
    
    # 4. Symmetrize and set diagonal to 1.0
    hic_filled = np.triu(hic_filled)
    hic_filled = hic_filled + hic_filled.T
    np.fill_diagonal(hic_filled, 1.0)
    
    return hic_filled, diagonal_strength

def plot_hic_comparison(hic_init, hic_filled, diag_strength, title_suffix=""):
    """Plots the initial Hi-C, diagonal decay, and filled Hi-C side-by-side."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Common normalization for the Heatmaps
    norm = mpl.colors.LogNorm(vmin=1e-05, vmax=hic_init.max())
    
    # Plot 1: Initial
    im0 = axes[0].imshow(hic_init, norm=norm, cmap='Reds')
    axes[0].set_title(f"Initial Hi-C {title_suffix}")
    fig.colorbar(im0, ax=axes[0])
    
    # Plot 2: Diagonal Strength
    axes[1].plot(diag_strength, '.', markersize=1)
    axes[1].set_yscale('log')
    axes[1].set_xscale('log')
    axes[1].set_title("Diagonal Strength (Decay)")
    axes[1].set_xlabel("Distance (bins)")
    
    # Plot 3: Filled
    im2 = axes[2].imshow(hic_filled, norm=norm, cmap='Reds')
    axes[2].set_title(f"Filled Hi-C {title_suffix}")
    fig.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()

def join_sim_exp_hic_new_2(filedense_sim, filedense_exp, centromere=[782,846]):
    dense_sim = np.loadtxt(filedense_sim)
    max_bins = dense_sim.shape[0]
    split_bin = 13553

    if max_bins > split_bin:
        # 1. Calculate P(s) for the simulated matrix
        # We calculate the average value for each genomic distance s
        def get_ps(matrix):
            return np.array([np.mean(np.diag(matrix, k=i)) for i in range(1, len(matrix))])
        
        ps_sim = get_ps(dense_sim)
        s_vals = np.arange(1, len(ps_sim) + 1)

        # 2. Find the slope (gamma) in log-log space for 100 < s < 13553
        # We use linear regression on log(s) and log(P(s))
        mask_fit = (s_vals >= 100) & (s_vals <= split_bin)
        log_s = np.log10(s_vals[mask_fit])
        log_ps = np.log10(ps_sim[mask_fit])
        
        # Slope (gamma) is the first result of polyfit
        gamma, intercept = np.polyfit(log_s, log_ps, 1)
        
        print(f"Detected power-law slope (gamma) for s < 13553: {gamma:.4f}")

        # 3. Correct values for s > 13553
        # For every distance s > split_bin, we find the ratio between 
        # the 'expected' power-law value and the 'observed' simulated value
        # Faster version of the correction loop
    for s in range(split_bin + 1, max_bins):
        expected_val = 10**(gamma * np.log10(s) + intercept)
        correction_factor = expected_val / ps_sim[s-1]
        
        # Correct only the specific diagonal k=s
        idx = np.arange(max_bins - s)
        dense_sim[idx + s, idx] *= correction_factor # Lower triangle
        dense_sim[idx, idx + s] *= correction_factor # Upper triangle

    # --- Proceed with standard joining and normalization ---
    dense_sim = np.tril(dense_sim, k=-1)
    dense_sim = normalize(dense_sim, axis=1, norm='max') 
    
    dense_exp = np.loadtxt(filedense_exp)
    dense_exp = np.triu(dense_exp, k=1) 
    dense_exp[np.isnan(dense_exp)] = 0.0
    dense_exp = normalize(dense_exp, axis=1, norm='max') 

    data = np.triu(dense_exp, k=1) + np.tril(dense_sim, k=-1) + np.diag(np.ones(len(dense_exp)))

    # Centromere blanking
    data[centromere[0]:centromere[1],:] = 0
    data[:,centromere[0]:centromere[1]] = 0

    return data

def flat_matrix_ultra(C1):
    C1 = np.nan_to_num(C1, nan=0.0, posinf=0.0, neginf=0.0)
    n = C1.shape[0]

    i, j = np.indices((n, n))
    k = j - i

    # group by diagonal using bincount
    diag_ids = np.abs(k).ravel()
    values = C1.ravel()

    sums = np.bincount(diag_ids, weights=values)
    counts = np.bincount(diag_ids)

    means = sums / np.maximum(counts, 1)
    means[means == 0] = 1.0

    MC1 = C1 / means[diag_ids].reshape(n, n)

    return MC1

def getHiC_fast(filename, compute_scale=True):
    # Load
    r = np.loadtxt(filename)

    # Upper triangle (remove diagonal)
    r = np.triu(r, k=1)

    # Clean
    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

    # Row normalization (max)
    row_max = np.max(r, axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    r = r / row_max

    # Symmetrize + diagonal
    r = r + r.T
    np.fill_diagonal(r, 1.0)

    if not compute_scale:
        return r

    # --- Efficient diagonal statistics ---
    n = r.shape[0]

    diag_means = np.zeros(n)
    diag_std = np.zeros(n)

    for k in range(n):
        d = np.diag(r, k=k)
        if d.size > 0:
            diag_means[k] = d.mean()
            diag_std[k] = d.std()
        else:
            diag_means[k] = 0.0
            diag_std[k] = 0.0

    # Normalize scale
    max_val = np.max(diag_means)
    if max_val == 0:
        scale = diag_means
    else:
        scale = diag_means / max_val

    return r, scale, diag_std

def corrcoef_fast(X):
    """
    Compute correlation matrix (columns as variables)
    Equivalent to pandas.DataFrame.corr()
    """
    X = np.asarray(X, dtype=float)

    # Center
    X -= X.mean(axis=0, keepdims=True)

    # Std (avoid division by zero)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0

    X /= std

    # Correlation
    return np.dot(X.T, X) / (X.shape[0] - 1)

def create_eigen(
        hic=None,
        # file_hic="file.dense",
        # file_eigen="file.eigen",
        normalization="max",
        percentile=False):
    """
    Compute the first principal component (PC1) of a Hi-C contact matrix 
    while minimizing warnings and handling NaNs.

    This function:
        1. Loads a dense Hi-C matrix from a text file.
        2. Optionally normalizes it using one of several methods:
           - "max": column-wise maximum normalization
           - "KR": Knight-Ruiz matrix balancing
           - "1st": normalize by first-neighbor contacts
        3. Optionally removes low-coverage bins based on the 5th percentile.
        4. Computes the observed/expected (O/E) matrix.
        5. Standardizes the O/E matrix column-wise (mean=0, std=1).
        6. Computes PC1 using sparse SVD (`svds`) for efficiency.
        7. Saves the PC1 vector to a file.

    Args:
        file_hic (str): Path to the dense Hi-C matrix file (text format).
        file_eigen (str): Path to save the resulting eigenvector (PC1).
        normalization (str, optional): Normalization method to apply. 
            Options: "max" (default), "KR", "1st".
        percentile (bool, optional): If True, mask bins with coverage below 
            the 5th percentile.

    Returns:
        np.ndarray: The first principal component (PC1) vector.

    Notes:
        - Any NaNs or infinities in the Hi-C matrix are converted to zeros.
        - The sign of PC1 is automatically flipped if its sum is negative, 
          to enforce a consistent orientation.
        - Sparse SVD (`svds`) is used for large matrices to improve performance.

    Example:
        >>> pc1 = create_eigen(
        ...     file_hic="chr17_10kb.dense",
        ...     file_eigen="chr17_10kb.eigen",
        ...     normalization="max",
        ...     percentile=True
        ... )
    """

    # hic = np.loadtxt(file_hic)

    n = hic.shape[0]

    np.fill_diagonal(hic, np.nan)

    if normalization == "max":
        hic = max_norm_matrix(hic)

    elif normalization == "KR":
        hic = knight_ruiz_balance(hic)

    elif normalization == "1st":
        hic = normalize_matrix(hic)

    if percentile:
        coverage = np.nansum(hic, axis=0)
        mask = coverage < np.percentile(coverage, 5)
        hic[mask, :] = np.nan
        hic[:, mask] = np.nan

    diag_means = np.zeros(n)

    for d in range(n):
        diag = np.diag(hic, k=d)

        if np.all(np.isnan(diag)):
            diag_means[d] = 0
        else:
            diag_means[d] = np.nanmean(diag)

    i, j = np.indices(hic.shape)
    dist = np.abs(i - j)

    oe = np.divide(
        hic,
        diag_means[dist],
        out=np.zeros_like(hic),
        where=diag_means[dist] > 0
    )

    col_mean = np.nanmean(oe, axis=0)
    col_std = np.nanstd(oe, axis=0)

    col_std[col_std == 0] = 1

    oe_norm = np.divide(
        oe - col_mean,
        col_std,
        out=np.zeros_like(oe),
        where=col_std > 0
    )

    oe_norm = np.nan_to_num(oe_norm)

    u, s, vh = svds(oe_norm, k=1)

    pc1 = u[:, 0]

    if np.sum(pc1) < 0:
        pc1 *= -1

    # np.savetxt(file_eigen, pc1)

    return pc1

# ## ## ## ##
# MAIN
# ## ## ## ## 

cell_lines = ["GM12878.insitu", "A549.insitu", "A549.insitu.tecsas", "HCT116.insitu", "HCT116.insitu.tecsas", "IMR90.insitu", "MusStem.insitu"]

for cell in cell_lines:
    
    # chromosomes = list(cells_centromeres[cell].keys())
    chrs = [17]
    resolutions = [10]

    metrics_dir = f"{save}/metrics/{cell}"
    os.makedirs(metrics_dir, exist_ok=True)

    # =========================
    # HELPERS
    # =========================

    def load_dirs(folder, cell, res, chr):
        input_dir = f'{folder}/input/cells/{cell}/{res}/{chr}'
        data_dir = f'{folder}/cells/{cell}/{res}/{chr}'

        # t0 logic
        t0 = os.path.join(input_dir, "t0")
        if os.path.isdir(t0):
            input_dir = t0

        t0 = os.path.join(data_dir, "t0")
        if os.path.isdir(t0):
            data_dir = t0

        return input_dir, data_dir


    def get_pc1(matrix):
        # eigvals, eigvecs = LA.eig(matrix)
        # pc1 = eigvecs[:, 0].real
        pc1 = create_eigen(
                    hic=matrix,
                    percentile=True
                )
        return pc1


    def normalize_pc1_sign(pc1, sequence):
        # ensure B1 is majority
        B_mask = np.array(sequence) == "B1"
        if np.sum(pc1[B_mask] > 0) < np.sum(pc1[B_mask] < 0):
            pc1 = -pc1
        return pc1


    def compartment_agreement(pc1_exp, pc1_sim):
        A_exp = pc1_exp < 0
        A_sim = pc1_sim < 0
        return np.mean(A_exp == A_sim)


    def matrix_correlation(exp, sim):
        iu = np.triu_indices_from(exp, k=1)
        return np.corrcoef(exp[iu], sim[iu])[0, 1]


    def matrix_variance(M):
        return np.var(M[np.triu_indices_from(M, k=1)])


    def distance_correlation(exp, sim):
        n = exp.shape[0]
        corrs = []
        for d in range(1, n):
            e = np.diag(exp, k=d)
            s = np.diag(sim, k=d)
            if len(e) > 5:
                corrs.append(np.corrcoef(e, s)[0, 1])
            else:
                corrs.append(np.nan)
        return np.array(corrs)


    def contact_decay(matrix):
        n = matrix.shape[0]
        phi = np.array([np.mean(np.diag(matrix, k=i)) for i in range(n)])
        return phi


    def compute_compartment_strength(matrix, pc1):
        import numpy as np

        labels = np.sign(pc1)
        labels[labels == 0] = np.nan

        valid = ~np.isnan(labels)
        labels = labels[valid]
        M = matrix[valid][:, valid]

        A = labels > 0
        B = labels < 0

        if A.sum() < 2 or B.sum() < 2:
            return np.nan

        AA = M[np.ix_(A, A)]
        BB = M[np.ix_(B, B)]
        AB = M[np.ix_(A, B)]

        def mean_offdiag(X):
            if X.shape[0] < 2:
                return np.nan
            return np.mean(X[~np.eye(X.shape[0], dtype=bool)])

        AA_mean = mean_offdiag(AA)
        BB_mean = mean_offdiag(BB)
        AB_mean = np.mean(AB)

        intra = (AA_mean + BB_mean) / 2.0
        S = (intra - AB_mean) / intra

        return S

    def compartment_strength(matrix, pc1):
        # A/B masks
        A = pc1 < 0
        B = pc1 > 0

        # avoid empty masks
        if np.sum(A) < 5 or np.sum(B) < 5:
            return np.nan

        AA = matrix[np.ix_(A, A)]
        BB = matrix[np.ix_(B, B)]
        AB = matrix[np.ix_(A, B)]

        mean_AA = np.mean(AA)
        mean_BB = np.mean(BB)
        mean_AB = np.mean(AB)

        strength = (mean_AA + mean_BB)/2 - mean_AB
        return strength

    def compute_saddle(matrix, pc1, n_bins=20):
        import numpy as np

        # remove NaNs in PC1
        valid = ~np.isnan(pc1)
        pc1 = pc1[valid]
        M = matrix[valid][:, valid]

        # sort by PC1
        order = np.argsort(pc1)
        M_sorted = M[order][:, order]

        # binning
        bins = np.array_split(np.arange(len(pc1)), n_bins)

        saddle = np.zeros((n_bins, n_bins))

        for i in range(n_bins):
            for j in range(n_bins):
                block = M_sorted[np.ix_(bins[i], bins[j])]
                saddle[i, j] = np.nanmean(block)

        # normalize (important!)
        mean_val = np.nanmean(saddle)
        if mean_val != 0:
            saddle /= mean_val

        return saddle


    # =========================
    # MAIN LOOP
    # =========================
    for res in resolutions:

        parent_dir = f'{folder}/cells/{cell}/{res}/'
        all_items = os.listdir(parent_dir)

        print(f"\nProcessing resolution {res} kb → chromosomes {chrs}")

        for chr in chrs:

            print(f"Chr {chr}")

            input_dir, data_dir = load_dirs(folder, cell, res, chr)
            base = f"{metrics_dir}/{cell}_{res}_{chr}"

            # =========================
            # CHECK WHAT IS MISSING
            # =========================
            need_pc1      = not os.path.isfile(base + "_pc1corr.npy")
            need_agree    = not os.path.isfile(base + "_compagree.npy")
            need_matcorr  = not os.path.isfile(base + "_matrixcorr.npy")
            need_var      = not os.path.isfile(base + "_var_exp.npy")
            need_dist     = not os.path.isfile(base + "_distcorr.npy")
            need_phi      = not os.path.isfile(base + "_phi_exp.npy")

            need_strength_cm = not (os.path.isfile(base + "_compstrength_exp.npy") and
                                os.path.isfile(base + "_compstrength_sim.npy"))

            need_strength_hic = not (os.path.isfile(base + "_compstrength_hic_exp.npy") and
                                    os.path.isfile(base + "_compstrength_hic_sim.npy"))

            need_saddle = not (os.path.isfile(base + "_saddle_exp.npy") and
                            os.path.isfile(base + "_saddle_sim.npy"))

            # ✅ CORRECT skip logic
            if not any([need_pc1, need_agree, need_matcorr, need_var,
                        need_dist, need_phi, need_strength_cm,
                        need_strength_hic, need_saddle]):
                print("All metrics already exist, skipping.")
                continue

            # =========================
            # FILES
            # =========================
            dense_exp_file = f'{input_dir}/file_filled.dense'
            dense_sim_file = f'{data_dir}/hic/hic_sim_0.dense'
            seq_file = f'{input_dir}/sequence.txt'

            if not (os.path.isfile(dense_exp_file) and 
                    os.path.isfile(dense_sim_file) and
                    os.path.isfile(seq_file)):
                print("Missing files, skipping")
                continue

            # =========================
            # LOAD MATRICES
            # =========================
            print("Loading Hi-C matrices")
            exp, _, _ = getHiC_fast(dense_exp_file)
            sim, _, _ = getHiC_fast(dense_sim_file)

            sequence = np.loadtxt(seq_file, dtype=str)[:, 1]

            # =========================
            # CORRELATION MATRICES
            # =========================
            if any([need_pc1, need_agree, need_strength_cm, need_saddle]):
                print("Computing correlation matrices")

                flat_exp = flat_matrix_ultra(exp)
                flat_sim = flat_matrix_ultra(sim)

                cm_exp = corrcoef_fast(flat_exp)
                cm_sim = corrcoef_fast(flat_sim)

                np.fill_diagonal(cm_exp, 0)
                np.fill_diagonal(cm_sim, 0)

                cm_exp = normalize_matrix(cm_exp)
                cm_sim = normalize_matrix(cm_sim)

            # =========================
            # PC1
            # =========================
            if any([need_pc1, need_agree, need_strength_cm, need_strength_hic, need_saddle]):
                print("Computing PC1")

                pc1_exp = get_pc1(cm_exp)
                pc1_sim = get_pc1(cm_sim)

                pc1_exp = normalize_pc1_sign(pc1_exp, sequence)
                pc1_sim = normalize_pc1_sign(pc1_sim, sequence)

            # =========================
            # EXISTING METRICS (unchanged)
            # =========================
            if need_pc1:
                np.save(base + "_pc1corr.npy",
                        np.corrcoef(pc1_exp, pc1_sim)[0, 1])

            if need_agree:
                np.save(base + "_compagree.npy",
                        compartment_agreement(pc1_exp, pc1_sim))

            if need_matcorr:
                np.save(base + "_matrixcorr.npy",
                        matrix_correlation(exp, sim))

            if need_var:
                np.save(base + "_var_exp.npy", matrix_variance(exp))
                np.save(base + "_var_sim.npy", matrix_variance(sim))

            if need_dist:
                np.save(base + "_distcorr.npy",
                        distance_correlation(exp, sim))

            if need_phi:
                np.save(base + "_phi_exp.npy", contact_decay(exp))
                np.save(base + "_phi_sim.npy", contact_decay(sim))

            # =========================
            # COMPARTMENT STRENGTH
            # =========================
            if need_strength_cm:
                print("Compartment strength (CM)")

                np.save(base + "_compstrength_exp.npy",
                        compartment_strength(cm_exp, pc1_exp))
                np.save(base + "_compstrength_sim.npy",
                        compartment_strength(cm_sim, pc1_sim))

            if need_strength_hic:
                print("Compartment strength (Hi-C)")

                np.save(base + "_compstrength_hic_exp.npy",
                        compartment_strength(exp, pc1_exp))
                np.save(base + "_compstrength_hic_sim.npy",
                        compartment_strength(sim, pc1_sim))

            # =========================
            # 🧠 SADDLE (NEW)
            # =========================
            if need_saddle:
                print("Computing saddle plots")

                saddle_exp = compute_saddle(exp, pc1_exp, n_bins=300)
                saddle_sim = compute_saddle(sim, pc1_sim, n_bins=300)

                np.save(base + "_saddle_exp.npy", saddle_exp)
                np.save(base + "_saddle_sim.npy", saddle_sim)

    print("\nAll metrics computed ✅")
    
    # =========================
    # CONFIG FOR PLOTTING SUMMARY
    # =========================
    chromosomes = chrs
    data_dir = f"{save}/metrics/{cell}"  # where you store 
    # =========================
    # STORAGE
    # =========================
    pc1_corr_all = {res: [] for res in resolutions}
    comp_agree_all = {res: [] for res in resolutions}
    matrix_corr_all = {res: [] for res in resolutions}
    variance_exp_all = {res: [] for res in resolutions}
    variance_sim_all = {res: [] for res in resolutions}

    # distance-dependent
    distance_corr = {res: [] for res in resolutions}
    phi_exp_all = {}
    phi_sim_all = {}

    # =========================
    # LOAD METRICS
    # =========================
    for res in resolutions:
        for chr in chromosomes:
            
            base = f"{data_dir}/{cell}_{res}_{chr}"
            
            # skip missing
            if not os.path.isfile(base + "_pc1corr.npy"):
                continue
            
            pc1_corr_all[res].append(np.load(base + "_pc1corr.npy"))
            comp_agree_all[res].append(np.load(base + "_compagree.npy"))
            matrix_corr_all[res].append(np.load(base + "_matrixcorr.npy"))
            
            variance_exp_all[res].append(np.load(base + "_var_exp.npy"))
            variance_sim_all[res].append(np.load(base + "_var_sim.npy"))
            
            distance_corr[res].append(np.load(base + "_distcorr.npy"))
            
            # only load once for plotting curves
            if res not in phi_exp_all:
                phi_exp_all[res] = np.load(base + "_phi_exp.npy")
                phi_sim_all[res] = np.load(base + "_phi_sim.npy")

    # =========================
    # FIGURE
    # =========================
    fig, axes = plt.subplots(2, 3, figsize=(9, 5))
    axes = axes.flatten()

    x_pos = np.arange(len(resolutions))
    labels = [str(r) for r in resolutions]

    # consistent color palette (dark → light with resolution)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(resolutions)))

    # =========================
    # A: PC1 correlation (BAR)
    # =========================
    ax = axes[0]

    means = [np.mean(pc1_corr_all[r]) for r in resolutions]
    stds = [np.std(pc1_corr_all[r]) for r in resolutions]

    ax.bar(x_pos, means, yerr=stds, capsize=4, color=colors)
    ax.set_ylim([0, 1])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("PC1 correlation")
    ax.set_xlabel("Resolution (kb)")
    ax.set_ylabel("Corr(PC1 exp, sim)")

    # =========================
    # B: Compartment agreement (BAR)
    # =========================
    ax = axes[1]

    means = [np.mean(comp_agree_all[r]) for r in resolutions]

    ax.bar(x_pos, means, color=colors)
    ax.set_ylim([0, 1])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Compartment agreement")
    ax.set_xlabel("Resolution (kb)")
    ax.set_ylabel("Fraction matching")

    # =========================
    # C: Matrix correlation (BAR)
    # =========================
    ax = axes[2]

    means = [np.mean(matrix_corr_all[r]) for r in resolutions]

    ax.bar(x_pos, means, color=colors)
    ax.set_ylim([0, 1])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Matrix correlation")
    ax.set_xlabel("Resolution (kb)")
    ax.set_ylabel("Pearson correlation")

    # =========================
    # D: Contact decay φ(d) (Mb)
    # =========================
    ax = axes[3]

    cut = 300

    for i, res in enumerate(resolutions):
        phi_exp = phi_exp_all.get(res)
        phi_sim = phi_sim_all.get(res)
        
        if phi_exp is None:
            continue
        
        x = np.arange(len(phi_exp))
        x_mb = x * res / 1000.0  # convert to Mb
        
        ax.loglog(x_mb[1:-cut], phi_exp[1:-cut],
            color=colors[i], linestyle='-',
            label=f"Exp" if i == 0 else None)
        ax.loglog(x_mb[1:-cut], phi_sim[1:-cut],
                color=colors[i], linestyle='--',
                label=f"Sim" if i == 0 else None)

    ax.set_title("Contact decay φ(d)")
    ax.set_xlabel("Genomic distance (Mb)")  # updated label
    ax.set_ylabel("Contact probability")
    ax.legend(frameon=False ) #,fontsize=8)

    # =========================
    # E: Distance-dependent correlation (Mb)
    # =========================
    ax = axes[4]

    for i, res in enumerate(resolutions):
        curves = distance_corr[res]
        if len(curves) == 0:
            continue
        
        mean_curve = np.nanmean(curves, axis=0)
        x = np.arange(len(mean_curve))
        x_mb = x * res / 1000.0  # convert to Mb
        
        ax.plot(x_mb[:-cut], mean_curve[:-cut], color=colors[i], label=f"{res} kb")

    ax.set_ylim([-1, 1])
    ax.set_xscale("log")
    ax.set_title("Distance-dep. correlation")
    ax.set_xlabel("Distance (Mb)")  # updated label
    ax.set_ylabel("Corr(exp, sim)")
    ax.legend(frameon=False, loc="lower center")

    # =========================
    # F: Variance comparison (GROUPED BAR)
    # =========================
    ax = axes[5]

    mean_exp = [np.mean(variance_exp_all[r]) for r in resolutions]
    mean_sim = [np.mean(variance_sim_all[r]) for r in resolutions]

    std_exp = [np.std(variance_exp_all[r]) for r in resolutions]
    std_sim = [np.std(variance_sim_all[r]) for r in resolutions]

    width = 0.35

    ax.bar(x_pos - width/2, mean_exp, width, yerr=std_exp,
        capsize=4, color=colors, label="Exp")

    ax.bar(x_pos + width/2, mean_sim, width, yerr=std_sim,
        capsize=4, color=colors, alpha=0.5, label="Sim")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Matrix variance")
    ax.set_xlabel("Resolution (kb)")
    ax.set_ylabel("Variance")
    ax.legend(frameon=False)

    # =========================
    # FINAL TOUCHES
    # =========================
    plt.tight_layout()

    out_dir = f'{save}/pca/{cell}'
    os.makedirs(out_dir, exist_ok=True)

    plt.savefig(f"{out_dir}/resolution_summary_{cell}_{chr}.png", dpi=100)
    
    # =========================
    # COMPARTMENT STRENGTH
    # =========================
    data_dir = f"{save}/metrics/{cell}"
    out_dir = f"{save}/pca/{cell}"
    os.makedirs(out_dir, exist_ok=True)

    for chr in chromosomes:

        # =========================
        # LOAD DATA
        # =========================
        hic_exp, hic_sim = [], []
        cm_exp, cm_sim = [], []

        for res in resolutions:

                base = f"{data_dir}/{cell}_{res}_{chr}"

                # Hi-C based
                hic_exp.append(np.load(base + "_compstrength_hic_exp.npy"))
                hic_sim.append(np.load(base + "_compstrength_hic_sim.npy"))

                # Correlation matrix based
                cm_exp.append(np.load(base + "_compstrength_exp.npy"))
                cm_sim.append(np.load(base + "_compstrength_sim.npy"))

        # =========================
        # PLOT
        # =========================
        x = np.arange(len(resolutions))
        width = 0.35

        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(resolutions)))

        fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=False)

        # =========================
        # LEFT: Hi-C
        # =========================
        ax = axes[0]

        ax.bar(x - width/2, hic_exp, width,
                color=colors, label="Exp")

        ax.bar(x + width/2, hic_sim, width,
                color=colors, alpha=0.5, label="Sim")

        ax.set_title("Hi-C based")
        ax.set_xticks(x)
        ax.set_xticklabels(resolutions)
        ax.set_xlabel("Resolution (kb)")
        ax.set_ylabel("Compartment strength")
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.legend(frameon=False)

        # =========================
        # RIGHT: Correlation Matrix
        # =========================
        ax = axes[1]

        ax.bar(x - width/2, cm_exp, width,
                color=colors, label="Exp")

        ax.bar(x + width/2, cm_sim, width,
                color=colors, alpha=0.5, label="Sim")

        ax.set_title("Correlation-based")
        ax.set_xticks(x)
        ax.set_xticklabels(resolutions)
        ax.set_xlabel("Resolution (kb)")
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.legend(frameon=False)

        # =========================
        # FINAL TOUCHES
        # =========================
        plt.suptitle( 
                f"Compartment strength — Cell line {cell.split('.')[0]}, Chr {chr}"
        )
        plt.tight_layout()

        plt.savefig(
        f"{out_dir}/compartment_strength_comparison_{cell}_chr{chr}.png",
        dpi=150
        )
        plt.close()
        
    # =========================
    # SADDLE PLOTS
    # =========================
    metrics_dir = f"{save}/metrics/{cell}"
    out_dir = f"{save}/pca/{cell}"
    os.makedirs(out_dir, exist_ok=True)

    #chr = chromosomes[0]

    # =========================
    # PRELOAD ALL DATA
    # =========================
    saddles_exp = {}
    saddles_sim = {}
    saddles_diff = {}

    global_min = +np.inf
    global_max = -np.inf

    for chr in chromosomes:
        for res in resolutions:

            base = f"{metrics_dir}/{cell}_{res}_{chr}"

            saddle_exp = np.load(base + "_saddle_exp.npy")
            saddle_sim = np.load(base + "_saddle_sim.npy")

            # normalize
            saddle_exp = saddle_exp / saddle_exp.max()
            saddle_sim = saddle_sim / saddle_sim.max()

            # remove diagonal artifact
            np.fill_diagonal(saddle_exp, saddle_exp.mean())
            np.fill_diagonal(saddle_sim, saddle_sim.mean())

            saddle_diff = saddle_sim - saddle_exp

            saddles_exp[res] = saddle_exp
            saddles_sim[res] = saddle_sim
            saddles_diff[res] = saddle_diff

            # track global range (for consistent color scale)
            global_min = min(global_min, saddle_exp.min(), saddle_sim.min())
            global_max = max(global_max, saddle_exp.max(), saddle_sim.max())

        # fixed (cleaner for publication)
        vmin = global_min
        vmax = 0.015
        diff_max = 0.1

        # =========================
        # FIGURE
        # =========================
        n_rows = len(resolutions)
        n_cols = 3

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(8, 2.5 * n_rows)
        )

        # if only one row, fix indexing
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        # =========================
        # PLOT LOOP
        # =========================
        for i, res in enumerate(resolutions):

            # EXP
            im0 = axes[i, 0].imshow(
                saddles_exp[res],
                vmin=vmin,
                vmax=vmax,
                cmap="coolwarm",
                origin="lower"
            )

            # SIM
            im1 = axes[i, 1].imshow(
                saddles_sim[res],
                vmin=vmin,
                vmax=vmax,
                cmap="coolwarm",
                origin="lower"
            )

            # DIFF
            im2 = axes[i, 2].imshow(
                saddles_diff[res],
                vmin=-diff_max,
                vmax=diff_max,
                cmap="bwr",
                origin="lower"
            )

            # row label (resolution)
            axes[i, 0].set_ylabel(f"{res} kb\nPC1 (A → B)")

            # clean axes
            for j in range(3):
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
                
            # axes[i, 0].text(0.05, 0.1, "AA", transform=axes[i,0].transAxes, fontsize=20, color="white")
            # axes[i, 0].text(0.70, 0.75, "BB", transform=axes[i,0].transAxes, fontsize=20, color="white")
            # axes[i, 0].text(0.05, 0.75, "AB", transform=axes[i,0].transAxes, fontsize=20, color="white")
            # axes[i, 0].text(0.70, 0.1, "BA", transform=axes[i,0].transAxes, fontsize=20, color="white")

        # =========================
        # COLUMN TITLES
        # =========================
        axes[0, 0].set_title("Exp")
        axes[0, 1].set_title("Sim")
        axes[0, 2].set_title("Sim − Exp")

        # column label (resolution) — only last row
        for j in range(3):
            axes[-1, j].set_xlabel("PC1 (A → B)")

        # =========================
        # COLORBARS
        # =========================
        # colorbar for Exp + Sim (spans first two columns)
        # cbar1 = fig.colorbar(
        #     im1,
        #     ax=axes[:, :2],
        #     orientation='horizontal',
        #     fraction=0.02,
        #     pad=0.08
        # )
        # cbar1.set_label("Normalized contact")

        # # colorbar for Diff (third column)
        # cbar2 = fig.colorbar(
        #     im2,
        #     ax=axes[:, 2],
        #     orientation='horizontal',
        #     fraction=0.05,
        #     pad=0.08
        # )
        # cbar2.set_label("Δ contact")

        # =========================
        # FINAL TOUCHES
        # =========================
        # plt.tight_layout()

        plt.suptitle( 
            f"Compartment saddle plots — Cell line {cell.split('.')[0]}, Chr {chr}",
        )

        plt.savefig(
            f"{out_dir}/saddle_summary_{cell}_chr{chr}.png",
            dpi=150,
            bbox_inches="tight"
        )
        
        plt.close()
        