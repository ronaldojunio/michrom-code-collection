from OpenMiChroM.Optimization import CustomMiChroMTraining
from OpenMiChroM.CndbTools import cndbTools

# type: ignore
import matplotlib
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import matplotlib.ticker as ticker
import seaborn as sns
import math
import numpy as np
from numpy import linalg as LA
import pandas as pd
from pandas import read_csv
import h5py
# import hdf5plugin
import sys
from pathlib import Path
import glob
from os import path
import os
import re
import argparse
import random
import fileinput
import itertools
import linecache
from itertools import islice
from multiprocessing import Pool
import multiprocessing
from functools import partial
import scipy as sc
from scipy import sparse
from scipy.spatial import distance
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from scipy.signal import savgol_filter
from scipy import stats
from scipy import signal
from scipy.optimize import curve_fit
from scipy.stats import entropy
from scipy.cluster.hierarchy import fclusterdata, fcluster
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter
from scipy.fftpack import fft
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from collections import OrderedDict
# from pyknotid.spacecurves import Knot

# %matplotlib inline

kBinv = 1 / sc.constants.R * 1000

cndbTools = cndbTools()

def load_trajectory(filename, snapshot=1, key=None):
    trajectory = cndbTools.load(filename)

    list_traj = [int(key) for key in trajectory.cndb.keys() if not key == "types"]
    list_traj.sort()
    first_snapshot = list_traj[0]
    last_snapshot = list_traj[-1]

    print(trajectory)
    # print(first_snapshot, last_snapshot)

    if not key == None:
        beadSelection = trajectory.dictChromSeq[key]
    else:
        beadSelection = None

    trajs_xyz = cndbTools.xyz(
        frames=[first_snapshot, last_snapshot + 1, snapshot],
        beadSelection=beadSelection,
        XYZ=[0, 1, 2],
    )

    return trajs_xyz


#  Calculate Orientation Order Parameter
def compute_Orientation_OP(xyz, chrom_start=0, chrom_end=1000, vec_length=4):

    # Gets the vector r_i, i+vec_length and its normal
    vec_rij = np.subtract(
        xyz[chrom_start + vec_length : chrom_end],
        xyz[chrom_start : chrom_end - vec_length],
    )
    vec_norm = np.linalg.norm(vec_rij, axis=1)

    # Dot product between all vector r,r+_vec_length along the genomic separation
    dot_ri_rj = []
    ij = []
    for i, j in itertools.combinations_with_replacement(
        range(chrom_start, chrom_end - vec_length), 2
    ):
        dot_ri_rj.append(
            np.dot(
                vec_rij[i - chrom_start] / vec_norm[i - chrom_start],
                vec_rij[j - chrom_start] / vec_norm[j - chrom_start],
            )
        )
        ij.append(j - i)

    # Sum the dot products for each genomic separation
    d, _ = np.histogram(ij, bins=max(ij) + 1, weights=dot_ri_rj)
    d = dict(enumerate(d))

    # gets Oij normalized by the number of elements. For example, in a chromosome of length 100, genomic distance 1 has more elements (99) considered than genomic distance 100 (1).
    keys = np.array(list(d.keys())) + 1
    values = np.array(list(d.values())) / (chrom_end - keys)

    # return the computed Oijx, Oijy
    return keys, values


# Internal help function for compute_Orientation_OP
def _calc_OP_parallel(XYZ):
    chrom_end = int(len(XYZ) * 1.0)
    Oijx, Oijy = compute_Orientation_OP(XYZ, chrom_end=chrom_end)
    print("chrom_end = ", chrom_end)
    return Oijy


# Call for compute_Orientation_OP in parallel
def calc_OP_parallel_all(all_rep, num_processes):
    pool = Pool(num_processes)

    # Compute OP for all trajectories in parallel
    results = pool.map(_calc_OP_parallel, all_rep)

    # Combine results into single array
    OP_all = np.vstack(results)

    # average along the columns
    OP_mean = np.mean(OP_all, axis=0)

    # Close multiprocessing pool
    pool.close()
    pool.join()

    return OP_mean


def _butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = fs//2
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def _butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = _butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


def compute_FFT_from_Oij(Oijy,lowcut=1, highcut=500, order=5):

    N=np.shape(Oijy)[0]
    y = _butter_bandpass_filter(Oijy, lowcut, highcut, N, order=5)
    xf = np.linspace(1, N//2 , N//2)
    yf=fft(y)/len(y)
    
    return (xf[0:N//2]-1)/N,np.abs(yf[0:N//2])

# Main function            
if __name__ == '__main__':

    # base folder with the replicas
    folder = sys.argv[1]
    iteration = sys.argv[2]
    num_processes = int(sys.argv[3])
    
    # input folder
    input = folder + "/output/" + str(iteration)
    
    # analysis output folder
    output = folder + "/analysis/"

    # Create data output/analysis folder
    if not os.path.exists(output):
        os.mkdir(output)

    # Quenching parameters
    Tstart = 1.8
    Tend = 0.2
    Tstep = 5.0 * (Tstart - Tend) * 10 ** (-5)
    n_blocks = int((Tstart - Tend) / Tstep + 0.5)

    # Taking the floor value of how many multiples of the saving frequency.
    snapshot = n_blocks // 100 // 2
    print("Snapshot", snapshot)

    # num_processes = multiprocessing.cpu_count()
    print("Number of processors available is ", num_processes)

    file_traj = input + "/opt_0.cndb"
    print("Reading trajectories from file", file_traj)

    trajs_xyz = load_trajectory(file_traj, snapshot)

    print("Trajectory shape: ", trajs_xyz.shape)
    
    # Extract potential energy from the output.log file
    file_potential = input + "/output.log"
    file_potential_out = output + "/Etotal_" + str(iteration)
    if not os.path.isfile(file_potential_out):
        # Read the input file, process, and write to the output file in one go
        with open(file_potential, 'r') as infile, open(file_potential_out, 'w') as outfile:
            outfile.writelines(re.sub(r'pot=', '', line.split()[7]) + '\n' 
                            for line in infile if 'pot' in line and len(line.split()) >= 8)

    # Compute Radius of gyration (R_g)
    file_Rg = output + "/Rg_" + str(iteration)
    if not os.path.isfile(file_Rg):
        print("\nComputing Radius of gyration (R_g)...")
        Rg = cndbTools.compute_RG(trajs_xyz)
        np.savetxt(file_Rg, Rg)
    
    # Calculate Orientation Order Parameter. NOTE: Last 5 only
    file_OP = output + '/OP_' + str(iteration)
    if not os.path.isfile(file_OP):
        print("\nComputing Orientation Order Parameter")
        OP = calc_OP_parallel_all(trajs_xyz[-2:], num_processes)
        Oijx = np.linspace(1, len(OP), len(OP), dtype=int)
        np.savetxt(file_OP, np.c_[Oijx, OP], fmt='% d % 1.5e')
    
    