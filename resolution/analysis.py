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
import seaborn as sns
from sklearn.preprocessing import normalize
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
import re
from collections import deque
import scipy as sc
import argparse
import random
import fileinput
import itertools
import linecache
import h5py
from itertools import islice
from scipy.spatial import distance 
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from scipy.signal import savgol_filter
from scipy import stats
from scipy import signal
from scipy.optimize import curve_fit
import matplotlib.ticker as ticker
from multiprocessing import Pool, cpu_count
import multiprocessing
from functools import partial
from numpy import linalg as LA
from scipy.stats import entropy
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter
from scipy.fftpack import fft
from scipy.cluster.hierarchy import fclusterdata, fcluster
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from mpl_toolkits.axes_grid1 import make_axes_locatable
from collections import OrderedDict
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

#%matplotlib inline

kBinv=1/sc.constants.R*1000

cndbTools = cndbTools()
cndb_tools = cndbTools

# For the multiprocessing.Pool
num_processes = multiprocessing.cpu_count()

base_folder = sys.argv[1]
save = sys.argv[2]

# load sequence file
sequence_file = sys.argv[3]

with open(sequence_file, "r") as f:
    sequence = [line for line in f if line.strip()]  # ignore empty lines

length_chromosome = len(sequence)
print("Length of the chromosome is", length_chromosome)

snapshot = 20
print("Number of snapshots to be selected for Q_w calculation is", snapshot)


def load_trajectory(filename="traj_0.cndb"):
    """
        load trajectory.cndb file.
    """
    trajectory = cndb_tools.load(filename)
    list_traj = [int(key) for key in trajectory.cndb.keys() if key != 'types']
    list_traj.sort()
    first_snapshot = list_traj[0]
    last_snapshot = list_traj[-1]
    # print("list_traj = ", list_traj)
    print("first_snapshot = ", list_traj[0])
    print("last_snapshot = ", list_traj[-1])
    trajs_xyz = cndb_tools.xyz(frames=[first_snapshot, last_snapshot + 1, 1], XYZ=[0, 1, 2])
    
    return trajs_xyz

def _process_trajectory(filename="traj_0.cndb", key=None, n_beads=10000):
    """
        Load one trajectory.cndb file, or a list of trajectory files,
        and return a single concatenated trajectory array.
    """
    if isinstance(filename, (list, tuple)):
        all_trajs = []
        chrom_seq_dict = None

        for fname in filename:
            result = _process_trajectory(fname, key=key, n_beads=n_beads)
            if result is not None:
                traj_part, chrom_seq_dict = result
                all_trajs.append(traj_part)

        if all_trajs:
            return np.concatenate(all_trajs, axis=0), chrom_seq_dict
        return None

    if os.path.isfile(filename):

        print("Reading trajectory:", filename, "with", n_beads, "beads")

        trajectory = cndb_tools.load(filename)

        list_traj = [int(key) for key in trajectory.cndb.keys() if key != 'types']
        list_traj.sort()

        beadSelection = trajectory.dictChromSeq[key] if key is not None else None

        traj_xyz = np.zeros((len(list_traj), n_beads, 3))

        for count, i in enumerate(list_traj):
            traj_xyz[count] = cndb_tools.xyz(
                frames=[i, i+1, 1],
                beadSelection=beadSelection,
                XYZ=[0, 1, 2]
            )

        return traj_xyz, trajectory.dictChromSeq

def _process_frame(data, mu=3.22, rc=1.78):
    R"""
    Takes a numpy array `data` as input, computes the pairwise distances and the probability matrix for the frame, and returns the probability matrix.
    """
    D = squareform(pdist(data))
    return 0.5 * (1.0 + np.tanh(mu * (rc - D)))

# updated version using vectorization (use self for class)
# It is not normalized: density=False
def _compute_RDP_vectorized(xyz, beadSelection=None, radius=32.0, bins=200):
    R"""
    Calculates the RDP - Radial Distribution Probability. 
    
    Args:
        xyz (:math:`(frames, XYZ)` :class:`numpy.ndarray`, required):
            Array of the 3D position of the frames extracted by using the :code: `xyz()` function. 
        beadSelection (:math:`(beadSelection)` :class:`numpy.ndarray`):
            The index of the beads to be sliced from `xyz` that you want to compute RDP. Usually, you can use the internal selection using the :code: `dictChromSeq['types']` with 'types' been the selection that you want. 
        radius (float, required):
            Radius of the sphere in units of :math:`\sigma` to be considered in the calculations. The radius value should be modified depending on your simulated chromosome length. (Default value = 32.0).
        bins (int, required):
            Number of slices to be considered as spherical shells. (Default value = 200).
                    
    Returns:
        :math:`(N, 1)` :class:`numpy.ndarray`:
            Returns the radius of each spherical shell in units of :math:`\sigma`.
        :math:`(N, 1)` :class:`numpy.ndarray`:
            Returns the RDP - Radial Distribution Probability for each spherical shell.
    """
    
    deltaR = radius/bins                  
    n_frames = xyz.shape[0]
    centroide = np.mean(xyz, axis=1)
    dd = np.sqrt(np.sum((xyz[:,beadSelection,:] - centroide[:, None, :])**2, axis=-1))
    bin_edges = np.arange(0, radius + deltaR + deltaR/2, deltaR)
    g_rdf, _ = np.histogram(dd, bins=bin_edges, density=False)

    # Use bin centers so Rx has exactly the same length as g_rdf
    Rx = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    # g_rdf = g_rdf / (4*np.pi*deltaR*Rx**2) / n_frames
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered in divide')
        g_rdf = g_rdf / (4 * np.pi * deltaR * Rx**2) / n_frames
    
    g_rdf[np.isnan(g_rdf)] = 0.0
    
    return Rx/radius, g_rdf

# 
def compute_RDP(xyz, chrom_seq_dict, output_folder, bins=200, radius=32.0):
    R"""
    Compute the Radial Distribution Probability (RDP)
    """

    for key in chrom_seq_dict:
        r_type, RDP_traj_type = _compute_RDP_vectorized(
            xyz,
            beadSelection=chrom_seq_dict[key],
            radius=radius,
            bins=bins
        )

        string_key = key.decode('utf-8')

        output_filename = os.path.join(output_folder, 'RDP_' + string_key)

        np.savetxt(
            output_filename,
            np.c_[r_type, RDP_traj_type / len(chrom_seq_dict[key])],
            fmt='% 1.5e % 1.5e'
        )
            
def _calc_Q_helper(args):
    R"""
    Internal help function for calc_Q_w
    """
    i, frames, sig = args
    r1 = distance.cdist(frames[i], frames[i], 'euclidean')
    Q = np.zeros(len(frames))

    for j in range(i+1, len(frames)):
        r2 = distance.cdist(frames[j], frames[j], 'euclidean')
        q = np.sum(np.exp((-(r1-r2)**2)/2*sig**2))/len(r1)**2
        Q[j] = q
    return Q

def calc_Q_parallel(frames, sig, num_processes=None):
    R"""
    Calculate contact probabilities of Q_{wolynes}
    """
    if num_processes is None:
        num_processes = cpu_count()
    Q = np.zeros((len(frames), len(frames)))
    with Pool(num_processes) as p:
        results = p.map(_calc_Q_helper, [(i, frames, sig) 
                                         for i in range(len(frames))])
    for i, Q_i in enumerate(results):
        Q[i, i+1:] = Q_i[i+1:]
        Q[i+1:, i] = Q_i[i+1:]
    Q += np.eye(len(Q))
    return Q

def compute_Qw(trajectory, output_folder, num_processes=1):
        R"""
        Calculate contact probabilities of Q_{wolynes}
        """
        file_Q = os.path.join(output_folder, "Q_w")
        
        Q_w = calc_Q_parallel(trajectory,1,num_processes)
        
        np.savetxt(file_Q, Q_w, fmt='% 1.5e')
            
        return(Q_w)

def compute_Orientation_OP(xyz, chrom_start=0, chrom_end=1000, vec_length=4):
    R"""
    Calculate Orientation Order Parameter
    """

    # Gets the vector r_i, i+vec_length and its normal 
    vec_rij = np.subtract(xyz[chrom_start+vec_length:chrom_end], 
                          xyz[chrom_start:chrom_end-vec_length])
    vec_norm = np.linalg.norm(vec_rij, axis=1)
    
    # Dot product between all vector r,r+_vec_length along the genomic separation
    dot_ri_rj = []
    ij = []
    for i, j in itertools.combinations_with_replacement(range(chrom_start, chrom_end-vec_length), 2):
        dot_ri_rj.append(np.dot(vec_rij[i-chrom_start]/vec_norm[i-chrom_start], 
                                vec_rij[j-chrom_start]/vec_norm[j-chrom_start]))
        ij.append(j-i)

    # Sum the dot products for each genomic separation
    d, _ = np.histogram(ij, bins=max(ij)+1, weights=dot_ri_rj)
    d = dict(enumerate(d))
    
    # gets Oij normalized by the number of elements. For example, in a chromosome of length 100, genomic distance 1 has more elements (99) considered than genomic distance 100 (1).
    keys = np.array(list(d.keys())) + 1
    values = np.array(list(d.values())) / (chrom_end - keys)

    # return the computed Oijx, Oijy
    return keys, values

def _calc_OP_parallel(xyz):
    R"""
    Internal help function for compute_Orientation_OP
    """
    Oijx, Oijy = compute_Orientation_OP(xyz, chrom_end=len(xyz))
    return Oijy

def calc_OP_parallel_all(xyz, num_processes=1):
    R"""
    Call for compute_Orientation_OP in parallel
    """
    pool = Pool(num_processes)

    # Compute OP for all trajectories in parallel
    results = pool.map(_calc_OP_parallel, xyz)

    # Combine results into single array
    OP_all = np.vstack(results)

    # average along the columns
    OP_mean = np.mean(OP_all, axis=0)

    # Close multiprocessing pool
    pool.close()
    pool.join()

    return OP_mean

def compute_OP(trajectory, output_folder, num_processes=1):
        R"""
        Calculate Orientation Order Parameter
        """
        file_OP = os.path.join(output_folder, "OP")
        
        if not os.path.isfile(file_OP):
            OP = calc_OP_parallel_all(trajectory, num_processes)
            Oijx, Oijy = compute_Orientation_OP(trajectory[0], chrom_end=len(trajectory[0]))
            np.savetxt(file_OP, np.c_[Oijx, OP], fmt='% 1.5e % 1.5e')
        
        return np.c_[Oijx, OP]

def is_numeric(name):
    try:
        float(name)
        return True
    except ValueError:
        return False


def collect_analysis_folders(base_folder):
    analysis_folders = []

    for runs in os.listdir(base_folder):
        if not runs.startswith("run"):
            continue
        runs_path = os.path.join(base_folder, runs)
        if not os.path.isdir(runs_path):
            continue

        for R_sphere in os.listdir(runs_path):
            if not is_numeric(R_sphere):
                continue
            R_path = os.path.join(runs_path, R_sphere)
            if not os.path.isdir(R_path):
                continue

            for model in ["knotted", "unknotted"]:
                model_path = os.path.join(R_path, model)
                if not os.path.isdir(model_path):
                    continue

                output_path = os.path.join(model_path, "output")
                if not os.path.isdir(output_path):
                    continue

                for equil in os.listdir(output_path):
                    if not is_numeric(equil):
                        continue
                    equil_path = os.path.join(output_path, equil)
                    if not os.path.isdir(equil_path):
                        continue

                    for run1 in os.listdir(equil_path):
                        if not is_numeric(run1):
                            continue
                        run1_path = os.path.join(equil_path, run1)
                        if not os.path.isdir(run1_path):
                            continue

                        for run2 in os.listdir(run1_path):
                            if not is_numeric(run2):
                                continue
                            run2_path = os.path.join(run1_path, run2)
                            if os.path.isdir(run2_path):
                                analysis_folders.append(run2_path)

    return sorted(analysis_folders)

def run_analyse_on_all_outputs(base_folder, n_workers=None):
    folders = collect_analysis_folders(base_folder)

    print(f"Found {len(folders)} folders to analyse")

    if n_workers is None:
        n_workers = max(cpu_count() - 1, 1)

    print(f"Using {n_workers} workers")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(analyse, folder): folder
            for folder in folders
        }

        for future in as_completed(futures):
            folder = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"X Error in {folder}: {e}")
            else:
                print(f"-> Done: {folder}")

def extract_R_sphere_from_output(output_folder):
    """
    Extract R_sphere from a path like:
    .../<runs>/<R_sphere>/<model>/output/...
    """
    parts = os.path.normpath(output_folder).split(os.sep)

    try:
        output_idx = parts.index("output")
        R_sphere = float(parts[output_idx - 2])
    except (ValueError, IndexError):
        raise ValueError(f"Could not extract R_sphere from path:\n{output_folder}")

def analyse(output_folder):
    """
        Analyse opt_0.cndb in output_folder.
    """

    num_processes = multiprocessing.cpu_count()
    print('Number of processors available is ', num_processes)
    
    # Load trajectory .cndb file
    filename = os.path.join(output_folder, "opt_0.cndb")
    trajectory = _process_trajectory(filename)
    
    # Extract R_sphere
    # R_sphere = extract_R_sphere_from_output(output_folder)
    
    # RDP
    # if not os.path.isfile(os.path.join(output_folder, "RDP_A1")):
        # print("\nComputing Radial Distribution Probability (RDP)...")
        #print(f"[RDP] Using R_sphere = {R_sphere} for {output_folder}")
        #compute_RDP(trajectory, output_folder, bins=200) #, radius=R_sphere)
    
    # # Qw
    # if not os.path.isfile(os.path.join(output_folder, "Q_w")):
    #     print("\nComputing contact probabilities of Q_w...")
    #     compute_Qw(trajectory, output_folder, num_processes=num_processes)
    
    # # OP
    # if not os.path.isfile(os.path.join(output_folder, "OP")):
    #     print("\nComputing contact probabilities of OP...")
    #     compute_OP(trajectory, output_folder, num_processes=num_processes)
    #     print("\nComputing Orientation Order Parameter")
            
    return(0)

def run_analysis_in_one_folder(data_folder, save_folder=None):
    """
        Analyse opt_0.cndb in output_folder.
    """
    
    if save_folder is not None:
        save_folder = data_folder

    # ---------------------------------
    # Skip loading trajectory if outputs already exist
    # ---------------------------------
    file_Rg = os.path.join(data_folder, 'Rg')
    file_RDP = os.path.join(data_folder, 'RDP_A1')

    if os.path.isfile(file_Rg) and os.path.isfile(file_RDP):
        print(f"Skipping existing analysis in: {data_folder}")
        return 0

    num_processes = multiprocessing.cpu_count()
    print('Number of processors available is ', num_processes)
    
    # Load trajectory .cndb file
    filename = os.path.join(data_folder, "opt_0.cndb")
    trajectory, chrom_seq_dict = _process_trajectory(filename, n_beads=length_chromosome)

    print("Trajectory loaded with shape:", trajectory.shape)
    
    # Compute Radius of gyration (R_g)
    file_Rg = os.path.join(data_folder, 'Rg')
    if not os.path.isfile(file_Rg):
        print("\nComputing Radius of gyration (R_g)...")
        Rg = cndbTools.compute_RG(trajectory)
        np.savetxt(file_Rg, Rg)
    
    # RDP
    if not os.path.isfile(os.path.join(data_folder, "RDP_A1")):
        print("\nComputing Radial Distribution Probability (RDP)...")
        
        # Extracting maximum Rg
        log_file = os.path.join(data_folder, "output.log")

        rg_values = deque(maxlen=100)  # keeps only the last 100 values

        with open(log_file, "r") as f:
            for line in f:
                if "Rg=" in line:
                    rg = float(line.split("Rg=")[1].split()[0])
                    rg_values.append(rg)

        if not rg_values:
            print("No Rg values found.")
        else:
            max_rg = max(rg_values)
            max_rg = math.ceil(max_rg) + 3
            
        # print(f"[RDP] in {data_folder} for Maximum Rg = {max_rg}")
        compute_RDP(trajectory, chrom_seq_dict, data_folder, bins=200, radius=max_rg)
    
    # Qw
    # if not os.path.isfile(os.path.join(data_folder, "Q_w")):
    # print("\nComputing contact probabilities of Q_w...")
            
    # trajectory shape: (1000, 354, 3)
    # n_frames = trajectory.shape[0]
    # step = max(n_frames // snapshot, 1)
    # traj_subset = trajectory[::step]
    # traj_subset = trajectory[::snapshot]
    
    # print("Subset shape:", traj_subset.shape)
    
    # compute_Qw(traj_subset, data_folder, num_processes=num_processes)
    
    # # OP
    # if not os.path.isfile(os.path.join(output_folder, "OP")):
    #     print("\nComputing contact probabilities of OP...")
    #     compute_OP(trajectory, data_folder, num_processes=num_processes)
    #     print("\nComputing Orientation Order Parameter")
    
    # return(0)


def run_analysis_with_parts(base_folder, save_folder=None):
    """
    Run analysis in `base_folder`.

    If numeric part subfolders exist (e.g. 0, 1, 2, ...),
    join all `opt_0.cndb` trajectories from those parts,
    and save the analysis in the main `base_folder`.
    """

    part_folders = sorted(
        d for d in os.listdir(base_folder)
        if d.isdigit() and os.path.isdir(os.path.join(base_folder, d))
    )

    # ---------------------------------
    # Skip loading trajectories if outputs already exist
    # ---------------------------------
    file_Rg = os.path.join(base_folder, 'Rg')
    file_RDP = os.path.join(base_folder, 'RDP_A1')

    if os.path.isfile(file_Rg) and os.path.isfile(file_RDP):
        print(f"Skipping existing analysis in: {base_folder}")
        return 0

    if not part_folders:
        run_analysis_in_one_folder(base_folder, save_folder)
        return

    print(f"Detected {len(part_folders)} part folders inside {base_folder}")
    print("Joining trajectories from all parts...")

    trajectory_files = []
    for part in part_folders:
        traj_file = os.path.join(base_folder, part, "opt_0.cndb")
        if os.path.isfile(traj_file):
            trajectory_files.append(traj_file)

    if not trajectory_files:
        print("No opt_0.cndb files found in part folders.")
        return

    num_processes = multiprocessing.cpu_count()
    print('Number of processors available is ', num_processes)

    trajectory, chrom_seq_dict = _process_trajectory(
        trajectory_files,
        n_beads=length_chromosome
    )

    print("Joined trajectory loaded with shape:", trajectory.shape)

    file_Rg = os.path.join(base_folder, 'Rg')
    if not os.path.isfile(file_Rg):
        print("\nComputing Radius of gyration (R_g)...")
        Rg = cndbTools.compute_RG(trajectory)
        np.savetxt(file_Rg, Rg)

    if not os.path.isfile(os.path.join(base_folder, "RDP_A1")):
        print("\nComputing Radial Distribution Probability (RDP)...")

        log_file = os.path.join(part_folders and os.path.join(base_folder, part_folders[-1]), "output.log")
        rg_values = deque(maxlen=100)

        if os.path.isfile(log_file):
            with open(log_file, "r") as f:
                for line in f:
                    if "Rg=" in line:
                        rg = float(line.split("Rg=")[1].split()[0])
                        rg_values.append(rg)

        if rg_values:
            max_rg = math.ceil(max(rg_values)) + 3
            compute_RDP(trajectory, chrom_seq_dict, base_folder, bins=200, radius=max_rg)

    # # if not os.path.isfile(os.path.join(base_folder, "Q_w")):
    # print("\nComputing contact probabilities of Q_w...")

    # n_frames = trajectory.shape[0]
    # step = max(n_frames // snapshot, 1)
    # traj_subset = trajectory[::step]
    # traj_subset = trajectory[::snapshot]

    # print("Subset shape:", traj_subset.shape)

    # compute_Qw(traj_subset, base_folder, num_processes=num_processes)

    # return 0

if __name__ == '__main__':
    # run_analyse_on_all_outputs(base_folder)
    run_analysis_with_parts(base_folder, save)