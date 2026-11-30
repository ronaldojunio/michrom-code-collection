# #
#   Analysis
#
# Compute Radius of gyration (R_g)
# Compute Radial Distribution Probability (RDP)
# Compute Hi-C dense simulation
# Compute contact probabilities of Q_{wolynes}
# Compute Orientation Order Parameter (Orientation OP)
# Calculate knots (minimal rope length)
# Calculate knots (Alexander polynomial)
# #

import sys

# Minimal rope length code
sys.path.append('/path/to/home/apps/scripts')
import minimal_rope

# Load the required modules (maybe to much :-)
from OpenMiChroM.Optimization import CustomMiChroMTraining 
from OpenMiChroM.CndbTools import cndbTools

import matplotlib
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import normalize
import math
import numpy as np
import pandas as pd
from pandas import read_csv
import h5py
import hdf5plugin  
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
from scipy.sparse  import csr_matrix
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from scipy import stats
from scipy import signal
from scipy.optimize import curve_fit
import matplotlib.ticker as ticker
from multiprocessing import Pool, cpu_count
import multiprocessing
from functools import partial
from numpy import linalg as LA
from scipy.signal import butter, lfilter
from scipy.fftpack import fft
from collections import OrderedDict
from pyknotid.spacecurves import Knot
import time
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


kBinv=1/sc.constants.R*1000

cndbTools = cndbTools()
# End of modules

# base folder with the replicas
folder = sys.argv[1]
# iteration
iteration = int(sys.argv[2])
# total number of replicas
number_of_replica = int(sys.argv[3])
# analysis output folder
output = sys.argv[4]

# chromosomes to analyse
chr1 = sys.argv[5]
chr2 = sys.argv[6]

if not chr2:
    chr2 = chr1

# crosslink parameteres
mu=3.22
rc=1.78

# Trajectory snapshot to read 
snapshot = 1  #10 for Hic # 500  #4000

# For the multiprocessing.Pool
num_processes = multiprocessing.cpu_count()

#
# Load Number_of_replicas trajectories
#
def process_trajectory(i, key=None):
    trajectory = cndbTools.load(folder + '/output_' + str(iteration) 
                                + '_' + str(i) + '/opt_0.cndb')
    print(f'Reading trajectory {str(i)}, {trajectory}')
    list_traj = [int(key) for key in trajectory.cndb.keys() 
                    if not key == 'types']
    list_traj.sort()
    first_snapshot = list_traj[0]
    last_snapshot  = list_traj[-1]

    if not key == None:
        beadSelection = trajectory.dictChromSeq[key]
    else:
        beadSelection = None

    trajs_xyz = cndbTools.xyz(frames=[first_snapshot, last_snapshot+1, snapshot], 
                              beadSelection=beadSelection,
                              XYZ=[0,1,2])
    
    return trajs_xyz

def _process_trajectory_chr(i, chro=0, key=None):
    trajectory = cndbTools.load(folder + '/output_0_' + str(i) + '/opt_' + str(chro) + '.cndb')

    print("Reading", i, "trajectory:", trajectory)
    
    list_traj = [int(key) for key in trajectory.cndb.keys() 
                    if not key == 'types']
    list_traj.sort()
    first_snapshot = list_traj[0]
    last_snapshot  = list_traj[-1]
        
    beadSelection = trajectory.dictChromSeq[key] if key is not None else None

    trajs_xyz = cndbTools.xyz(frames=[first_snapshot, last_snapshot+1, snapshot], 
                              beadSelection=beadSelection,
                              XYZ=[0,1,2])
    
    return trajs_xyz

# Takes a numpy array `data` as input, computes the pairwise distances and the probability matrix for the frame, and returns the probability matrix.
def _process_frame(data, mu=3.22, rc=1.78):
    D = squareform(pdist(data))
    return 0.5 * (1.0 + np.tanh(mu * (rc - D)))

# For the OpenMiChroM module use self
# def traj2HiC_pdist(self, xyz, mu=3.22, rc=1.78):
def traj2HiC_pdist(xyz, mu=3.22, rc=1.78):
        R"""
        Calculates the *in silico* Hi-C maps (contact probability matrix) using a chromatin dynamics trajectory.   
        
        The parameters :math:`\mu` (mu) and rc are part of the probability of crosslink function :math:`f(r_{i,j}) = \frac{1}{2}\left( 1 + tanh\left[\mu(r_c - r_{i,j}\right] \right)`, where :math:`r_{i,j}` is the spatial distance between loci (beads) *i* and *j*.
        
        Args:

            mu (float, required):
                Parameter in the probability of crosslink function. (Default value = 3.22).
            rc (float, required):
                Parameter in the probability of crosslink function, :math:`f(rc) = 0.5`. (Default value = 1.78).
        
         Returns:
            :math:`(N, N)` :class:`numpy.ndarray`:
                Returns the *in silico* Hi-C maps (contact probability matrix).
        """
        num_processes = multiprocessing.cpu_count()
        size = len(xyz[0])
        P = np.zeros((size, size))
        Ntotal = 0
    
        with multiprocessing.Pool(num_processes) as p:
            process_frame_partial = partial(_process_frame, mu=mu, rc=rc)
            for Pframe in p.imap(process_frame_partial, xyz): #chunksize=100
                P += Pframe
                Ntotal += 1
                
        return P / Ntotal

# Takes two numpy arrays `data` as input, computes the pairwise distances and the probability matrix between them, and returns the probability matrix.
def _process_frame_cdist(xyz, mu=3.22, rc=1.78):
    D = distance.cdist(xyz[0], xyz[1], 'euclidean')
    return 0.5 * (1.0 + np.tanh(mu * (rc - D)))

# Convert trajectory of chromosome to sparce contact matrix
def _traj2HiC_cdist(xyz1, xyz2, mu=3.22, rc=1.78):
    size = (len(xyz1[0]), len(xyz2[0]))
    P = np.zeros(size)
    Ntotal = 0

    with multiprocessing.Pool(num_processes) as p:
        process_frame_partial = partial(_process_frame_cdist, mu=mu, rc=rc)
        for Pframe in p.imap(process_frame_partial, zip(xyz1, xyz2)):
            P += Pframe
            # Ntotal += 1
        Ntotal = xyz1.shape[0]
    print("Ntotal is", Ntotal, " and P.shape is", P.shape)
    return csr_matrix(P / Ntotal)
    
# Create sparse matrix for a multichain chromosomes
def create_sparse_matrix_multi(xyz1, xyz2, i=0):
    # tmp_folder = folder + '/maps' + str(snapshot) + '_' + str(iteration)
    filename =  output + '/sparse' + str(chr1) + '_' + str(chr2) + '_' + str(i) + '.h5'
    
    if not os.path.exists(output):
        os.makedirs(output)

    # if not os.path.isfile(filename):
    sparse = _traj2HiC_cdist(xyz1, xyz2)
    
    with h5py.File(filename, 'w') as f:
        f.create_dataset('data',   data=sparse.data)
        f.create_dataset('indptr', data=sparse.indptr)
        f.create_dataset('indices',data=sparse.indices)
        f.attrs['shape'] = sparse.shape
        
    return(sparse)

# concatenate sparse matrix for a multichain chromosomes
def concatenate_sparse_matrix_multi(chr1, chr2, chunck=1):
    start = time.time()
    # outfolder = folder + '/maps'+ str(snapshot)
    if not os.path.exists(output):
        os.makedirs(output)
    
    sparseCount = 0
    
    for i in range(chunck):
        filename =  output + '/sparse' + str(chr1) + '_' + str(chr2) + '_' + str(i) + '.h5'
        
        print('Opening', filename)
        checkpoint = time.time()
        if os.path.isfile(filename):
            with h5py.File(filename, 'r') as file1:
                matrix = csr_matrix((file1['data'][:],
                                     file1['indices'][:], 
                                     file1['indptr'][:]), 
                                     file1.attrs['shape'])
            if i == 0:
                sparse = matrix
            else:
                sparse += matrix
            sparseCount += 1
                
            print('Done in {0:.3f} sec'.format(time.time()-checkpoint))
        else:
            print(filename, "doesnt exist!")
    
    if sparseCount:
        filename = output + '/sparse' + str(chr1) + '_' + str(chr2) + '.h5'
        print('Saving final sparse matrix', filename)
        with h5py.File(filename, 'w') as f:
            f.create_dataset('data',data=sparse.data)
            f.create_dataset('indptr',data=sparse.indptr)
            f.create_dataset('indices',data=sparse.indices)
            f.attrs['shape'] = sparse.shape

        print('Finished in {0:.3f} sec!'.format(time.time()-start), flush=True)
        
    return(sparseCount)

# updated version using vectorization (use self for class)
# It is not normalized: density=False
def _compute_RDP_vectorized(xyz, beadSelection=None, radius=20.0, bins=200):
    R"""
    Calculates the RDP - Radial Distribution Probability. 
    
    Args:
        xyz (:math:`(frames, XYZ)` :class:`numpy.ndarray`, required):
            Array of the 3D position of the frames extracted by using the :code: `xyz()` function. 
        beadSelection (:math:`(beadSelection)` :class:`numpy.ndarray`):
            The index of the beads to be sliced from `xyz` that you want to compute RDP. Usually, you can use the internal selection using the :code: `dictChromSeq['types']` with 'types' been the selection that you want. 
        radius (float, required):
            Radius of the sphere in units of :math:`\sigma` to be considered in the calculations. The radius value should be modified depending on your simulated chromosome length. (Default value = 20.0).
        bins (int, required):
            Number of slices to be considered as spherical shells. (Default value = 200).
                    
    Returns:
        :math:`(N, 1)` :class:`numpy.ndarray`:
            Returns the radius of each spherical shell in units of :math:`\sigma`.
        :math:`(N, 1)` :class:`numpy.ndarray`:
            Returns the RDP - Radial Distribution Probability for each spherical shell.
    """

    # deltaR = radius/bins                  
    # n_frames = xyz.shape[0]
    # centroide = np.mean(xyz, axis=1)
    # dd = np.sqrt(np.sum((xyz - centroide[:, None, :])**2, axis=-1))
    # g_rdf, _ = np.histogram(dd, bins=np.arange(0, radius+deltaR, deltaR), density=False)
    # Rx = np.arange(0, radius+deltaR, deltaR)[:-1] + deltaR/2
    # g_rdf = g_rdf / (4*np.pi*deltaR*Rx**2) / n_frames
    # return Rx, g_rdf
    
    deltaR = radius/bins                  
    n_frames = xyz.shape[0]
    centroide = np.mean(xyz, axis=1)
    dd = np.sqrt(np.sum((xyz[:,beadSelection,:] - centroide[:, None, :])**2, axis=-1))
    g_rdf, _ = np.histogram(dd, bins=np.arange(0, radius+deltaR+deltaR/2, deltaR), density=False)
    Rx = np.arange(0, radius+deltaR, deltaR) #- deltaR/2
    g_rdf = g_rdf / (4*np.pi*deltaR*Rx**2) / n_frames
    g_rdf[np.isnan(g_rdf)] = 0.0
    g_rdf[np.isinf(g_rdf)] = 0.0
    
    return Rx/radius, g_rdf

# Radial Distribution Probability (RDP) 
def compute_RDP(xyz, bins=200):
    # Get the keys first
    trajectory = cndbTools.load(folder + '/output_' + str(iteration) 
                                + '_1/opt_0.cndb')
    print(trajectory)
    
    radius = (1.2*len(xyz[0]) * (1.0/2.)**3 / 0.1 )**(1./3)
    print(radius)
    
    for key in trajectory.uniqueChromSeq:
        print("Computing RDP of type", key)
        
        # process_trajectory_partial = partial(process_trajectory, key=key)
        # with multiprocessing.Pool(num_processes) as p:
        #     traj_type = p.map(process_trajectory_partial, range(1, number_of_replicas+1))
        
        # all_rep = np.vstack(traj_type)
        r_type, RDP_traj_type = _compute_RDP_vectorized(xyz, 
                                                        beadSelection=trajectory.dictChromSeq[key],radius=radius, bins=bins)
        
        np.savetxt(output + '/RDP_' + key + '_' + str(iteration), 
                   np.c_[r_type, RDP_traj_type/len(trajectory.dictChromSeq[key])], fmt='% 1.5e % 1.5e')

def compute_RDP_multi(xyz, bins=200):
    # Get the keys first
    chro=int(int(chr1)-1)
    trajectory = cndbTools.load(folder + '/output_' + str(iteration) 
                                + '_1/opt_' + str(chro) + '.cndb')
    print(trajectory)
    
    radius = (1.2*len(xyz[0]) * (1.0/2.)**3 / 0.1 )**(1./3)
    print("Radius of chromosome ", chr1, "is ", radius)
    
    if not os.path.exists(output + '/RDP'):
        os.makedirs(output + '/RDP')
    
    for key in trajectory.uniqueChromSeq:
        print("Computing RDP of type", key)
        
        # process_trajectory_partial = partial(process_trajectory, key=key)
        # with multiprocessing.Pool(num_processes) as p:
        #     traj_type = p.map(process_trajectory_partial, range(1, number_of_replicas+1))
        
        # all_rep = np.vstack(traj_type)
        r_type, RDP_traj_type = _compute_RDP_vectorized(xyz, 
                                                        beadSelection=trajectory.dictChromSeq[key],radius=radius, bins=bins)
        decode_key = key.decode()
        np.savetxt(output + '/RDP/RDP_' + decode_key + '_' + str(chr1), 
                   np.c_[r_type, RDP_traj_type/len(trajectory.dictChromSeq[key])], fmt='% 1.5e % 1.5e')
        
# Internal help function for calc_Q_w
def _calc_Q_helper(args):
    i, frames, sig = args
    r1 = distance.cdist(frames[i], frames[i], 'euclidean')
    Q = np.zeros(len(frames))

    for j in range(i+1, len(frames)):
        r2 = distance.cdist(frames[j], frames[j], 'euclidean')
        q = np.sum(np.exp((-(r1-r2)**2)/2*sig**2))/len(r1)**2
        Q[j] = q
    return Q

# Calculate contact probabilities of Q_{wolynes}
def calc_Q_parallel(frames, sig, num_processes=None):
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

#  Calculate Orientation Order Parameter
def compute_Orientation_OP(xyz, chrom_start=0, chrom_end=1000, vec_length=4):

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

# Internal help function for compute_Orientation_OP
def _calc_OP_parallel(XYZ):
    Oijx, Oijy = compute_Orientation_OP(XYZ, chrom_end=len(XYZ))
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

def analyze_minimal_rope_length(state):
    ablist, signedlabellist = getCrossings(state)
    return np.array(signedlabellist)

# Call for minimal rope length in parallel
def calc_rope_parallel(all_rep, num_processes):

    # num_processes = multiprocessing.cpu_count()

    pool = Pool(num_processes)

    # Compute OP for all trajectories in parallel
    results = pool.map(analyze_minimal_rope_length, all_rep)

    # Combine results into single list
    rope = [int(x.size/2) for x in results]

    # Close multiprocessing pool
    pool.close()
    pool.join()

    return rope
# END Class and methods for the knots calculation

# internal helper for alexander
def _analyze_alexander(structure):
    k = Knot(structure, verbose=False)
    return k.alexander_polynomial()

# internal helper for identify
def _analyze_crossings(structure):
    k = Knot(structure, verbose=False)
    return len(k.identify())
    
# Call for the Alexander polynomial
def calc_alexander_algorithm_parallel(all_rep, num_processes):
    pool = Pool(num_processes)
    alexander = pool.map(_analyze_alexander, all_rep)
    return alexander

# Call for the crossings analysis
def calc_crossings_parallel(all_rep, num_processes):
    pool = Pool(num_processes)
    crossings = pool.map(_analyze_crossings, all_rep)
    return crossings

# read trajectories in a range of replicas
def read_trajectories(chromosome):
    
    # Read trajectories of iteration with Number_of_replicas
    process_trajectory_partial = partial(_process_trajectory_chr, chro=int(chromosome)-1, key=None)
    
    initial_replica = 1 + int(iteration*number_of_replicas)
    final_replica = initial_replica + number_of_replicas #if iteration else initial_replica + number_of_replicas + 1
    
    with multiprocessing.Pool(num_processes) as p:
        trajs_xyz = p.map(process_trajectory_partial, range(initial_replica, final_replica))
    # all_rep = np.vstack(trajs_xyz)
    
    # return all replicas stacked
    return np.vstack(trajs_xyz)

# Main function            
if __name__ == '__main__':

    start_time = time.time()
    
    print('Number of processors available is ', num_processes)

    print()
    print("Reading trajectories...")
    
    # # single chain
    # process_trajectory_partial = partial(process_trajectory, key=None)
    # with multiprocessing.Pool(num_processes) as p:
    #     trajs_xyz = p.map(process_trajectory_partial, range(1, number_of_replicas+1))
    # all_rep = np.vstack(trajs_xyz)
    # print('Trajectory/all_rep shape is ', all_rep.shape)
    
    # multiple chains
    # all_rep = read_trajectories(chr1)
    # print('chr', chr1, ' trajectory shape is ', all_rep.shape)
    
    # if chr1 != chr2:
    #     all_rep2 = read_trajectories(chr2)
    # else:
    #     all_rep2 = all_rep
    # print('chr', chr2, ' trajectory shape is ', all_rep2.shape)

    # # Compute Radius of gyration (R_g)
    # if not os.path.exists(output + '/Rg'):
    #     os.makedirs(output + '/Rg')
    # file_Rg = output + '/Rg/Rg_' + str(chr1)
    # if not os.path.isfile(file_Rg):
        # print("\nComputing Radius of gyration (R_g)...")
        # Rg = cndbTools.compute_RG(all_rep)
        # np.savetxt(file_Rg, Rg)

    # Compute Radial Distribution Probability (RDP)
    # print("\nComputing Radial Distribution Probability (RDP)...")
    # compute_RDP_multi(all_rep, bins=200)

    # Compute Hi-C dense simulation
    # print("\nGenerating the contact probability matrix...")
    # file_dense = output + '/hic_sim_' + str(iteration)+'.dense'
    # if not os.path.isfile(file_dense):
    #     dense_sim = traj2HiC_pdist(all_rep)
    #     np.savetxt(output + '/hic_sim_' + str(iteration)+'.dense', dense_sim)
    
    print("\nGenerating sparce matrices for chrososomes", chr1, " and ", chr2)
    # single chain and breaking in 9 chunks for analysis
    # divide = 32
    # chunck = int(number_of_replicas/divide) 
    # print("Dividing in ", chunck, "chuncks")
    # for i in range(0,chunck):
    #     print("Chunck", i)
    #     process_trajectory_partial = partial(process_trajectory, key=None)
    #     with multiprocessing.Pool(num_processes) as p:
    #         initial = 1 + i*divide
    #         final = (i+1)*divide
    #         trajs_xyz = p.map(process_trajectory_partial, range(initial, final+1))
    #     all_rep = np.vstack(trajs_xyz)
    #     print('Trajectory/all_rep shape is ', all_rep.shape)
    #     if chr1 == chr2:
    #         all_rep2 = all_rep
    #     create_sparse_matrix_multi(all_rep, all_rep2, i)
    
    # Create sparce map for just one replica
    i = number_of_replica
    trajs_xyz = process_trajectory(i)
    all_rep = trajs_xyz
    print('Trajectory/all_rep shape is ', all_rep.shape)
    if chr1 == chr2:
        all_rep2 = all_rep
    create_sparse_matrix_multi(all_rep, all_rep2, i)
    
    # chunck = int(number_of_replicas) 
    # print("Dividing in ", chunck, "chuncks")
    # # for i in range(chunck):
    # initial = chunck + 1
    # final = chunck * 2
    # for i in range(initial, final+1):
    #     trajs_xyz = process_trajectory(i)
    #     all_rep = trajs_xyz
    #     print('Trajectory/all_rep shape is ', all_rep.shape)
    #     if chr1 == chr2:
    #         all_rep2 = all_rep
    #     create_sparse_matrix_multi(all_rep, all_rep2, i)
    
    # print("\nConcatenating sparce matrices for chrososomes", chr1, " and ", chr2)
    # concatenate_sparse_matrix_multi(chr1, chr2, chunck)

    # Calculate contact probabilities of Q_{wolynes}
    # file_Q = output + '/Q_w_' + str(iteration)
    # if not os.path.isfile(file_Q):
    #     print("\nComputing the contact probabilities of Q_w")
    #     Q_w = calc_Q_parallel(all_rep,1,num_processes)
    #     np.savetxt(file_Q, Q_w, fmt='% 1.5e')

    # # Calculate Orientation Order Parameter
    # file_OP = output + '/OP_' + str(iteration)
    # if not os.path.isfile(file_OP):
    #     print("\nComputing Orientation Order Parameter")
    #     OP = calc_OP_parallel_all(all_rep, num_processes)
    #     Oijx, Oijy = compute_Orientation_OP(all_rep[0], chrom_end=len(all_rep[0]))
    #     np.savetxt(file_OP, np.c_[Oijx, OP], fmt='% 1.5e % 1.5e')

    # # Calculate knots (minimal rope length)
    # file_rope = output + '/rope_' + str(iteration)
    # if not os.path.isfile(file_rope):
    #     print("\nComputing knots (minimal rope length)")
    #     rope = calc_rope_parallel(all_rep, num_processes)
    #     np.savetxt(file_rope, rope, fmt='%d')

    # # Calculate knots (Alexander polynomial)
    # file_alexander = output + '/alexander_' + str(iteration)
    # # file_crossings = output + '/crossings_' + str(iteration)
    # if not os.path.isfile(file_alexander):
    #     print("\nComputing knots (Alexander polynomial)")
    #     alexander = calc_alexander_algorithm_parallel(all_rep, num_processes)
    #     np.savetxt(file_alexander, alexander, fmt='%d')

    #     # crossings = calc_crossings_parallel(all_rep, num_processes)
    #     # np.savetxt(file_crossings, crossings, fmt='%d')

    # Show elapsed time
    hours, remainder = divmod(time.time() - start_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Done calculations in : {int(hours)}:{int(minutes)}:{seconds:.4f}")
    