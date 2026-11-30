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

kBinv=1/sc.constants.R*1000

cndbTools = cndbTools()
# End of modules

# base folder with the replicas
folder = sys.argv[1]
# iteration
iteration = sys.argv[2]
# total number of replicas
number_of_replicas = int(sys.argv[3])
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
snapshot = 2000  #10 for Hic # 500  #4000

# For the multiprocessing.Pool
num_processes = multiprocessing.cpu_count()

#
# Load Number_of_replicas trajectories
#
def process_trajectory(i, key=None):
    trajectory = cndbTools.load(folder + '/output_' + str(iteration) 
                                + '_' + str(i) + '/opt_0.cndb')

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
    trajectory = cndbTools.load(folder + '/output_' + str(iteration) 
                                + '_' + str(i) + '/opt_' + str(chro) + '.cndb')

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
def create_sparse_matrix_multi(xyz1, xyz2):
    filename = folder + '/maps' + str(snapshot) + '/sparse' + str(chr1) + '_' + str(chr2) + '.h5'
    
    if not os.path.exists(folder + '/maps' + str(snapshot)):
        os.makedirs(folder + '/maps' + str(snapshot))

    # if not os.path.isfile(filename):
    sparse = _traj2HiC_cdist(xyz1, xyz2)
    
    with h5py.File(filename, 'w') as f:
        f.create_dataset('data',   data=sparse.data)
        f.create_dataset('indptr', data=sparse.indptr)
        f.create_dataset('indices',data=sparse.indices)
        f.attrs['shape'] = sparse.shape
        
    return(sparse)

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

# Class and methods for the knots calculation (minimal rope length)
class SegmentCrossings:
    def __init__(self,r1,r2):
        x1=r1[0]
        x2=r2[0]
        y1=r1[1]
        y2=r2[1]
        if x1!=x2:
            self.xy=True
            #Sort according to x
            #self.start=x1
            #self.end=x2
            if x1<x2:
                self.dir=True
            else:
                self.dir=False
        else:
            self.xy=False
            #Sort according to y
            #self.start=y1
            #self.end=y2
            if y1<y2:
                self.dir=True
            else:
                self.dir=False
        self.crossings=[]

    def addCrossing(self,x,y,ab,sign,ncrossinglabel):
        i=0
        while i<len(self.crossings):
            if self.xy:
                xi=self.crossings[i][0]
                if self.dir:
                    if x<xi:
                        break
                else:
                    if xi<x:
                        break
            else:
                yi=self.crossings[i][1]
                if self.dir:
                    if y<yi:
                        break
                else:
                    if yi<y:
                        break
            i+=1
##            if ncrossinglabel==12 or ncrossinglabel==8:
##                print "crossings.insert",i,(x,y,ab,sign,ncrossinglabel)
        #Insert, sort crossings accordingly (according to distance from the start of the segment)
        self.crossings.insert(i,(x,y,ab,sign,ncrossinglabel))

def macromove1(ablist,signedlabellist):
    i=0
    while i+1<len(ablist):
        matchandremove=False
        startcrossing=signedlabellist[i]
        if True:
            j=i+1
            firstab=ablist[j]
            while j<len(ablist):
                if firstab!=ablist[j]:
                    if startcrossing==signedlabellist[j]:
                        #DEBUG
                        #print "Removing", startcrossing, signedlabellist[j]
                        ablist[i:j]=[]
                        tmplist=signedlabellist[i:j] #Make copy first
                        signedlabellist[i:j]=[] #Remove the crossings
                        for s in tmplist: #Find and remove the partner crossings
                            index=signedlabellist.index(s)
                            signedlabellist.pop(index)
                            ablist.pop(index)
                        matchandremove=True
                        #if i>0:
                        #    i=i-1
                        i=0
                    break
                elif startcrossing==signedlabellist[j]:
                    #DEBUG
                    #print "Removing", startcrossing, signedlabellist[j]
                    ablist[i:j]=[]
                    tmplist=signedlabellist[i:j] #Make copy first
                    signedlabellist[i:j]=[] #Remove the crossings
                    for s in tmplist: #Find and remove the partner crossings
                        index=signedlabellist.index(s)
                        signedlabellist.pop(index)
                        ablist.pop(index)
                    matchandremove=True
                    #if i>0:
                    #    i=i-1
                    i=0
                    break
                j+=1
        if matchandremove:
            pass
        else:
            i+=1

    #If applicable, apply Reidemeister move 1 on first and last crossing
    if len(signedlabellist)>1 and signedlabellist[0]==signedlabellist[-1]:
        signedlabellist.pop()
        signedlabellist.pop(0)
        ablist.pop()
        ablist.pop(0)

def Reidemeister2(ablist,signedlabellist):
#    /\
# ---------- ---->  ---------- Net reduction of two crossings
#  /    \             _____
# /      \           /     \

    i=0
    while i+1<len(ablist):
        #Find adjacent crossings having both 'a' or both 'b'
        matchandremove=False
        if ablist[i]==ablist[i+1]:
            j=i+2
            while j+1<len(ablist):
                if (signedlabellist[i]==signedlabellist[j] and \
                   signedlabellist[i+1]==signedlabellist[j+1]) or \
                    (signedlabellist[i]==signedlabellist[j+1] and \
                   signedlabellist[i+1]==signedlabellist[j]):

                    ablist[j:j+2]=[]
                    ablist[i:i+2]=[]
                    signedlabellist[j:j+2]=[]
                    signedlabellist[i:i+2]=[]
                    matchandremove=True
                    break
                j+=1
        if matchandremove:
            pass
        else:
            i+=1

def Reidemeister3_1(ablist,signedlabellist):
#Find four consecutive undercrossings (or overcrossings) "surrounding" a fifth crossing
#
#     __|_                      |
#    \  | \                     |
#  -----|-----     ---->   -----|----- Net reduction of four crossings
#      \|   \                   |
#       |    \                  |
#       |\    \                 | _____
#       | \    \                | \    \
#
    i=0
    while i+5<len(ablist):
        matchandremove=False
        if ablist[i]==ablist[i+1] and \
           ablist[i]==ablist[i+2] and \
           ablist[i]==ablist[i+3]:
            j=0
            centrallabel=None
            while j<len(ablist):
                if j<i or i+3<j:
                    jnext=j+1
                    if jnext==len(ablist):
                        jnext=0
                    jprev=j-1
                    if jprev<0:
                        jprev=len(ablist)-1
                    if (signedlabellist[i]==signedlabellist[jnext] and \
                       signedlabellist[i+2]==signedlabellist[jprev]) or \
                       (signedlabellist[i+2]==signedlabellist[jnext] and \
                       signedlabellist[i]==signedlabellist[jprev]):
                        if centrallabel is None:
                            centrallabel=signedlabellist[j]
                        elif centrallabel==signedlabellist[j]:
                            matchandremove=True
                            break
                        else:
                            break
                    if (signedlabellist[i+1]==signedlabellist[jnext] and \
                       signedlabellist[i+3]==signedlabellist[jprev]) or \
                       (signedlabellist[i+3]==signedlabellist[jnext] and \
                       signedlabellist[i+1]==signedlabellist[jprev]):
                        if centrallabel is None:
                            centrallabel=signedlabellist[j]
                        elif centrallabel==signedlabellist[j]:
                            matchandremove=True
                            break
                        else:
                            break
                j+=1
        if matchandremove:
            ablist[i:i+4]=[]
            tmplist=signedlabellist[i:i+4]
            signedlabellist[i:i+4]=[]
            for s in tmplist: #Find and remove the partner crossings
                index=signedlabellist.index(s)
                signedlabellist.pop(index)
                ablist.pop(index)
            #if i>0:
            #    i=i-1
        else:
            i+=1

def Reidemeister3_2(ablist,signedlabellist):
#Find three consecutive undercrossings (or overcrossings) "surrounding" a fourth crossing
#WARNING: This method swaps the order of two crossings, so when the crossings are marked with
#cylinders in PyMOL, the knot diagram may not make sense.\
#
#      _|_                      |
#     / | \                     |
#  ------------    ---->   ------------ Net reduction of two crossings
#   /   |   \               ____|____
#  /    |    \             /    |    \
#
    i=0
    while i+4<len(ablist):
        matchandremove=False
        if ablist[i]==ablist[i+1] and \
           ablist[i]==ablist[i+2]:
            j=0
            centrallabel=None
            while j<len(ablist):
                if j<i or i+2<j:
                    jnext=j+1
                    if jnext==len(ablist):
                        jnext=0
                    jprev=j-1
                    if jprev<0:
                        jprev=len(ablist)-1
                    if (signedlabellist[i]==signedlabellist[jnext] and \
                       signedlabellist[i+2]==signedlabellist[jprev]) or \
                       (signedlabellist[i+2]==signedlabellist[jnext] and \
                       signedlabellist[i]==signedlabellist[jprev]):
                        centrallabel=signedlabellist[j]
                        break
                j+=1
            if centrallabel is not None:
                j=0
                while j<len(ablist):
                    if j<i or i+2<j:
                        jnext=j+1
                        if jnext==len(ablist):
                            jnext=0
                        jprev=j-1
                        if jprev<0:
                            jprev=len(ablist)-1
                        if (signedlabellist[i+1]==signedlabellist[jnext] and \
                           centrallabel==signedlabellist[j]):
                            matchandremove=True
                            j1=j
                            j2=jnext
                            break
                        if (signedlabellist[i+1]==signedlabellist[jprev] and \
                           centrallabel==signedlabellist[j]):
                            matchandremove=True
                            j1=j
                            j2=jprev
                            break
                    j+=1
        if matchandremove:
            #Swap order of crossing j1 and crossing j2
            #Delete crossing i+2 and i (and their partners)
            tmp=ablist[j1]
            ablist[j1]=ablist[j2]
            ablist[j2]=tmp
            tmp=signedlabellist[j1]
            signedlabellist[j1]=signedlabellist[j2]
            signedlabellist[j2]=tmp
            ablist.pop(i+2)
            ablist.pop(i)
            tmplist=(signedlabellist[i],signedlabellist[i+2])
            signedlabellist.pop(i+2)
            signedlabellist.pop(i)
            for s in tmplist: #Find and remove the partner crossings
                index=signedlabellist.index(s)
                signedlabellist.pop(index)
                ablist.pop(index)
            #if i>0:
            #    i=i-1
        else:
            i+=1

def Reidemeister3_3(ablist,signedlabellist):
#WARNING: This method swaps the order of two crossings, so when the crossings are marked with
#cylinders in PyMOL, the knot diagram may not make sense.
#Combine Reidemeister move 1 and 3:
#      __                             _
#     /  \                           / \
# ---/--------    ---->    -------------\--  Net reduction of one crossing
#    \    /                        /    /
#     \  /                        /    /
#      \                         /    /
#      /\                       /    /
    i=0
    while i+3<len(ablist):
        matchandremove=False
        if signedlabellist[i]==signedlabellist[i+3] and \
           ablist[i]==ablist[i+1] and \
           ablist[i+2]==ablist[i+3] and \
           signedlabellist[i+1]!=signedlabellist[i+2]:
            j=0
            while j<len(ablist):
                if j<i or i+3<j:
                    jnext=j+1
                    if jnext==len(ablist):
                        jnext=0
                    if (signedlabellist[i+1]==signedlabellist[j] and \
                       signedlabellist[i+2]==signedlabellist[jnext]) or \
                       (signedlabellist[i+2]==signedlabellist[j] and \
                       signedlabellist[i+1]==signedlabellist[jnext]):
                        j1=j
                        j2=jnext
                        matchandremove=True
                        break
                j+=1
        if matchandremove:
            #Swap order of crossing j and crossing jnext
            #Delete crossing i and i+3
            tmp=ablist[j1]
            ablist[j1]=ablist[j2]
            ablist[j2]=tmp
            tmp=signedlabellist[j1]
            signedlabellist[j1]=signedlabellist[j2]
            signedlabellist[j2]=tmp
            ablist.pop(i+3)
            ablist.pop(i)
            signedlabellist.pop(i+3)
            signedlabellist.pop(i)
            #if i>0:
            #    i=i-1
        else:
            i+=1

def getCrossings(backbone):
    crossingsxyz={}
    crossings={}
    N=len(backbone)
    ncrossinglabel=1
    for i in range(N):
        for j in range(N):
            if i<j-1 and j-i!=N-1: #Check intersection of unconnected(not adjacent) segments
                #Without j-i!=N-1, the knot invariants in different projections of some proteins
                #e.g. 1xd3A and 1yveI, are inconsistent (probably not true anymore)
                jnext=j+1
                if jnext==N:
                    jnext=0
                crossingdata=findIntersection(backbone[i],
                                                   backbone[i+1],
                                                   backbone[j],
                                                   backbone[jnext])
                
                
                
                if crossingdata is not None:
                    (x,y,z1,z2,sign)=crossingdata
                    if z1>z2:
                        ab=True #Is above (over crossing)
                        #TODO make this optional?
                        crossingsxyz[ncrossinglabel]=(x,y,z1,z2)
                    else:
                        #obj.extend([SPHERE, x, y, z2, 1])
                        #cmd.load_cgo(obj,'crossing%d_%d' % (j,i))
                        ab=False #Is below (under crossing)
                        #TODO make this optional?
                        crossingsxyz[ncrossinglabel]=(x,y,z2,z1)

                    try:
                        crossings[i].addCrossing(x,y,ab,sign,ncrossinglabel)
                    except KeyError:
                        crossings[i]=SegmentCrossings(backbone[i],backbone[i+1])
                        crossings[i].addCrossing(x,y,ab,sign,ncrossinglabel)

                    try:
                        crossings[j].addCrossing(x,y,not ab,sign,ncrossinglabel)
                    except KeyError:
                        crossings[j]=SegmentCrossings(backbone[j],backbone[jnext])
                        crossings[j].addCrossing(x,y,not ab,sign,ncrossinglabel)

                    ncrossinglabel+=1

    #Automatically perform Reidemeister move 1
    ablist=[]
    signedlabellist=[]
    prevlabel=None
    for i in range(N):
        try:
            clist=crossings[i].crossings
            for x,y,ab,sign,label in clist:
                if ab:
                    abtext='a'
                else:
                    abtext='b'
                if sign==+1:
                    signtext='+'
                else:
                    signtext='-'

                signedlabel=sign*label
                if signedlabel!=prevlabel:
                    ablist.append(abtext)
                    signedlabellist.append(signedlabel)
                    prevlabel=signedlabel
                    #DEBUG
                    #print abtext, signtext, label
                    #
                else:
                    #Complete Reidemeister move 1 by removing the last crossing
                    ablist.pop()
                    signedlabellist.pop()
                    #DEBUG
                    #print 'Ignored via Reidemeister move 1'
                    if len(signedlabellist)>0:
                        prevlabel=signedlabellist[-1]
                    else:
                        prevlabel=None

                if False:
                    axes = [[2.0,0.0,0.0],[0.0,2.0,0.0],[0.0,0.0,2.0]]
                    obj=[]
                    pos = [x,y,0.0]
                    wire_text(obj,plain,pos,'%s%s%s' % (abtext,signtext,label),axes)
                    cmd.load_cgo(obj,'label%d' % i)

        except KeyError:
            pass
    #TODO Check Reidemeister move 1 on first and last crossing

    #Build gauss code, with only most of the "nugatory" crossings removed
    gausscode=[None]*len(ablist)
    for i in range(len(ablist)):
        slabel=signedlabellist[i]
        if slabel>0:
            sign='+'
        else:
            slabel=-slabel
            sign='-'
        gausscode[i]='%s%s%d' % (ablist[i],sign,slabel)

    prev=len(ablist)+1
    while len(ablist)<prev:
        prev=len(ablist)
        #if show_reidcrossings==1:
        #    print "Reidemeister 2"
        Reidemeister2(ablist,signedlabellist)
        macromove1(ablist,signedlabellist)
        Reidemeister3_1(ablist,signedlabellist)
        Reidemeister3_2(ablist,signedlabellist)
        Reidemeister3_3(ablist,signedlabellist)


    #Build gauss code, after Reidemeister moves have been performed
    gausscode=[None]*len(ablist)
    for i in range(len(ablist)):
        slabel=signedlabellist[i]
        if slabel>0:
            sign='+'
        else:
            slabel=-slabel
            sign='-'
        gausscode[i]='%s%s%d' % (ablist[i],sign,slabel)

    return ablist, signedlabellist

def addCrossing(self,x,y,ab,sign,ncrossinglabel):
    i=0
    while i<len(self.crossings):
        if self.xy:
            xi=self.crossings[i][0]
            if self.dir:
                if x<xi:
                    break
            else:
                if xi<x:
                    break
        else:
            yi=self.crossings[i][1]
            if self.dir:
                if y<yi:
                    break
            else:
                if yi<y:
                    break
        i+=1
##            if ncrossinglabel==12 or ncrossinglabel==8:
##                print "crossings.insert",i,(x,y,ab,sign,ncrossinglabel)
    #Insert, sort crossings accordingly (according to distance from the start of the segment)
    self.crossings.insert(i,(x,y,ab,sign,ncrossinglabel))

def findIntersection(r1,r2,r3,r4):
    #Solve for x and y in
    #y=m1*(x-x1)+y1, m1=(y2-y1)/(x2-x1)
    #y=m2*(x-x3)+y3, m2=(y4-y3)/(x4-x3)
    dx1=r2[0]-r1[0]
    dy1=r2[1]-r1[1]
    dx2=r4[0]-r3[0]
    dy2=r4[1]-r3[1]

    #Handle exceptional cases
    #TODO Check that the case when the segment endpoints may coincide is handled properly
    if dx1==0 and dx2==0:
        if r1[0]!=r3[0]:
            return None
        print("Warning: Encountered two overlapping vertical segments! Perturbing one segment...")
        r1[0]+=0.01
        #r3[0]+=0.01
        dx1=r2[0]-r1[0]
        dx2=r4[0]-r3[0] #TODO r3 not modified anymore, so why bother?
    if dy1==0 and dy2==0:
        if r1[1]!=r3[1]:
            return None
        print("Warning: Encountered two overlapping horizontal segments! Perturbing one segment...")
        r1[1]+=0.01
        #r3[1]+=0.01
        dy1=r2[1]-r1[1]
        dy2=r4[1]-r3[1] #TODO r3 not modified anymore, so why bother?
    if dx1==0 and dy2==0:
        x=r1[0]
        y=r3[1]
    elif dy1==0 and dx2==0:
        x=r3[0]
        y=r1[1]
    elif dx1==0:
        x=r1[0]
        y=(x-r3[0])*dy2/dx2+r3[1]
    elif dx2==0:
        x=r3[0]
        y=(x-r1[0])*dy1/dx1+r1[1]
    elif dy1==0:
        y=r1[1]
        x=(y-r3[1])*dx2/dy2+r3[0]
    elif dy2==0:
        y=r3[1]
        x=(y-r1[1])*dx1/dy1+r1[0]
    else:
        m1=dy1/dx1
        m2=dy2/dx2
        #What if the slopes are the same? (parallel segments)
        if m1==m2:
            print("Warning: Encountered two parallel segments!  Perturbing one segment...")
            r1[0]+=0.01
            dx1=r2[0]-r1[0]
            m1=dy1/dx1
        x=(m1*r1[0]-m2*r3[0]+r3[1]-r1[1])/(m1-m2) #TODO reverse roles of x and y for better numerical precision?
        y=m1*(x-r1[0])+r1[1]
        #y=m2*(x-r3[0])+r3[1] #TODO take the average of this with the other one
    #Check that (x,y) lies on the segments for proper intersection
    if isBetween(x,r1[0],r2[0]) and isBetween(y,r1[1],r2[1]):
        if isBetween(x,r3[0],r4[0]) and isBetween(y,r3[1],r4[1]):
            if dx1!=0:
                z1=(r2[2]-r1[2])*(x-r1[0])/dx1+r1[2]
            else:
                z1=(r2[2]-r1[2])*(y-r1[1])/dy1+r1[2]
            if dx2!=0:
                z2=(r4[2]-r3[2])*(x-r3[0])/dx2+r3[2]
            else:
                z2=(r4[2]-r3[2])*(y-r3[1])/dy2+r3[2]
            #Use cross product to get the sign of the crossing
            if dx1*dy2-dx2*dy1>0:
                if z1>z2:
                    sign=-1
                else:
                    sign=+1
            else: #TODO check if cross product is zero
                if z1>z2:
                    sign=+1
                else:
                    sign=-1
            return (x,y,z1,z2,sign)
    return None

def isBetween(x,x1,x2):
    if x1<x2:
        if x1<=x and x<=x2:
            return True
    else: #if x2<x1:
        if x2<=x and x<=x1:
            return True
    return False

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

# Main function            
if __name__ == '__main__':

    print('Number of processors available is ', num_processes)

    print()
    print("Reading trajectories...")
    
    # Read trajectories of iteration with Number_of_replicas
    process_trajectory_partial = partial(_process_trajectory_chr, chro=int(chr1)-1, key=None)
    with multiprocessing.Pool(num_processes) as p:
        trajs_xyz = p.map(process_trajectory_partial, range(1, number_of_replicas+1))
    all_rep = np.vstack(trajs_xyz)
    print('chr', chr1, ' trajectory shape is ', all_rep.shape)

    if chr1 != chr2:
        process_trajectory_partial = partial(_process_trajectory_chr, chro=int(chr2)-1, key=None)
        with multiprocessing.Pool(num_processes) as p:
            trajs_xyz2 = p.map(process_trajectory_partial, range(1, number_of_replicas+1))
        all_rep2 = np.vstack(trajs_xyz2)
    else:
        all_rep2 = all_rep
    print('chr', chr2, ' trajectory shape is ', all_rep2.shape)

    # Compute Radius of gyration (R_g)
    if not os.path.exists(output + '/Rg'):
        os.makedirs(output + '/Rg')
    file_Rg = output + '/Rg/Rg_' + str(chr1)
    if not os.path.isfile(file_Rg):
        print("\nComputing Radius of gyration (R_g)...")
        Rg = cndbTools.compute_RG(all_rep)
        np.savetxt(file_Rg, Rg)

    # # Compute Radial Distribution Probability (RDP)
    # print("\nComputing Radial Distribution Probability (RDP)...")
    # compute_RDP(all_rep, bins=200)

    # Compute Hi-C dense simulation
    # print("\nGenerating the contact probability matrix...")
    # file_dense = output + '/hic_sim_' + str(iteration)+'.dense'
    # if not os.path.isfile(file_dense):
    #     dense_sim = traj2HiC_pdist(all_rep)
    #     np.savetxt(output + '/hic_sim_' + str(iteration)+'.dense', dense_sim)
    
    # print("\nGenerating sparce matrices for chrososomes", chr1, " and ", chr2)
    # create_sparse_matrix_multi(all_rep, all_rep2)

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

    print("Done calculations!")
