import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import normalize
import math
import numpy as np
import pandas as pd
from numpy import linalg as LA
from concurrent.futures import ProcessPoolExecutor
import os


def getHiC(filename):
    allmap = np.loadtxt(filename)

    r = np.triu(allmap, k=1)
    r[np.isnan(r)] = 0.0
    r[np.isinf(r)] = 0.0
    r = normalize(r, axis=1, norm='max')
    r = r+r.T + np.diag(np.ones(len(r)))

    diag_means = [np.mean(np.diag(r, k=i)) for i in range(np.shape(r)[0])]
    diag_std = [np.std(np.diag(r, k=i)) for i in range(np.shape(r)[0])]

    scale1 = np.array(diag_means)
    error = np.array(diag_std)

    scale = scale1/np.max(scale1)

    return r , scale, error

def flat_matrix(C1):

    import warnings
    warnings.filterwarnings('ignore')
    warnings.simplefilter('ignore')

    C1[np.isinf(C1)]= 0.0
    C1[np.isnan(C1)]= 0.0
    MC1 = np.zeros(np.shape(C1))
    for i in range(0,np.shape(C1)[0]):
        MC1+= np.diagflat(np.diag(C1,k=i)/np.nanmean(np.diag(C1,k=i)),i)
    MC1=MC1.T+np.triu(MC1,1)
    MC1[np.isnan(MC1)] = 0.0
    dC1 = pd.DataFrame(MC1)

    return dC1

def normalize_matrix(matrix, min_val=-1, max_val=1):
    matrix_min = np.min(matrix)
    matrix_max = np.max(matrix)

    # Calculate the range of values in the matrix
    value_range = matrix_max - matrix_min

    # Normalize the matrix between the specified boundaries
    normalized_matrix = min_val + ((matrix - matrix_min) / value_range) * (max_val - min_val)

    return normalized_matrix

# normalize hic.dense matrix
def max_norm_matrix(dense):

    dense[np.isinf(dense)]= 0.0
    dense[np.isnan(dense)]= 0.0

    print("Maximum value: ", dense.max())

    np.fill_diagonal(dense,0.0)
    dense=np.triu(dense, k=-np.shape(dense)[0])

    dense = normalize(dense, axis=0, norm='max')
    # dense=dense+np.transpose(dense)

    np.fill_diagonal(dense,1.0)
    return dense

#
# Flat matrix
#
def process_diagonal(C1, i):
    diag_values = np.diag(C1, k=i)
    mean_diag = np.nanmean(diag_values)
    if mean_diag != 0:
        diag_normalized = diag_values / mean_diag
    else:
        diag_normalized = np.zeros_like(diag_values)
    return i, diag_normalized

def process_diagonal_worker(args):
    C1, i = args
    return process_diagonal(C1, i)

def flat_matrix_parallel(C1, max_workers=None):
    # Suppress warnings globally if necessary
    np.seterr(invalid='ignore', divide='ignore')

    # Replace infinities and NaNs with 0.0
    C1 = np.nan_to_num(C1, copy=True)

    # Create an empty matrix of the same shape
    MC1 = np.zeros_like(C1)

    # Get the number of rows/columns
    n = C1.shape[0]

    # Use ProcessPoolExecutor to parallelize the loop
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_diagonal_worker, [(C1, i) for i in range(n)]))

    print('Aggregating...')
    # Aggregate the results into the matrix
    for i, diag_normalized in results:
        MC1 += np.diagflat(diag_normalized, k=i)

    # Symmetrize the matrix
    MC1 = MC1.T + np.triu(MC1, 1)

    # Replace any remaining NaNs with 0.0
    MC1[np.isnan(MC1)] = 0.0

    # Convert to DataFrame
    dC1 = pd.DataFrame(MC1)
    
    return dC1

num_cpus = os.cpu_count()

print('Number of cpus: ', num_cpus)

folder = "/path/to/project/optimization/template_chr10.1.Types/"
filename = "/path/to/project/optimization/template_chr10.1.Types/hic/chr10_100k_NA_gradient.dense"

exp_map = filename

print('Opening dense')
dense_hic_exp, D1, err1 = getHiC(exp_map)

print('Flatting matrix')
flat_exp = flat_matrix_parallel(dense_hic_exp, max_workers=num_cpus)

# Correlation matrix
print('Computing correlation matrix')
cm_flat_exp = flat_exp.corr()
np.fill_diagonal(cm_flat_exp.values,0.0)

# eigen values
print('Computing eigen')
eigen_values, eigen_vectors = LA.eig(cm_flat_exp)
eigen_exp = eigen_vectors[:,0]

print('Saving eigen')
np.savetxt(folder + 'chr10_100k.eigen', eigen_exp)

plt.plot(eigen_exp, label='experimental 100kb')
plt.savefig(folder + 'chr10_100k.png')

# print('Computing flat matrix normalized')
# print('Ploting correlation matrix. Maximum is ', cm_flat_exp.max())
cm_flat_exp_norm = cm_flat_exp #normalize_matrix(cm_flat_exp)
snmin=-1
snmax=+1
sns.heatmap(cm_flat_exp_norm,vmin=snmin, vmax=snmax,cmap="coolwarm")
plt.savefig('chr10_100k_correlation.png', bbox_inches='tight')

print('correlation matrix.')
np.savetxt(folder + 'chr10_100k_correlation.dat', eigen_exp)
