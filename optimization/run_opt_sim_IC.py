from OpenMiChroM.ChromDynamics import MiChroM 
from OpenMiChroM.Optimization import CustomMiChroMTraining 

import sys
import numpy as np
import pandas as pd
import h5py
from scipy.spatial import distance
from multiprocessing import Pool, cpu_count

# Parameters from the submission scritps
rep           = sys.argv[1]
seqFile       = sys.argv[2]
lambdaFile_IC = sys.argv[3] 
folder        = sys.argv[4]
iteration     = sys.argv[5]
lambdaFile_types  = "input/lambda_types"

print("folder = ", folder)

# Parameters from the submission scritps
# seqFile     = "input/seq_chr10_100k.txt"
# lambdaFile  = "lambdas/lambda_0"
# folder      = "1" # iteration number #"output_lambda_" + str(rep)

## include in the submission scripts
sim_name     = "opt"
gpu_platform = "cpu" # "OpenCL"

# Parameters for the crosslinking function
cons_mu = 3.22 
cons_rc = 1.78

# Parameters for the IC 
dinit=3
dend=13553

# Simulation time for Collapse
block_collapse    = 10 #1000
n_blocks_collapse = 5 #500

# Simulation time to feed Optimization
block_opt    = 1 #1000
n_blocks_opt = 100 #10000

#
# Setup MiChroM object
#
sim = MiChroM(name=sim_name, temperature=1.0, time_step=0.01)
sim.setup(platform=gpu_platform)
sim.saveFolder(folder)
mychro = sim.createSpringSpiral(ChromSeq=seqFile)
sim.loadStructure(mychro, center=True)

# Adding Potentials subsection

# **Homopolymer Potentials**  
sim.addFENEBonds(kfb=30.0)
sim.addAngles(ka=2.0)
sim.addRepulsiveSoftCore(Ecut=4.0)

# **Chromosome Potentials**
sim.addCustomTypes(TypesTable=lambdaFile_types, mu=cons_mu, rc=cons_rc)
sim.addCustomIC(mu=cons_mu, rc=cons_rc, IClist=lambdaFile_IC,
                dinit=dinit, dend=dend) 

#
# Collapse simulation
#
sim.addFlatBottomHarmonic(kr=5*10**-3, n_rad=8.0)

block    = block_collapse
n_blocks = n_blocks_collapse

# save initial structure and open trajectory file
sim.saveStructure(mode='gro')

# if int(rep) == 1:
#     sim.initStorage(filename=sim_name)

for _ in range(n_blocks):
    sim.runSimBlock(block, increment=True)
    # sim.saveStructure()

sim.saveStructure(mode='gro')

#
# Optimization simulation
#

# Remove Flat initialized in Collapse
sim.removeFlatBottomHarmonic()

# Add a confinement potential with density=0.1 (volume fraction)
sim.addAdditionalForce(sim.addSphericalConfinementLJ)

# Initialize optimization object
# opt = CustomMiChroMTraining(ChromSeq=seqFile, TypesTable=lambdaFile_types, 
#                             mu=cons_mu, rc=cons_rc, 
#                             IClist=lambdaFile_IC, dinit=dinit, dend=dend)

block    = block_opt
n_blocks = n_blocks_opt

# initialize arrays
size = sim.N
print(f'Size {size}')
xyz = np.empty((n_blocks, size, 3))
P = np.zeros((size,size))
Pold = np.zeros((size,size))
Nframes = 0
r_cut = cons_rc
mu = cons_mu
PiPj_IC = np.zeros((dend-dinit,dend-dinit))
cutoff = .0
dmax = dend - dinit

for i in range(n_blocks):
    # perform 1 block of simulation
    sim.runSimBlock(block, increment=True)
    # sim.saveStructure()
    
    # if int(rep) == 1:
    #     sim.storage[0].close()

    # feed optimization with the last position 
    # For types
    # opt.probCalculation_types(sim.getPositions()) 
    # For IC
    # opt.prob_calculation_IC(sim.getPositions())
    
    xyz[i] = sim.getPositions()
    
print(f'{i} {xyz.shape}')    

# save final structure and close traj file
sim.saveStructure(mode='gro')

# if int(rep) == 1:
#     sim.storage[0].close()

print(f'Lenght of xyz {xyz.shape}')

# for frame in xyz:
#     # prob_calculation_IC(frame)
#     Pold += P
#     P = 0.5*(1.0 + np.tanh(mu*(r_cut - distance.cdist(frame,frame, 'euclidean'))))
#     P[P<cutoff] = 0.0
    
#     Pi = np.array([])
#     for i in range(dmax):
#             Pi = np.append(Pi, np.mean(np.diagonal(P, offset=(i+dinit))))
    
#     PiPj = np.outer(Pi, Pi)
#     PiPj_IC += PiPj

float_type = np.float32
def calculate_frame(frame_data):
    frame, mu, r_cut, dinit, dmax, cutoff = frame_data
    P = 0.5 * (1.0 + np.tanh(mu * (r_cut - distance.cdist(frame, frame, 'euclidean'))))
    P[P < cutoff] = 0.0
    
    Pi = np.array([], dtype=float_type)
    for i in range(dmax):
        Pi = np.append(Pi, np.mean(np.diagonal(P, offset=(i + dinit))))
    
    PiPj = np.outer(Pi, Pi)
    Pold = np.array(P, dtype=float_type) #.copy()  # Save P as Pold for this frame
    # PiPj_IC = PiPj  # In this context, PiPj_IC is just PiPj for a single frame
    
    return Pold, PiPj

def parallelize_frames(xyz, mu, r_cut, dinit, dmax, cutoff):
    # Prepare the data for parallel processing
    frame_data = [(frame, mu, r_cut, dinit, dmax, cutoff) for frame in xyz]
    
    # Use all available CPUs
    num_cpus = cpu_count()
    
    # Parallel processing
    with Pool(num_cpus) as pool:
        results = pool.map(calculate_frame, frame_data)
    
    # Aggregate the results
    Pold_all = np.zeros_like(results[0][0]) #[]
    PiPj_IC_all = np.zeros_like(results[0][1])  # Initialize PiPj_IC to zeros with correct shape
    
    print("Starting results...")
    
    for result in results:
        Pold, PiPj_IC = result
        # Pold_all.append(Pold)
        Pold_all += Pold
        PiPj_IC_all += PiPj_IC
    
    return np.array(Pold_all, dtype=float_type), np.array(PiPj_IC_all, dtype=float_type)


Pold, PiPj_IC = parallelize_frames(xyz, mu, r_cut, dinit, dmax, cutoff)


# Save incremented step files
Nframes = len(xyz)
# np.savetxt(str(folder) + "/Nframes_bak.txt", np.array([Nframes]))
# np.savetxt(str(folder) + "/Pold_bak.txt", Pold)
# np.savetxt(str(folder) + "/PiPj_IC_bak.txt", PiPj_IC)

with h5py.File(sim.folder + "/Nframes.h5", 'w') as hf:
    hf.create_dataset("Nframes",  data=Nframes)

with h5py.File(sim.folder + "/Pold.h5", 'w') as hf:
    hf.create_dataset("Pold",  data=Pold)

# For Types
# with h5py.File(sim.folder + "/Pold_type_" + str(iteration) + "_" + str(rep) + ".h5", 'w') as hf:
#     hf.create_dataset("Pold_type",  data=opt.Pold_type)

# with h5py.File(sim.folder + "/PiPj_type_" + str(iteration) + "_" + str(rep) + ".h5", 'w') as hf:
#     hf.create_dataset("PiPj_type",  data=opt.PiPj_type)

# For Ideal Chromosome    
with h5py.File(sim.folder + "/PiPj_IC.h5", 'w') as hf:
    hf.create_dataset("PiPj_IC",  data=PiPj_IC)
    
print(f'Nframes {Nframes}')
print(f'Pold {Pold.shape}')
print(f'PiPj_IC {PiPj_IC.shape}')