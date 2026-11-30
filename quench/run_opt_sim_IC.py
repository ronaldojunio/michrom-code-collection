from OpenMiChroM.ChromDynamics import MiChroM 
# from OpenMiChroM.Optimization import CustomMiChroMTraining 
import sys
import os
import h5py
import numpy as np

# $sequence $tmp $output
# Parameters from the submission scritps
seqFile       = sys.argv[1]
folder        = sys.argv[2]  # tmp folder to run

lambdaFile_IC = "input/lambda_ic" 
lambdaFile_types = "input/lambda_types"

## include in the submission scripts
sim_name     = "opt"
gpu_platform = "cuda" # OpenCL, cpu

# Parameters for the crosslinking function
cons_mu = 3.22 
cons_rc = 1.78

# Parameters for the IC 
dinit = 3
dend = 1356

# Quenching parameters
Tstart   = 1.8
Tend     = 0.2
Tstep    = 5.0 * ( Tstart - Tend ) * 10**(-5)
block    = 20*10**3    #20 * 10**3
n_blocks = int((Tstart - Tend) / Tstep + 0.5)

# Create data output folder
if not os.path.exists(folder):
    os.mkdir(folder)

#
# Setup MiChroM object
#
sim = MiChroM(name=sim_name, temperature=1.0, time_step=0.01)
sim.setup(platform=gpu_platform)
sim.saveFolder(folder)

mychro = sim.createLine(ChromSeq=seqFile)
    
sim.loadStructure(mychro, center=True)

# Adding Potentials subsection

# **Homopolymer Potentials**  
sim.addFENEBonds(kfb=30.0)
sim.addAngles(ka=2.0)               # ka=2.0, 1.0
sim.addRepulsiveSoftCore(Ecut=4.0)  # Ecut=4.0, 8.0

# **Chromosome Potentials**
sim.addCustomTypes(TypesTable=lambdaFile_types, mu=cons_mu, rc=cons_rc)
sim.addCustomIC(mu=cons_mu, rc=cons_rc, IClist=lambdaFile_IC,
                dinit=dinit, dend=dend) 

# save initial structure and open trajectory file
sim.saveStructure(mode='gro')
sim.initStorage(filename=sim_name)

# collected_frames_at_temp = {1.5: False, 1.0: False, 0.2: False}
# tolerance =  0.00008

# Temperature ramping phase
for i, temp in enumerate(np.linspace(Tstart, Tend, n_blocks)):
    sim.integrator.setTemperature(temp / 0.008314)
    sim.runSimBlock(block, increment=True)
    
    # Save structure
    if not (i % 100):
        sim.saveStructure() # to .cndb
        
    if not (i % 400):
        print(f"Frame {i * block}: Temperature {temp:.5f}")
        sim.saveStructure(mode='gro') # individual .gro   

    # # Collect extra frames at specific temperatures
    # for target_temp in collected_frames_at_temp:
    #     if not collected_frames_at_temp[target_temp] and abs(temp - target_temp) < tolerance:
    #         print(f"Collecting extra frames at Temperature {target_temp:.2f}")
    #         for j in range(1):
    #             print(f"Collecting extra frame {j + 1} at Temperature {temp:.2f}")
    #             sim.runSimBlock(block, increment=True)
    #             sim.saveStructure()
    #             sim.saveStructure(mode='gro')
    #         collected_frames_at_temp[target_temp] = True

# save final structure and close traj file
sim.saveStructure(mode='gro')
sim.storage[0].close()