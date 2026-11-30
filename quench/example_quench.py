from OpenMiChroM.ChromDynamics import MiChroM 
from OpenMiChroM.Optimization import CustomMiChroMTraining 

import os
import sys
import numpy as np
import pandas as pd
import h5py


mu=2.27
rc=1.91

sim = MiChroM(name='quench_15m',temperature=1.0, time_step=0.01)
sim.setup(platform="opencl")
sim.saveFolder("./traj")
print(sim.platform.getName())

seqFile="/path/to/local/Work/DT40/Quenching_July_2024/DT40_chr1_20kb.seq"

mychro = sim.createLine(ChromSeq=seqFile)

print(mychro)
sim.loadStructure(mychro, center=True)

# **Homopolymer Potentials**  
sim.addFENEBonds(kfb=30.0)
sim.addAngles(ka=1.0)
sim.addRepulsiveSoftCore(Ecut=8.0)


dmax = int(len(mychro)-1)
print(dmax)

# **Chromosome Potentials**
sim.addCustomTypes(mu=mu, rc=rc, TypesTable='lambdas_types_15m')
sim.addCustomIC(mu=mu, rc=rc,  dinit=3, dend=dmax, IClist='lambdas_ic_15m')

sim.saveStructure(mode = 'gro')
sim.initStorage(filename="traj_Q_15m_C1_1")


Tstart = 1.8
Tend = 0.2
Tstep = 5.0 * 1.6 * 10**(-5)
block = 20 * 10**3
n_blocks = int((Tstart - Tend) / Tstep + 0.5)

print("n_blocks =", n_blocks)

# Temperature ramping phase
# collected_frames_at_temp = {1.5: False, 1.0: False, 0.2: False}
collected_frames_at_temp = {1.0: False}
tolerance =  0.00008

for i, temp in enumerate(np.linspace(Tstart, Tend, n_blocks)):
    print(f"Frame {i * block}: Temperature {temp:.5f}")
    sim.integrator.setTemperature(temp / 0.008314)
    sim.runSimBlock(block, increment=True)
    
    # Save structure at each step, but only every 500 steps
    if (i * block) % 1000 == 0:
        sim.saveStructure()
        sim.saveStructure(mode='gro')

    # Collect extra frames at specific temperatures
    for target_temp in collected_frames_at_temp:
        if not collected_frames_at_temp[target_temp] and abs(temp - target_temp) < tolerance:
            print(f"Collecting extra frames at Temperature {target_temp:.2f}")
            for j in range(1):
                print(f"Collecting extra frame {j + 1} at Temperature {temp:.2f}")
                sim.runSimBlock(block, increment=True)
                sim.saveStructure()
                sim.saveStructure(mode='gro')
            collected_frames_at_temp[target_temp] = True



sim.storage[0].close()