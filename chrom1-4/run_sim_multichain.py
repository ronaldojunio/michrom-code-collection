# Importing libraries and defining global variables
import sys
from OpenMiChroM.ChromDynamics import MiChroM
import numpy as np

# simulation parameters
replica = int(sys.argv[1])
folder  = sys.argv[2]
lambdaFile_types = "lambda_types"
sim_name = "opt"
platform = "OpenCL" #"HIP" "OpenCL"

radius_nucleus = 30     #53.36 for whole nucleus

# For the IC potential
# \gamma(d) = \frac{\gamma_1}{\log{(d)}} +\frac{\gamma_2}{d} +\frac{\gamma_3}{d^2}
# Original parameters
Gamma1 = -0.58347838
Gamma2 =  0.76149657
Gamma3 = -5.93360982

# Contact parameters
mu=3.22
rc=1.78

# Creating simulation box of the nucleus
nucleus = MiChroM(name="nucleus", temperature=1.5, time_step=0.01)
nucleus.setup(platform=platform, integrator="Langevin", precision="single")

# Output folder:
nucleus.saveFolder(folder)

# Loading individual chromosomes:
chromosomes = nucleus.initStructure(
    mode="gro",
    CoordFiles=[
        f"/path/to/project/gm12878/original_dend/chr{chroIndex}/output_0_{np.random.randint(1,17)}/opt_0_block500.gro"
        for chroIndex in range(1, 5)
    ],
)

# Distributing individual chromosomes in the nucleus using the Fibonacci Sphere algorithm
chromosomes = nucleus.setFibPosition(chromosomes, factor=1.1) #2.0

# Loading chromosomes in the simulation context
nucleus.loadStructure(chromosomes, center=True)

# Saving the initial structure of the nucleus for visualization purpose
nucleus.saveStructure(mode="pdb")

##
## Including the forces in the system
##

# Homopolymer Potentials
nucleus.addFENEBonds(kfb=30.0)
nucleus.addAngles(ka=2.0)
nucleus.addRepulsiveSoftCore(Ecut=4.0)

# Collapse Potential
nucleus.addFlatBottomHarmonic(n_rad=0.8 * radius_nucleus)  #53.36

# Chromosome Potentials
# nucleus.addTypetoType(mu=3.22, rc=1.78)
nucleus.addCustomTypes(TypesTable=lambdaFile_types, mu=mu, rc=rc)

nucleus.addLoops(
    mu=3.22,
    rc=1.78,
    X=-1.612990,
    looplists=[
        f"/path/to/project/gm12878/input/chr{chroIndex}_looplist.txt"
        for chroIndex in range(1, 5)
    ],
)

# Ideal Chromosome Potential
for chainIndex in range(4):
    # TODO :
    # Retriev dend for each chromosome
    # filename = f"/path/to/project/gm12878/input/chr{chainIndex+1}_beads.txt"
    # with open(filename, 'r') as af:
    #     sequence = [line.split()[1] for line in af]
    
    # dend = len(sequence)
    # print(f"Chain{chainIndex}", dend, sequence)
    
    dend = 3825 #500
    nucleus.addMultiChainIC(chainIndex=chainIndex, mu=3.22, rc=1.78, dinit=3, dend=dend,
                            Gamma1=Gamma1, Gamma2=Gamma2, Gamma3=Gamma3)

# Perfoming simulation of the whole nucleus
print("Simulation set... Starting calculations")

# track Rg for now
# RG = []

print("Starting collapse")

## Running the simulation to generate a collapsed structure @ T = 1.5
for _ in range(2000):
    nucleus.runSimBlock(1000, increment=True)
    # RG.append(nucleus.chromRG())

# Saving the collapse structure
nucleus.saveStructure(mode="pdb")

print("Starting annealing")

## Running the annealing to return to T = 1.0
for T in np.linspace(1.475, 1.0, num=20):
    nucleus.integrator.setTemperature(T / 0.00831446261815)

    for _ in range(100):
        nucleus.runSimBlock(1000, increment=True)
        # RG.append(nucleus.chromRG())

# Saving the T-annealed structure
nucleus.saveStructure(mode="pdb")

print("Forces after annealing:")
nucleus.printForces()

## Including Nucleus Wall and removing Flat Bottom Harmonic Potential
# Removing Flat-Bottom Potential
# nucleus.removeFlatBottomHarmonic()
# nucleus.addAdditionalForce(nucleus.addSphericalConfinementLJ, r=radius_nucleus) #53.36
# print("Flat Bottom Harmonic removed and Spherical Confinement added!")

print("Starting equilibration")

## Equilibrating the system to the new added force
for _ in range(1000):
    nucleus.runSimBlock(1000, increment=True)
    # RG.append(nucleus.chromRG())

# Saving the T-equilibrated structure
nucleus.saveStructure(mode="pdb")

print("Forces after equilibration:")
nucleus.printForces()

## Starting sampling part of the simulation
print("Starting production run")

# Initiating .cndb file
nucleus.initStorage(filename=sim_name)

for frame in range(50000):
    nucleus.runSimBlock(1000, increment=True)
    # RG.append(nucleus.chromRG())

    # if frame % 100 == 0:
    nucleus.saveStructure()

print("Forces in the end:")
nucleus.printForces()

print("Simulation ended. Closing files...")

# Closing files
for i in range(4):
    nucleus.storage[i].close()

# Saving final structure
nucleus.saveStructure(mode="pdb")

# np.savetxt(folder + '/RG.data', RG)
print("Simulatin finished! All set! Be happy!")
