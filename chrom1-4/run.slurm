#!/bin/bash -l

#SBATCH --job-name=chrom1-4
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --nodes=11
#SBATCH --ntasks-per-node=8
# #SBATCH --cpus-per-task=64
# #SBATCH --threads-per-core=2
# #SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:8
#SBATCH --time=23:59:00
#SBATCH --export=ALL

echo "Submitting simulations..."

module purge

# Using Launcher_GPU on ARIES
module load foss/2020b Launcher_GPU OpenMPI 

# OpenMM loaded via conda
echo "Initiating conda environment:"
source $HOME/anaconda3/bin/activate
conda activate openmm

echo "listing conda environments:"
conda info --envs

# This is for controling Launcher
export LAUNCHER_WORKDIR=`pwd`
export LAUNCHER_JOB_FILE=$PWD/launcher_jobs_sim.$SLURM_JOB_ID
export LAUNCHER_BIND=1

echo "Job started on " `date`
echo "Running on hostname" `hostname`
echo "Job $SLURM_JOB_ID is running on: $SLURM_NODELIST"
echo "Job SLURM_SUBMIT_DIR is $SLURM_SUBMIT_DIR"
echo "Running on $SLURM_NNODES nodes"
echo "Running on $SLURM_NPROCS processors"
echo "CPUS per task is $SLURM_CPUS_PER_TASK"
echo "Tasks per nodes is $SLURM_NTASKS_PER_NODE"
echo "LAUNCHER_WORKDIR: $LAUNCHER_WORKDIR"
echo "Number of replicas is $max_replicas"
df -h

iteration=$1

if [ -z $iteration ]; then
    iteration=0
fi

initial=86

# This will adjust the total number of runs to nodes*8
max_replicas=$((SLURM_NNODES*SLURM_NTASKS_PER_NODE+initial-1))

# Create Launcher_job_file needed by $LAUNCHER_DIR/paramrun
for i in `seq $initial $max_replicas`
do
    mkdir output_${iteration}_${i}
	echo "python run_sim_multichain.py $i output_${iteration}_${i} > output_${iteration}_${i}/output_${i}.log" >> $LAUNCHER_WORKDIR/launcher_jobs_sim.$SLURM_JOB_ID
done

# This line launches the jobs to run
$LAUNCHER_DIR/paramrun

rm $LAUNCHER_WORKDIR/launcher_jobs_sim.$SLURM_JOB_ID &> /dev/null

echo "My job finished at:" `date`