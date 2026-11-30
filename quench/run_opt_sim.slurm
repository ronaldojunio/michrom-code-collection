#!/bin/bash -l

#SBATCH --job-name=AB100qc
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=23:50:00
#SBATCH --output=slurm/slurm-%j.out
#SBATCH --export=ALL

# Record start time
SECONDS=0

echo "Job started on " `date` of iteration $3
echo "Running on hostname" `hostname`

replicate=${SLURM_ARRAY_TASK_ID}
ntotal_replicates=${SLURM_ARRAY_TASK_MAX}

IN=$PWD

conda deactivate
conda deactivate
conda deactivate
module purge
#module load Anaconda3/2022.05 CUDA/11.4.2
#source /opt/apps/software/Anaconda3/2022.05/bin/activate
#conda activate openmmcuda
module load GCC/12.3.0 OpenMPI/4.1.5 CUDA/12.1.1 OpenMM/8.0.0-CUDA-12.1.1

conda activate openmmcuda


## For debug
#conda list | grep cudatoolkit
#nvidia-smi

echo "Conda environment: $(conda info --envs)"
echo "Python location: $(which python)"
echo "Python version: $(python --version)"

#python -m openmm.testInstallation
##

sequence=$1
dense=$2
iteration=$3

output=$IN/output/${iteration}

# output dir on frontend
mkdir -p $output/ &> /dev/null
cp run.sh run_opt_sim.slurm run_opt_sim_IC.py $output/

python run_opt_sim_IC.py $sequence $output > $output/output.log

# temporary dir on node
#tmp=$TMPDIR/ro.$$
#mkdir $tmp
#
#echo "It will run python run_opt_sim_IC.py $sequence $tmp > $output/output.log"
#
#python run_opt_sim_IC.py $sequence $tmp > $output/output.log
#
#sync bak
#scp -v $tmp/* $output/
#rm -rv $tmp

# Wait for files to sync
#sleep 3m

echo "My job finished at:" `date`

# Calculate elapsed time
ELAPSED_TIME=$SECONDS

# Convert to hours, minutes, and seconds
hours=$((ELAPSED_TIME / 3600))
minutes=$(( (ELAPSED_TIME % 3600) / 60 ))
seconds=$((ELAPSED_TIME % 60))

echo "Total execution time: ${hours}:${minutes}:${seconds}."