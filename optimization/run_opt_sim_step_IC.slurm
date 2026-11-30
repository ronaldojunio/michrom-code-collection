#!/bin/bash -l

#SBATCH --job-name=AB10k
#SBATCH --account=commons
#SBATCH --partition=commons
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
#SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:8
#SBATCH --time=23:59:00
#SBATCH --export=ALL

echo "Submitting simulations..."

module purge

# For ARIES
module load foss/2020b Launcher_GPU OpenMPI 

echo "Initiating conda environment:"
# Configure Conda activation for your cluster before running this job.
conda activate openmm

max_replicas=$((SLURM_NNODES*8))

# Controling Launcher and showing some job info
export LAUNCHER_WORKDIR=`pwd`
export LAUNCHER_JOB_FILE=$PWD/launcher_jobs_sim.$SLURM_JOB_ID
export LAUNCHER_BIND=1

# I/O control
export IN=$PWD
export WORK_DIR="${IN}"

echo "Job started on " `date`
echo "Running on hostname" `hostname`
echo "Job $SLURM_JOB_ID is running on: $SLURM_NODELIST"
echo "Job SLURM_SUBMIT_DIR is $SLURM_SUBMIT_DIR"
echo "Running on $SLURM_NNODES nodes"
echo "Running on $SLURM_NPROCS processors"
echo "CPUS per task is $SLURM_CPUS_PER_TASK"
echo "LAUNCHER_WORKDIR: $LAUNCHER_WORKDIR"
echo "Array taskid is $taskid"
echo "IN dir is $IN"
echo "WORK_DIR dir is $WORK_DIR"
echo "Number of replicas is $max_replicas"
df -h


# args: seq lambda_file iteration_folder
sequence=$1
iteration=$2
dense=$3

# Total number of iterations
ntotal_iteration=20

# number of iterations por job :1  # for 2 = $(($iteration+1))
n_iteration_job=$(($iteration))

# In case of job dependence, running with many slurms
while [ $iteration -le $n_iteration_job ] && [ -e ./lambdas/lambda_$iteration ]; 
do
    # On Aries, submit nodes*8 simulations (number of GPUs)
    rm $IN/launcher_jobs_sim.$SLURM_JOB_ID &> /dev/null

    lambda_name="lambda_${iteration}"

    # Create Launcher_job_file
    for i in `seq 1 $max_replicas` # SET to max number jobs
    do
        output=output/${iteration}/${i}
        mkdir -p $output
        echo "python run_opt_sim_IC.py $i $sequence ./lambdas/$lambda_name $output ${iteration} > $output/output.log" >> $IN/launcher_jobs_sim.$SLURM_JOB_ID
    done

    if [[ ! -e $output/output.log ]]; then
        $LAUNCHER_DIR/paramrun
    else
        echo "File $output/output.log already exists"
    fi

    mkdir hic phi &> /dev/null

    python run_opt_step_IC.py $iteration ./lambdas/ $sequence $dense output/${iteration}/*

    iteration=$(($iteration+1))
    echo "Next_iteration is $iteration"

    # rm $IN/launcher_jobs_sim.$SLURM_JOB_ID &> /dev/null

    echo "My job finished at:" `date`
done

# Triggers the simulation procedure for next iteration
next_iteration=$iteration
echo "next_iteration is $next_iteration"

if [[ $next_iteration -le $ntotal_iteration ]] && [[ -e ./lambdas/lambda_$next_iteration ]]; then
    sbatch --dependency=afterok:$SLURM_JOB_ID run_opt_sim_step_types.slurm $sequence $next_iteration $dense
fi
