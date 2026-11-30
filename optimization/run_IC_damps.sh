#!/bin/bash
# run run_opt_sim_step.slurm

# For IC
damps="5e-05 1e-05 1e-04"

#templates="template_chr10.1.Types"
templates="template_chr10.1.IC"

iteration="0"
sequence="input/seq_chr10_100k_NA.txt"
dense="input/chr10_100k_NA.dense"
lambda="lambdas/lambda_${iteration}"

IN=$PWD

pwd

# loop over damps
for i in $damps
do

    echo damp = $i

    mkdir -p $IN/ic/$i/input
    mkdir -p $IN/ic/$i/lambdas
    cp $templates/run_opt_sim_IC.py $IN/ic/$i/
    cp $templates/run_opt_sim_step_IC.slurm $IN/ic/$i/
    sed "s/5e-4/$i/g" $templates/run_opt_step_IC.py > $IN/ic/$i/run_opt_step_IC.py
    cp $templates/$sequence $IN/ic/$i/input/
    cp $templates/$dense $IN/ic/$i/input/
    cp $templates/$lambda $IN/ic/$i/lambdas/
    cp $templates/input/lambda_types $IN/ic/$i/input/

    cd $IN/ic/$i

    # Run
    echo "sbatch run_opt_sim_step_IC.slurm $sequence $iteration $dense" > run.sh
    chmod +x run.sh
    bash ./run.sh
    
    cd $IN

done