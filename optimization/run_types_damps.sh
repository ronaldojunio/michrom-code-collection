#!/bin/bash
# run run_opt_sim_step.slurm

# For types
damps="1e-07 3e-07 5e-07 1e-06"

#templates="template_chr10.1.Types"
templates="template_chr10.1.Types"

iteration="0"
sequence="input/seq_chr10_100k_NA.txt"
lambda="lambdas/lambda_${iteration}"

dense_files="chr10_100k_scale_neighbor_1.0.dense"

IN=$PWD

pwd

for j in $dense_files
do
    echo $j

    dense="input/$j"

    for i in $damps
    do

        echo damp = $i

        mkdir -p $IN/types/$i/input
        mkdir -p $IN/types/$i/lambdas
        cp $templates/run_opt_sim_types.py $IN/types/$i/
        cp $templates/run_opt_sim_step_types.slurm $IN/types/$i/
        sed "s/3e-7/$i/g" $templates/run_opt_step_types.py > $IN/types/$i/run_opt_step_types.py
        cp $templates/$sequence $IN/types/$i/input/
        cp $templates/$dense $IN/types/$i/input/
        cp $templates/$lambda $IN/types/$i/lambdas/

        cd $IN/types/$i

        # Run
        echo "sbatch run_opt_sim_step_types.slurm $sequence $iteration $dense" > run.sh
        chmod +x run.sh
        bash ./run.sh

        cd $IN

    done
done