#!/bin/bash
# run run_opt_sim_step.slurm

iteration="0"
sequence="input/seq_chr10_10k.txt"
lambda="lambdas/lambda_${iteration}"
dense="input/chr10_10k.dense"

bash run_opt_sim_step_IC.slurm $sequence $iteration $dense