#!/bin/bash
cd /home/alexdruso/Desktop/data-science-stuff/playground-series-s6e11
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
NZ_BASE=0.952783 ../.venv/bin/python src/pool_add_nz.py ext/_pr47_ep5 ext/_pr47_ep6 --each > logs/pr47_v13b.log 2>&1
POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 ../.venv/bin/python src/pool_add_nz.py ext/_pr47_ep5 ext/_pr47_ep6 --each > logs/pr47_v15.log 2>&1
