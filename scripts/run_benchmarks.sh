#!/bin/bash
# Script para compilar verificando vectorización y ejecutar con afinidad de hilos

mkdir -p build

echo "Compilando con reportes de GCC para vectorización..."
g++ -O3 -fopenmp -march=native -ftree-vectorize -fopt-info-vec-optimized src/main_opt.cpp -o build/main_opt

echo "---------------------------------------------------------"
echo "Ejecutando con afinidad estricta para proteger Cache L1/L2"
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
./build/main_opt
echo "---------------------------------------------------------"