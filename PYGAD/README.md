# GA Alternativo (bloques + YCbCr + bordes) — Reconstrucción 64×64

Este proyecto reconstruye una imagen objetivo pero **con una implementación distinta** a la anterior para evitar plagio:
- **Genotipo por bloques** (p. ej., 8×8 bloques en 64×64). Cada bloque tiene un color **YCbCr** (3 genes).
- **Fitness diferente**: pondera el MSE en luminancia (Y), crominancia (CbCr) y un término de **bordes** (Sobel en Y).
- **Selección**: `rws` (roulette wheel). **Crossover**: `single_point`. **Mutación**: aleatoria suave.
- **Seeding**: población inicial desde el **promedio por bloque** del objetivo + jitter, en lugar de downsample multiescala.
- **Semilla fija** para reproducibilidad.

## Requisitos
```
pip install pygad pillow numpy
```

## Uso
```
python src/blocks_ga.py --target .\data\target.png --outdir .\outputs ^
  --img-size 64 64 --block 8 --gens 800 --pop 60 --parents 30
```

Parámetros útiles:
- `--block` tamaño de cada bloque (divisor de la dimensión). 8 → (64/8)=8 bloques por lado, 64 bloques totales.
- `--gens`, `--pop`, `--parents`: generaciones, tamaño de población y número de padres.
- `--seed-frac`, `--jitter`: controlan el seeding (fracción de población basada en promedios + ruido).
- `--wY`, `--wC`, `--wE`: pesos de luminancia, crominancia y bordes en el fitness.

## Salidas
- `*_best.png`: imagen reconstruida.
- `*_side_by_side.png`: objetivo vs reconstrucción.
- `*_metrics.json`: MSE_y, MSE_c, MSE_edge, PSNR_y, etc.
- `*_fitness.csv`: evolución del fitness por generación.
