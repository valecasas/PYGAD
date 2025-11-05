# pyramid_ga.py — GA piramidal (Fase 16x16 -> Fase 8x8)
# Requisitos: pip install pygad pillow numpy
import os, argparse, csv, json, time, math
import numpy as np
from PIL import Image
import pygad

# ----------------- utilidades -----------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def timestamp():
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

def load_target(path, size_hw):
    """Carga imagen RGB, la reescala y devuelve (rgb_uint8, ycbcr_uint8)."""
    img = Image.open(path).convert("RGB").resize(size_hw, Image.BICUBIC)
    ycbcr = img.convert("YCbCr")
    arr_rgb = np.array(img, dtype=np.uint8)
    arr_ycc = np.array(ycbcr, dtype=np.uint8)   # H,W,3 (Y,Cb,Cr)
    return arr_rgb, arr_ycc

def genes_to_ycc(genes, H, W, block):
    """Vectorizado: genes -> lienzo YCbCr por bloques (sin bucles)."""
    nb_h, nb_w = H // block, W // block
    g = np.clip(np.rint(genes), 0, 255).astype(np.uint8).reshape(nb_h, nb_w, 3)
    # expandir cada bloque a (block x block)
    ycc = np.repeat(np.repeat(g, block, axis=0), block, axis=1)  # H,W,3
    return ycc  # uint8

def ycc_to_rgb(ycc_uint8):
    return np.array(Image.fromarray(ycc_uint8, mode="YCbCr").convert("RGB"), dtype=np.uint8)

def mse(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    return float(np.mean((a - b) ** 2))

def grad_mag_uint8(y_uint8, ds=2):
    """Magnitud de gradiente vectorizada (finite differences) sobre Y.
       Se calcula en una rejilla reducida (cada ds píxeles) para acelerar."""
    y = y_uint8.astype(np.float32)[::ds, ::ds]
    gy = np.zeros_like(y); gx = np.zeros_like(y)
    gy[:-1, :] = y[1:, :] - y[:-1, :]
    gx[:, :-1] = y[:, 1:] - y[:, :-1]
    mag = np.sqrt(gx*gx + gy*gy)
    if mag.max() > 0: mag = mag / mag.max() * 255.0
    return mag.astype(np.uint8)

def block_means_ycc(target_ycc, block):
    """Promedio por bloque (Y,Cb,Cr). Devuelve (num_blocks,3) float32."""
    H, W, _ = target_ycc.shape
    nb_h, nb_w = H // block, W // block
    a = target_ycc.reshape(nb_h, block, nb_w, block, 3).astype(np.float32)
    mu = a.mean(axis=(1,3))  # (nb_h, nb_w, 3)
    return mu.reshape(-1, 3).astype(np.float32)

def make_seed_population(pop_size, proto_genes, jitter=6.0, seed_frac=0.85):
    """Semillas = proto + ruido; resto aleatorio."""
    proto = proto_genes.reshape(-1).astype(np.float32)
    n_seed = max(1, int(pop_size * seed_frac))
    seeds = []
    for _ in range(n_seed):
        noise = np.random.normal(0.0, jitter, size=proto.shape).astype(np.float32)
        cand  = np.clip(proto + noise, 0, 255)
        seeds.append(cand)
    n_rand = pop_size - n_seed
    if n_rand > 0:
        rand = np.random.uniform(0, 255, size=(n_rand, proto.size)).astype(np.float32)
        seeds.extend(list(rand))
    return np.vstack(seeds).astype(np.float32)

def run_stage(target_rgb, target_ycc, H, W, block, args,
              proto_genes=None, stage_name="stage"):
    """Ejecuta una etapa del GA con bloque dado. Devuelve (best_genes, logs, metrics, best_rgb)."""
    nb_h, nb_w = H // block, W // block
    num_genes = (nb_h * nb_w) * 3  # Y,Cb,Cr por bloque

    # precomputos para fitness
    target_Y = target_ycc[:, :, 0]
    target_edges = grad_mag_uint8(target_Y, ds=args.edge_ds)

    # población inicial
    if proto_genes is None:
        proto = block_means_ycc(target_ycc, block)  # (num_blocks,3)
    else:
        proto = proto_genes.reshape(-1, 3).astype(np.float32)
    initial_pop = make_seed_population(args.pop, proto, jitter=args.jitter, seed_frac=args.seed_frac)

    # fitness
    def fitness_func(ga_instance, solution, sol_idx):
        cand_ycc = genes_to_ycc(solution, H, W, block)
        mse_y = mse(cand_ycc[:, :, 0], target_Y)
        mse_c = mse(cand_ycc[:, :, 1:], target_ycc[:, :, 1:])
        if args.wE > 0.0:
            cand_edges = grad_mag_uint8(cand_ycc[:, :, 0], ds=args.edge_ds)
            mse_e = mse(cand_edges, target_edges)
        else:
            mse_e = 0.0
        err = args.wY*mse_y + args.wC*mse_c + args.wE*mse_e
        return 1.0 / (1.0 + err)

    logs = []
    def on_generation(ga_instance):
        gen = ga_instance.generations_completed
        best_f = ga_instance.best_solution()[1]
        logs.append((gen, float(best_f)))
        if args.verbose and (gen % max(1, args.preview_every) == 0):
            best_sol = ga_instance.best_solution()[0]
            cand_rgb = ycc_to_rgb(genes_to_ycc(best_sol, H, W, block))
            Image.fromarray(cand_rgb).save(os.path.join(args.outdir, f"{stage_name}_preview_gen{gen:04d}.png"))
            print(f"[{stage_name}] gen={gen:04d} fitness={best_f:.6f}")

    ga = pygad.GA(
        num_generations=args.gens,
        sol_per_pop=args.pop,
        num_parents_mating=args.parents,
        num_genes=num_genes,
        gene_type=int,
        gene_space={"low":0, "high":255},
        fitness_func=fitness_func,
        initial_population=initial_pop,
        parent_selection_type="rws",     # distinto y ligero
        crossover_type="single_point",   # ligero
        mutation_type="random",
        mutation_percent_genes=1,
        mutation_probability=0.15,
        keep_parents=4,
        on_generation=on_generation,
        random_seed=args.rand_seed
        # ¡IMPORTANTE: nada de 'verbose=' aquí en PyGAD 3.x!
    )

    t0 = time.time()
    ga.run()
    elapsed = time.time() - t0

    best_sol, best_fit, _ = ga.best_solution()
    best_ycc = genes_to_ycc(best_sol, H, W, block)
    best_rgb = ycc_to_rgb(best_ycc)

    # métricas
    mse_y  = mse(best_ycc[:, :, 0], target_ycc[:, :, 0])
    mse_c  = mse(best_ycc[:, :, 1:], target_ycc[:, :, 1:])
    if args.wE > 0.0:
        mse_e  = mse(grad_mag_uint8(best_ycc[:, :, 0], ds=args.edge_ds), grad_mag_uint8(target_ycc[:, :, 0], ds=args.edge_ds))
    else:
        mse_e = 0.0
    psnr_y = 20.0*math.log10(255.0) - 10.0*math.log10(max(mse_y, 1e-9))

    metrics = {
        "block": block,
        "genes": num_genes,
        "fitness": float(best_fit),
        "mse_y": mse_y, "mse_c": mse_c, "mse_edge": mse_e, "psnr_y": psnr_y,
        "elapsed_sec": elapsed
    }
    return best_sol, logs, metrics, best_rgb

# ----------------- CLI principal -----------------
def main():
    parser = argparse.ArgumentParser(description="GA piramidal 16->8 para reconstrucción 64x64")
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="outputs")
    parser.add_argument("--img-size", nargs=2, type=int, default=[64,64], help="W H")
    # Fase A (16x16)
    parser.add_argument("--gens1", type=int, default=200)
    parser.add_argument("--pop1",  type=int, default=40)
    parser.add_argument("--parents1", type=int, default=20)
    # Fase B (8x8)
    parser.add_argument("--gens2", type=int, default=600)
    parser.add_argument("--pop2",  type=int, default=60)
    parser.add_argument("--parents2", type=int, default=30)
    # pesos fitness
    parser.add_argument("--wY", type=float, default=0.7)
    parser.add_argument("--wC", type=float, default=0.28)
    parser.add_argument("--wE", type=float, default=0.02)  # pequeño y barato
    parser.add_argument("--edge-ds", type=int, default=2, help="factor de downsample para bordes")
    # seeding
    parser.add_argument("--seed-frac", type=float, default=0.85)
    parser.add_argument("--jitter", type=float, default=6.0)
    # otros
    parser.add_argument("--rand-seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--preview-every", type=int, default=100)
    args = parser.parse_args()

    W, H = args.img_size
    ensure_dir(args.outdir)
    target_rgb, target_ycc = load_target(args.target, (W, H))

    print("=== GA Piramidal (16->8) ===")
    print(f"Target: {os.path.abspath(args.target)}")
    print(f"Outdir: {os.path.abspath(args.outdir)}")
    print(f"Size:   {W}x{H}")
    print("Fase A: block=16  | Fase B: block=8")
    print(f"Pesos:  Y={args.wY}, C={args.wC}, Edge={args.wE}")
    print("============================")

    np.random.seed(args.rand_seed)

    # -------- Fase A: 16x16 (rápida, pocos genes) --------
    class A: pass
    A.gens, A.pop, A.parents = args.gens1, args.pop1, args.parents1
    A.wY, A.wC, A.wE, A.edge_ds = args.wY, args.wC, args.wE, args.edge_ds
    A.seed_frac, A.jitter = args.seed_frac, args.jitter
    A.rand_seed, A.verbose, A.preview_every, A.outdir = args.rand_seed, args.verbose, args.preview_every, args.outdir

    stageA_best, stageA_logs, stageA_metrics, stageA_rgb = run_stage(
        target_rgb, target_ycc, H, W, block=16, args=A, proto_genes=None, stage_name="A16"
    )

    # guardar salida A
    stamp = timestamp()
    prefixA = os.path.join(args.outdir, f"A16_{stamp}")
    Image.fromarray(stageA_rgb).save(prefixA + "_best.png")
    with open(prefixA + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(stageA_metrics, f, ensure_ascii=False, indent=2)
    with open(prefixA + "_fitness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["generation","best_fitness"]); w.writerows(stageA_logs)

    # -------- Preparar Fase B: 8x8 sembrada desde A --------
    bestA_ycc = genes_to_ycc(stageA_best, H, W, block=16)
    protoB = block_means_ycc(bestA_ycc, block=8)  # (num_blocks_B, 3)

    class B: pass
    B.gens, B.pop, B.parents = args.gens2, args.pop2, args.parents2
    B.wY, B.wC, B.wE, B.edge_ds = args.wY, args.wC, args.wE, args.edge_ds
    B.seed_frac, B.jitter = args.seed_frac, args.jitter
    B.rand_seed, B.verbose, B.preview_every, B.outdir = args.rand_seed, args.verbose, args.preview_every, args.outdir

    stageB_best, stageB_logs, stageB_metrics, stageB_rgb = run_stage(
        target_rgb, target_ycc, H, W, block=8, args=B, proto_genes=protoB, stage_name="B08"
    )

    # -------- Guardar resultados finales --------
    prefixB = os.path.join(args.outdir, f"B08_{stamp}")
    Image.fromarray(stageB_rgb).save(prefixB + "_best.png")

    # Comparativa lado a lado
    side = Image.new("RGB", (W*2, H))
    side.paste(Image.fromarray(target_rgb), (0,0))
    side.paste(Image.fromarray(stageB_rgb), (W,0))
    side.save(prefixB + "_side_by_side.png")

    # métrica final
    with open(prefixB + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "A16": stageA_metrics,
            "B08": stageB_metrics
        }, f, ensure_ascii=False, indent=2)
    with open(prefixB + "_fitness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["generation","best_fitness"])
        w.writerows([("A16_"+str(g), v) for g,v in stageA_logs] + [("B08_"+str(g), v) for g,v in stageB_logs])

    print("\n[FIN] Guardado:")
    print(f"  A16 best:         {prefixA}_best.png")
    print(f"  B08 best (final): {prefixB}_best.png")
    print(f"  Side-by-side:     {prefixB}_side_by_side.png")
    print(f"  Metrics JSON:     {prefixB}_metrics.json")
    print(f"  Fitness CSV:      {prefixB}_fitness.csv")


if __name__ == "__main__":
    main()
