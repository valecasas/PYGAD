# smooth_pixel_ga.py — GA por píxel (suave, sin bloques) con 2 fases: edges -> full
# Requisitos: pip install pygad pillow numpy
import os, argparse, csv, json, time, math
import numpy as np
from PIL import Image, ImageFilter
import pygad

# ------------------- utilidades -------------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def timestamp():
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

def load_target(path, size_hw):
    img = Image.open(path).convert("RGB").resize(size_hw, Image.BICUBIC)
    rgb = np.array(img, dtype=np.uint8)
    ycc = np.array(img.convert("YCbCr"), dtype=np.uint8)
    return rgb, ycc

def rgb_to_ycc(rgb_uint8):
    return np.array(Image.fromarray(rgb_uint8, "RGB").convert("YCbCr"), dtype=np.uint8)

def ycc_to_rgb(ycc_uint8):
    return np.array(Image.fromarray(ycc_uint8, "YCbCr").convert("RGB"), dtype=np.uint8)

def mse(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    return float(np.mean((a - b) ** 2))

def grad_mag_uint8(y_uint8, ds=1):
    y = y_uint8.astype(np.float32)[::ds, ::ds]
    gy = np.zeros_like(y); gx = np.zeros_like(y)
    gy[:-1, :] = y[1:, :] - y[:-1, :]
    gx[:, :-1] = y[:, 1:] - y[:, :-1]
    mag = np.sqrt(gx*gx + gy*gy)
    if mag.max() > 0: mag = mag / mag.max() * 255.0
    return mag.astype(np.uint8)

def edge_mask_from_target(target_ycc, pct=0.50, ds=1):
    Y = target_ycc[:, :, 0]
    G = grad_mag_uint8(Y, ds=ds).astype(np.float32)
    if ds > 1:
        G = np.array(Image.fromarray(G.astype(np.uint8)).resize((Y.shape[1], Y.shape[0]), Image.NEAREST), dtype=np.float32)
    thr = np.percentile(G, 100*(1-pct))
    return (G >= thr)

# ------------------- genes <-> imagen -------------------
def genes_to_img_edges(base_rgb, genes, mask):
    cand = base_rgb.copy()
    g = np.clip(np.rint(genes), 0, 255).astype(np.uint8).reshape((-1, 3))
    cand[mask] = g
    return cand

def genes_to_img_full(genes, H, W):
    arr = np.clip(np.rint(genes), 0, 255).astype(np.uint8).reshape(H, W, 3)
    return arr

# ------------------- inicializaciones -------------------
def blurred_base_from_target(target_rgb, radius=1.0):
    # Base suave para evitar bloques: blur gaussiano leve sobre el objetivo
    base = Image.fromarray(target_rgb, "RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(base, dtype=np.uint8)

def seeds_from_resizes(target_rgb, H, W, jit=8.0, sizes=(8,16,32)):
    seeds = []
    for s in sizes:
        base = Image.fromarray(target_rgb).resize((s, s), Image.BILINEAR).resize((W, H), Image.BICUBIC)
        base = np.array(base, dtype=np.float32).reshape(-1)
        noise = np.random.normal(0.0, jit, size=base.shape).astype(np.float32)
        seeds.append(np.clip(base + noise, 0, 255))
    return seeds  # lista de vectores float32

def make_seed_pop_edges(pop, base_rgb, mask, jitter=8.0, seed_frac=0.85):
    proto = base_rgb[mask].reshape(-1, 3).astype(np.float32).reshape(-1)
    n_seed = max(1, int(pop * seed_frac))
    seeds = []
    for _ in range(n_seed):
        noise = np.random.normal(0.0, jitter, size=proto.shape).astype(np.float32)
        seeds.append(np.clip(proto + noise, 0, 255))
    n_rand = pop - n_seed
    if n_rand > 0:
        rand = np.random.uniform(0, 255, size=(n_rand, proto.size)).astype(np.float32)
        seeds.extend(list(rand))
    return np.vstack(seeds).astype(np.float32)

def make_seed_pop_full(pop, target_rgb, H, W, jitter=6.0, seed_frac=0.70, carry=None):
    base_list = [v.reshape(-1).astype(np.float32) for v in seeds_from_resizes(target_rgb, H, W, jit=jitter, sizes=(8,16,32))]
    if carry is not None:
        base_list.append(carry.reshape(-1).astype(np.float32))
    n_seed = max(1, int(pop * seed_frac))
    seeds = []
    for i in range(n_seed):
        proto = base_list[i % len(base_list)]
        noise = np.random.normal(0.0, jitter, size=proto.shape).astype(np.float32)
        seeds.append(np.clip(proto + noise, 0, 255))
    n_rand = pop - n_seed
    if n_rand > 0:
        rand = np.random.uniform(0, 255, size=(n_rand, H*W*3)).astype(np.float32)
        seeds.extend(list(rand))
    return np.vstack(seeds).astype(np.float32)

# ------------------- fitness -------------------
def make_fitness_edges(base_rgb, target_rgb, target_ycc, mask, wY, wC, wE, edge_ds):
    target_Y = target_ycc[:, :, 0]
    target_edges = grad_mag_uint8(target_Y, ds=edge_ds) if wE > 0 else None
    def fitness_func(ga_instance, solution, sol_idx):
        cand_rgb = genes_to_img_edges(base_rgb, solution, mask)
        cand_ycc = rgb_to_ycc(cand_rgb)
        eY = mse(cand_ycc[:, :, 0], target_Y)
        eC = mse(cand_ycc[:, :, 1:], target_ycc[:, :, 1:])
        eE = mse(grad_mag_uint8(cand_ycc[:, :, 0], ds=edge_ds), target_edges) if wE > 0 else 0.0
        err = wY*eY + wC*eC + wE*eE
        return 1.0 / (1.0 + err)
    return fitness_func

def make_fitness_full(target_rgb, target_ycc, wY, wC, wE, edge_ds):
    target_Y = target_ycc[:, :, 0]
    target_edges = grad_mag_uint8(target_Y, ds=edge_ds) if wE > 0 else None
    def fitness_func(ga_instance, solution, sol_idx):
        H, W = ga_instance.user_data["size"]
        cand_rgb = genes_to_img_full(solution, H, W)
        cand_ycc = rgb_to_ycc(cand_rgb)
        eY = mse(cand_ycc[:, :, 0], target_Y)
        eC = mse(cand_ycc[:, :, 1:], target_ycc[:, :, 1:])
        eE = mse(grad_mag_uint8(cand_ycc[:, :, 0], ds=edge_ds), target_edges) if wE > 0 else 0.0
        err = wY*eY + wC*eC + wE*eE
        return 1.0 / (1.0 + err)
    return fitness_func

# ------------------- correr una fase GA -------------------
def run_ga_edges(args, base_rgb, target_rgb, target_ycc, mask):
    H, W = target_rgb.shape[:2]
    num_genes = int(mask.sum()) * 3
    initial_pop = make_seed_pop_edges(args.popA, base_rgb, mask, jitter=args.jitterA, seed_frac=args.seed_fracA)
    fitness = make_fitness_edges(base_rgb, target_rgb, target_ycc, mask, args.wY, args.wC, args.wE, args.edge_ds)
    logs = []
    def on_generation(ga_inst):
        gen = ga_inst.generations_completed
        bf = ga_inst.best_solution()[1]
        logs.append((gen, float(bf)))
        if args.verbose and (gen % max(1, args.preview_every) == 0):
            sol = ga_inst.best_solution()[0]
            cand = genes_to_img_edges(base_rgb, sol, mask)
            Image.fromarray(cand).save(os.path.join(args.outdir, f"A_edges_prev_gen{gen:04d}.png"))
            print(f"[A] gen={gen:04d} fitness={bf:.6f}")
    ga = pygad.GA(
        num_generations=args.gensA,
        sol_per_pop=args.popA,
        num_parents_mating=args.parentsA,
        num_genes=num_genes,
        fitness_func=fitness,
        initial_population=initial_pop,
        gene_space={"low":0, "high":255},
        gene_type=int,
        parent_selection_type="rws",
        crossover_type="single_point",
        mutation_type="random",
        mutation_percent_genes=1,
        mutation_probability=0.15,
        keep_parents=4,
        on_generation=on_generation,
        random_seed=args.rand_seed
    )
    ga.user_data = {}
    t0 = time.time(); ga.run(); elapsed = time.time() - t0
    best_sol, best_fit, _ = ga.best_solution()
    best_rgb = genes_to_img_edges(base_rgb, best_sol, mask)
    return best_rgb, best_fit, logs, elapsed

def run_ga_full(args, seed_img_rgb, target_rgb, target_ycc):
    H, W = target_rgb.shape[:2]
    num_genes = H * W * 3
    # semillas desde resizes + carry del seed_img_rgb
    initial_pop = make_seed_pop_full(args.popB, target_rgb, H, W, jitter=args.jitterB,
                                     seed_frac=args.seed_fracB, carry=seed_img_rgb)
    fitness = make_fitness_full(target_rgb, target_ycc, args.wY, args.wC, args.wE, args.edge_ds)
    logs = []
    def on_generation(ga_inst):
        gen = ga_inst.generations_completed
        bf = ga_inst.best_solution()[1]
        logs.append((gen, float(bf)))
        if args.verbose and (gen % max(1, args.preview_every) == 0):
            sol = ga_inst.best_solution()[0]
            cand = genes_to_img_full(sol, H, W)
            Image.fromarray(cand).save(os.path.join(args.outdir, f"B_full_prev_gen{gen:04d}.png"))
            print(f"[B] gen={gen:04d} fitness={bf:.6f}")
    ga = pygad.GA(
        num_generations=args.gensB,
        sol_per_pop=args.popB,
        num_parents_mating=args.parentsB,
        num_genes=num_genes,
        fitness_func=fitness,
        initial_population=initial_pop,
        gene_space={"low":0, "high":255},
        gene_type=int,
        parent_selection_type="rank",
        crossover_type="two_points",
        mutation_type="random",
        mutation_percent_genes=1,
        mutation_probability=0.20,
        keep_parents=6,
        on_generation=on_generation,
        random_seed=args.rand_seed
    )
    ga.user_data = {"size": (H, W)}
    t0 = time.time(); ga.run(); elapsed = time.time() - t0
    best_sol, best_fit, _ = ga.best_solution()
    best_rgb = genes_to_img_full(best_sol, H, W)
    return best_rgb, best_fit, logs, elapsed

# ------------------- main -------------------
def main():
    ap = argparse.ArgumentParser(description="Smooth 64x64 GA (edge -> full pixels)")
    ap.add_argument("--target", required=True, type=str)
    ap.add_argument("--outdir", default="outputs", type=str)
    ap.add_argument("--img-size", nargs=2, type=int, default=[64,64], help="W H")

    # pesos fitness (YCbCr + borde)
    ap.add_argument("--wY", type=float, default=0.75)
    ap.add_argument("--wC", type=float, default=0.23)
    ap.add_argument("--wE", type=float, default=0.02)
    ap.add_argument("--edge-ds", type=int, default=1)

    # Fase A (edges)
    ap.add_argument("--edge-pct", type=float, default=0.50)  # proporción de píxeles en máscara
    ap.add_argument("--gensA", type=int, default=400)
    ap.add_argument("--popA", type=int, default=50)
    ap.add_argument("--parentsA", type=int, default=25)
    ap.add_argument("--seed-fracA", type=float, default=0.85)
    ap.add_argument("--jitterA", type=float, default=8.0)

    # Fase B (full pixels)
    ap.add_argument("--gensB", type=int, default=600)
    ap.add_argument("--popB", type=int, default=60)
    ap.add_argument("--parentsB", type=int, default=30)
    ap.add_argument("--seed-fracB", type=float, default=0.70)
    ap.add_argument("--jitterB", type=float, default=6.0)

    # varios
    ap.add_argument("--rand-seed", type=int, default=42)
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    W, H = args.img_size
    ensure_dir(args.outdir)
    target_rgb, target_ycc = load_target(args.target, (W, H))

    print("=== Smooth Pixel GA (64x64) ===")
    print(f"Target: {os.path.abspath(args.target)}")
    print(f"Outdir: {os.path.abspath(args.outdir)}")
    print(f"Tamaño: {W}x{H}")
    print(f"Pesos:  Y={args.wY}, C={args.wC}, Edge={args.wE}")
    print("================================")

    # Base suave + máscara de bordes
    base_rgb = blurred_base_from_target(target_rgb, radius=1.0)
    mask = edge_mask_from_target(target_ycc, pct=args.edge_pct, ds=1)

    # -------- Fase A: edges
    print(f"[A] Edge mask ~{args.edge_pct*100:.0f}% píxeles | gens={args.gensA}, pop={args.popA}")
    A_best_rgb, A_fit, A_logs, A_time = run_ga_edges(args, base_rgb, target_rgb, target_ycc, mask)
    stamp = timestamp()
    prefA = os.path.join(args.outdir, f"A_edges_{stamp}")
    Image.fromarray(A_best_rgb).save(prefA + "_best.png")
    with open(prefA + "_fitness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["generation","best_fitness"]); w.writerows(A_logs)

    # -------- Fase B: full
    print(f"[B] Full pixels | gens={args.gensB}, pop={args.popB}")
    B_best_rgb, B_fit, B_logs, B_time = run_ga_full(args, A_best_rgb, target_rgb, target_ycc)

    # métricas finales y guardado
    B_ycc = rgb_to_ycc(B_best_rgb)
    eY = mse(B_ycc[:,:,0], target_ycc[:,:,0])
    eC = mse(B_ycc[:,:,1:], target_ycc[:,:,1:])
    psnrY = 20.0*math.log10(255.0) - 10.0*math.log10(max(eY,1e-9))

    prefB = os.path.join(args.outdir, f"B_full_{stamp}")
    Image.fromarray(B_best_rgb).save(prefB + "_best.png")
    side = Image.new("RGB", (W*2, H))
    side.paste(Image.fromarray(target_rgb), (0,0))
    side.paste(Image.fromarray(B_best_rgb), (W,0))
    side.save(prefB + "_side_by_side.png")

    with open(prefB + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "img_size":[W,H],
            "A":{"edge_pct":args.edge_pct, "elapsed_sec":A_time, "best_fit":A_fit},
            "B":{"elapsed_sec":B_time, "best_fit":B_fit},
            "final":{"mse_Y":eY, "mse_C":eC, "psnr_Y":psnrY}
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] PSNR(Y)={psnrY:.2f} dB | A:{A_time:.1f}s  B:{B_time:.1f}s")
    print(f"A best: {prefA}_best.png")
    print(f"B best: {prefB}_best.png")
    print(f"Side:   {prefB}_side_by_side.png")
    print(f"Metrics:{prefB}_metrics.json")
    print(f"Fitness:{prefB}_fitness.csv (A)")

if __name__ == "__main__":
    main()
