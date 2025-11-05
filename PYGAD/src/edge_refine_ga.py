# edge_refine_ga.py — Refinado por píxeles “edge-aware” (rápido y con alta calidad 64×64)
# Requisitos: pip install pygad pillow numpy
import os, argparse, csv, json, time, math
import numpy as np
from PIL import Image
import pygad

def ensure_dir(p): os.makedirs(p, exist_ok=True)
def timestamp():
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

# ---------- Carga / conversiones ----------
def load_target(path, size_hw):
    img = Image.open(path).convert("RGB").resize(size_hw, Image.BICUBIC)
    rgb = np.array(img, dtype=np.uint8)
    ycc = np.array(img.convert("YCbCr"), dtype=np.uint8)
    return rgb, ycc  # (H,W,3)

def rgb_to_ycc(rgb):
    return np.array(Image.fromarray(rgb, mode="RGB").convert("YCbCr"), dtype=np.uint8)

def ycc_to_rgb(ycc):
    return np.array(Image.fromarray(ycc, mode="YCbCr").convert("RGB"), dtype=np.uint8)

# ---------- Base por bloques (muy rápido) ----------
def block_base_from_target(target_ycc, block):
    H, W, _ = target_ycc.shape
    nb_h, nb_w = H//block, W//block
    a = target_ycc.reshape(nb_h, block, nb_w, block, 3).astype(np.float32)
    mu = a.mean(axis=(1,3)).astype(np.uint8)            # (nb_h, nb_w, 3)
    base_ycc = np.repeat(np.repeat(mu, block, 0), block, 1)
    base_rgb = ycc_to_rgb(base_ycc)
    return base_rgb  # uint8

# ---------- Bordes / máscara ----------
def grad_mag_uint8(y_uint8, ds=1):
    y = y_uint8.astype(np.float32)[::ds, ::ds]
    gy = np.zeros_like(y); gx = np.zeros_like(y)
    gy[:-1,:] = y[1:,:] - y[:-1,:]
    gx[:,:-1] = y[:,1:] - y[:,:-1]
    mag = np.sqrt(gx*gx + gy*gy)
    if mag.max() > 0: mag = mag/mag.max()*255
    return mag.astype(np.uint8)

def edge_mask_from_target(target_ycc, pct=0.25, ds=1):
    """Devuelve máscara booleana HxW con ~pct de píxeles (los de mayor gradiente)."""
    Y = target_ycc[:,:,0]
    G = grad_mag_uint8(Y, ds=ds).astype(np.float32)
    if ds > 1:
        # reescala máscara al tamaño original
        G = np.array(Image.fromarray(G.astype(np.uint8)).resize((Y.shape[1], Y.shape[0]), Image.NEAREST), dtype=np.float32)
    thr = np.percentile(G, 100*(1-pct))
    mask = G >= thr
    return mask

# ---------- Genes <-> imagen ----------
def genes_to_rgb(base_rgb, genes, mask):
    cand = base_rgb.copy()
    g = np.clip(np.rint(genes), 0, 255).astype(np.uint8).reshape((-1,3))
    cand[mask] = g
    return cand

# ---------- Fitness ----------
def mse(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    return float(np.mean((a-b)**2))

def make_fitness(target_rgb, target_ycc, mask, wY, wC, wE, edge_ds):
    target_Y = target_ycc[:,:,0]
    target_edges = grad_mag_uint8(target_Y, ds=edge_ds) if wE>0 else None

    def fitness_func(ga_inst, solution, sol_idx):
        # reconstruye solo los píxeles en máscara (el resto = base_record en ga_inst.user_data)
        cand_rgb = genes_to_rgb(ga_inst.user_data["base_rgb"], solution, mask)
        cand_ycc = rgb_to_ycc(cand_rgb)
        eY = mse(cand_ycc[:,:,0], target_Y)
        eC = mse(cand_ycc[:,:,1:], target_ycc[:,:,1:])
        if wE>0:
            eE = mse(grad_mag_uint8(cand_ycc[:,:,0], ds=edge_ds), target_edges)
        else:
            eE = 0.0
        err = wY*eY + wC*eC + wE*eE
        return 1.0/(1.0 + err)
    return fitness_func

# ---------- Población inicial ----------
def make_seed_pop(pop, base_rgb, mask, jitter=8.0, seed_frac=0.85):
    proto = base_rgb[mask].reshape(-1,3).astype(np.float32).reshape(-1)  # valores base en máscara
    seeds = []
    n_seed = max(1, int(pop*seed_frac))
    for _ in range(n_seed):
        noise = np.random.normal(0.0, jitter, size=proto.shape).astype(np.float32)
        cand  = np.clip(proto + noise, 0, 255)
        seeds.append(cand)
    n_rand = pop - n_seed
    if n_rand>0:
        rand = np.random.uniform(0,255,size=(n_rand, proto.size)).astype(np.float32)
        seeds.extend(list(rand))
    return np.vstack(seeds).astype(np.float32)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Refinado por píxeles edge-aware en 64×64")
    ap.add_argument("--target", required=True, type=str)
    ap.add_argument("--outdir", default="outputs", type=str)
    ap.add_argument("--img-size", nargs=2, type=int, default=[64,64], help="W H")
    ap.add_argument("--base-block", type=int, default=8, help="bloque para la base (8 o 4)")
    ap.add_argument("--edge-pct", type=float, default=0.25, help="porción de píxeles a optimizar (0–1)")
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--parents", type=int, default=30)
    ap.add_argument("--wY", type=float, default=0.70)
    ap.add_argument("--wC", type=float, default=0.28)
    ap.add_argument("--wE", type=float, default=0.02)
    ap.add_argument("--edge-ds", type=int, default=1)
    ap.add_argument("--seed-frac", type=float, default=0.85)
    ap.add_argument("--jitter", type=float, default=8.0)
    ap.add_argument("--rand-seed", type=int, default=42)
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    W, H = args.img_size
    ensure_dir(args.outdir)
    np.random.seed(args.rand_seed)

    target_rgb, target_ycc = load_target(args.target, (W,H))
    base_rgb = block_base_from_target(target_ycc, block=args.base_block)
    mask = edge_mask_from_target(target_ycc, pct=args.edge_pct, ds=1)

    num_genes = int(mask.sum())*3
    print("=== Edge-aware Pixel Refinement ===")
    print(f"Target: {os.path.abspath(args.target)}")
    print(f"Outdir: {os.path.abspath(args.outdir)}")
    print(f"Tamaño: {W}x{H} | Base block: {args.base_block}")
    print(f"Genes activos: {num_genes}  (~{args.edge_pct*100:.1f}% de píxeles)")
    print(f"Pesos: Y={args.wY}, C={args.wC}, Edge={args.wE}")
    print("===================================")

    initial_pop = make_seed_pop(args.pop, base_rgb, mask, jitter=args.jitter, seed_frac=args.seed_frac)
    fit = make_fitness(target_rgb, target_ycc, mask, args.wY, args.wC, args.wE, args.edge_ds)

    logs = []
    def on_generation(ga_inst):
        gen = ga_inst.generations_completed
        bf  = ga_inst.best_solution()[1]
        logs.append((gen, float(bf)))
        if args.verbose and (gen % max(1,args.preview_every) == 0):
            sol = ga_inst.best_solution()[0]
            cand = genes_to_rgb(ga_inst.user_data["base_rgb"], sol, mask)
            Image.fromarray(cand).save(os.path.join(args.outdir, f"edge_preview_gen{gen:04d}.png"))
            print(f"[edge] gen={gen:04d} fitness={bf:.6f}")

    ga = pygad.GA(
        num_generations=args.gens,
        sol_per_pop=args.pop,
        num_parents_mating=args.parents,
        num_genes=num_genes,
        fitness_func=fit,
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
    # Guarda la base en user_data para construir candidatos rápido
    ga.user_data = {"base_rgb": base_rgb}

    t0 = time.time()
    ga.run()
    elapsed = time.time()-t0

    best_sol, best_fit, _ = ga.best_solution()
    best_rgb = genes_to_rgb(base_rgb, best_sol, mask)
    best_ycc = rgb_to_ycc(best_rgb)

    # métricas
    eY = mse(best_ycc[:,:,0], target_ycc[:,:,0])
    eC = mse(best_ycc[:,:,1:], target_ycc[:,:,1:])
    eE = mse(grad_mag_uint8(best_ycc[:,:,0], ds=args.edge_ds),
             grad_mag_uint8(target_ycc[:,:,0], ds=args.edge_ds)) if args.wE>0 else 0.0
    psnrY = 20.0*math.log10(255.0) - 10.0*math.log10(max(eY,1e-9))

    stamp = timestamp()
    prefix = os.path.join(args.outdir, f"edge_{stamp}")
    Image.fromarray(base_rgb).save(prefix+"_base.png")
    Image.fromarray(best_rgb).save(prefix+"_best.png")
    side = Image.new("RGB", (W*2,H)); side.paste(Image.fromarray(target_rgb),(0,0)); side.paste(Image.fromarray(best_rgb),(W,0))
    side.save(prefix+"_side_by_side.png")

    with open(prefix+"_metrics.json","w",encoding="utf-8") as f:
        json.dump({
            "img_size":[W,H],
            "genes_active": num_genes,
            "weights":{"wY":args.wY,"wC":args.wC,"wE":args.wE},
            "mse_Y": eY, "mse_C": eC, "mse_edge": eE, "psnr_Y": psnrY,
            "elapsed_sec": elapsed
        }, f, ensure_ascii=False, indent=2)
    with open(prefix+"_fitness.csv","w",newline="",encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["generation","best_fitness"]); w.writerows(logs)

    print(f"\n[OK] fitness={best_fit:.6f} | PSNR(Y)={psnrY:.2f} dB | time={elapsed:.1f}s")
    print(f"Base:     {prefix}_base.png")
    print(f"Final:    {prefix}_best.png")
    print(f"Comparar: {prefix}_side_by_side.png")
    print(f"Métricas: {prefix}_metrics.json")
    print(f"Fit log:  {prefix}_fitness.csv")

if __name__ == "__main__":
    main()
