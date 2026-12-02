"""OLV-6 — export ONNX du Siamese v2, coût pour 1 000 arbres et mémoire (fiche OLV-6 §1.3.4, socle A1.6).

1. Exporte chacun des 5 modèles de l'ensemble v2 en ONNX (opset 17, lot dynamique) et vérifie l'équivalence
   des scores PyTorch / ONNX Runtime sur les 10 205 arbres test.
2. Mesure le coût pour 1 000 arbres (patches déjà extraits) : PyTorch et ONNX Runtime, 1 et 8 threads.
3. Mesure la mémoire : pic de mémoire de travail du processus (Windows peak_wset) dans un sous-processus
   neuf par méthode, au-delà de la mémoire occupée après chargement des données.
Sortie : outputs/runs/improved_v1/experiments/onnx/
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_improved as ti  # noqa: E402

OUT = ti.RUN / "experiments" / "onnx"
OUT.mkdir(parents=True, exist_ok=True)


def load_test():
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    tst = frame[frame.split == "test"].reset_index(drop=True)
    idx = tst.patch_index.to_numpy(int)
    ck = torch.load(ti.MODELS / "siamese_ensemble_best.pt", weights_only=False)
    mean = torch.tensor(ck["rgb_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(ck["rgb_std"], dtype=torch.float32).view(1, 3, 1, 1)
    a = (torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2019.npy", mmap_mode="r")[idx]).float() / 255 - mean) / std
    b = (torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2021.npy", mmap_mode="r")[idx]).float() / 255 - mean) / std
    return tst, ck, a.contiguous(), b.contiguous()


def models_from(ck):
    out = []
    for sd in ck["state_dicts"]:
        m = ti.SiameseV2(16, 0.3); m.load_state_dict(sd); m.eval(); out.append(m)
    return out


def timeit(fn, reps):
    fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


def mem_child(method):
    """Sous-processus neuf : mémoire ajoutée par le chargement du modèle et l'inférence d'un lot de 1 000 arbres
    (pic de RSS échantillonné toutes les 0,5 ms, par rapport à l'état « données chargées, modèle absent »)."""
    import gc, threading
    import psutil
    proc = psutil.Process()
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv", usecols=["split", "patch_index"])
    idx = frame[frame.split == "test"].patch_index.to_numpy(int)[:1000]
    del frame
    ck = torch.load(ti.MODELS / "siamese_ensemble_best.pt", weights_only=False)
    mean = torch.tensor(ck["rgb_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(ck["rgb_std"], dtype=torch.float32).view(1, 3, 1, 1)
    a = ((torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2019.npy", mmap_mode="r")[idx]).float() / 255 - mean) / std).contiguous()
    b = ((torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2021.npy", mmap_mode="r")[idx]).float() / 255 - mean) / std).contiguous()
    torch.set_num_threads(8); torch.set_grad_enabled(False)
    gc.collect(); time.sleep(0.5)
    base = proc.memory_info().rss
    pw0 = proc.memory_info().peak_wset
    peak = [base]; stop = threading.Event()
    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.0005)
    th = threading.Thread(target=poll); th.start()
    if method in ("torch_v2", "torch_ens5"):
        ms = models_from(ck)[: 1 if method == "torch_v2" else 5]
        for _ in range(3):
            [m(a, b) for m in ms]
    else:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 8
        if method.endswith("_noarena"):
            so.enable_cpu_mem_arena = False
        n = 1 if method.startswith("onnx_v2") else 5
        sess = [ort.InferenceSession(str(OUT / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"]) for k in range(n)]
        an, bn = a.numpy(), b.numpy()
        for _ in range(3):
            [s_.run(None, {"patch_2019": an, "patch_2021": bn}) for s_ in sess]
    stop.set(); th.join()
    pw1 = proc.memory_info().peak_wset
    print(json.dumps({"method": method, "base_mb": base / 2**20, "peak_wset_avant_mb": pw0 / 2**20, "peak_wset_apres_mb": pw1 / 2**20,
                      "extra_mb": (max(pw1, peak[0]) - base) / 2**20}))


def main():
    import onnxruntime as ort
    tst, ck, a, b = load_test()
    models = models_from(ck)
    # 1. export + équivalence
    rows_eq = []
    for k, m in enumerate(models):
        path = OUT / f"siamese_v2_seed{k}.onnx"
        torch.onnx.export(m, (a[:2], b[:2]), str(path), input_names=["patch_2019", "patch_2021"], output_names=["logit"],
                          dynamic_axes={"patch_2019": {0: "n"}, "patch_2021": {0: "n"}, "logit": {0: "n"}}, opset_version=17,
                          dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            pt = torch.sigmoid(m(a, b)).numpy()
        ox = 1 / (1 + np.exp(-sess.run(None, {"patch_2019": a.numpy(), "patch_2021": b.numpy()})[0]))
        rows_eq.append({"seed": k, "taille_Mo": path.stat().st_size / 2**20, "ecart_max_score": float(np.abs(pt - ox).max()),
                        "decisions_differentes": int(((pt >= ck["thresholds"]["f1_opt"]) != (ox >= ck["thresholds"]["f1_opt"])).sum())})
    eq = pd.DataFrame(rows_eq); eq.to_csv(OUT / "equivalence_onnx.csv", index=False); print(eq)

    # 2. coût pour 1 000 arbres
    a1k, b1k = a[:1000].contiguous(), b[:1000].contiguous()
    an, bn = a1k.numpy(), b1k.numpy()
    rows = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        sess = [ort.InferenceSession(str(OUT / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"]) for k in range(5)]
        with torch.inference_mode():
            t_pt1 = timeit(lambda: models[0](a1k, b1k), 10)
            t_pt5 = timeit(lambda: [m(a1k, b1k) for m in models], 5)
            t_pt_one = timeit(lambda: models[0](a1k[:1], b1k[:1]), 200)
        t_ox1 = timeit(lambda: sess[0].run(None, {"patch_2019": an, "patch_2021": bn}), 10)
        t_ox5 = timeit(lambda: [s.run(None, {"patch_2019": an, "patch_2021": bn}) for s in sess], 5)
        t_ox_one = timeit(lambda: sess[0].run(None, {"patch_2019": an[:1], "patch_2021": bn[:1]}), 200)
        rows += [{"moteur": "PyTorch", "modele": "v2 (1 modèle)", "threads": threads, "s_pour_1000_arbres": t_pt1, "ms_1_arbre": 1000 * t_pt_one},
                 {"moteur": "PyTorch", "modele": "v2 ensemble 5", "threads": threads, "s_pour_1000_arbres": t_pt5, "ms_1_arbre": float("nan")},
                 {"moteur": "ONNX Runtime", "modele": "v2 (1 modèle)", "threads": threads, "s_pour_1000_arbres": t_ox1, "ms_1_arbre": 1000 * t_ox_one},
                 {"moteur": "ONNX Runtime", "modele": "v2 ensemble 5", "threads": threads, "s_pour_1000_arbres": t_ox5, "ms_1_arbre": float("nan")}]
    cost = pd.DataFrame(rows); print(cost.round(4))

    # 3. mémoire (sous-processus neufs)
    mem = []
    for method in ("torch_v2", "torch_ens5", "onnx_v2", "onnx_ens5", "onnx_v2_noarena", "onnx_ens5_noarena"):
        r = subprocess.run([sys.executable, __file__, "--mem", method], capture_output=True, text=True, check=True)
        mem.append(json.loads(r.stdout.strip().splitlines()[-1]))
    mem = pd.DataFrame(mem); print(mem.round(1))
    mem.to_csv(OUT / "memoire.csv", index=False)
    cost.to_csv(OUT / "cout_1000_arbres.csv", index=False)


if __name__ == "__main__":
    if len(ARGS) > 1 and ARGS[0] == "--mem":
        mem_child(ARGS[1])
    else:
        main()
