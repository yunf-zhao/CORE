import argparse
import gc
import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.random_projection import SparseRandomProjection

from utils.data import load_dataset, split_data
from utils.metrics import auc_performance, f1_performance
from model import KNNGateRecon

warnings.filterwarnings("ignore")

def _dvs_select(X, target_dim):
    n_features = X.shape[1]
    actual_dim = min(target_dim, n_features)

    variances = np.var(X, axis=0)
    corr_matrix = np.abs(np.corrcoef(X.T))
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    np.fill_diagonal(corr_matrix, 0.0)

    selected = []
    mask = np.ones(n_features, dtype=bool)

    for _ in range(actual_dim):
        cand = np.where(mask)[0]
        rel = variances[cand]

        if selected:
            red = np.max(corr_matrix[np.ix_(cand, selected)], axis=1)
        else:
            red = np.zeros(len(cand))

        scores = rel * (1.0 - red)
        best = cand[np.argmax(scores)]
        selected.append(best)
        mask[best] = False

    return np.array(selected)


def fit_dvs(X_train, target_dim, random_state=0):
    n_features = X_train.shape[1]

    rp_transformer = None
    if n_features < target_dim:
        D_prime = max(256, target_dim * 2)
        rp_transformer = SparseRandomProjection(n_components=D_prime, random_state=random_state)
        X_train = rp_transformer.fit_transform(X_train)
        n_features = X_train.shape[1]

    actual_dim = min(target_dim, n_features)
    selected = _dvs_select(X_train, actual_dim)

    feat_mean = np.mean(X_train[:, selected], axis=0)
    feat_std = np.std(X_train[:, selected], axis=0) + 1e-8

    return {
        'rp_transformer': rp_transformer,
        'selected': selected,
        'feat_mean': feat_mean,
        'feat_std': feat_std,
        'target_dim': target_dim,
        'actual_dim': actual_dim,
    }


def transform_dvs(X, info):
    if info['rp_transformer'] is not None:
        X = info['rp_transformer'].transform(X)

    X_out = (X[:, info['selected']] - info['feat_mean']) / info['feat_std']

    if info['actual_dim'] < info['target_dim']:
        pad = np.zeros((X_out.shape[0], info['target_dim'] - info['actual_dim']), dtype=X_out.dtype)
        X_out = np.hstack([X_out, pad])

    return X_out.astype("float32")


def load_dataset_unified(dataset, seed, data_dir):

    if dataset in ["Hepatitis", "lympho", "campaign", "SpamBase","fraud"]:
        unified_scaler = 'standard'
    elif dataset in ["cardio", "mammography", "Parkinson", "backdoor", "glass", "Wilt","yeast","census","cover"]:
        unified_scaler = 'quantile'
    elif dataset in ["arrhythmia", "breastw", "mnist", "pendigits",  "WDBC", "speech","satimage-2", "WPBC"]:
        unified_scaler = 'none'
    else:
        unified_scaler = 'minmax'

    scaler_mapping = {'std': 'std', 'standard': 'std', 'minmax': 'minmax',
                      'quantile': 'quan', 'none': 'none'}
    scaler_type = scaler_mapping.get(unified_scaler, 'none')

    train_x, train_y, test_x, test_y = load_dataset(
        dataset, seed, data_dir=data_dir, knn_k=10, scaler_type=scaler_type
    )

    return split_data(seed, all_train_x=train_x, all_train_y=train_y,
                      all_test_x=test_x, all_test_y=test_y)


def _backup_and_reset_csv(path, columns, backup=False):
    if path is None:
        return
    if os.path.exists(path):
        if backup:
            os.replace(path, f"{path}.{time.strftime('%Y%m%d-%H%M%S')}.bak")
        else:
            os.remove(path)
    pd.DataFrame(columns=list(columns)).to_csv(path, index=False)



def run_experiment(
    *, seed, source_datasets, target_datasets, n_epochs, lr, wd, data_dir,
    feat_dim=120, embed_dim=128, hidden_dims=None, dropout=0.1,
    use_residual=True, knn_k=10, temperature=1.0,
    gate_init_bias=2.0, detailed_output_file=None,
    save_detailed=True, batch_size=8000, verbose=True
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if hidden_dims is None:
        hidden_dims = [256, 128]

    model = KNNGateRecon(
        feat_dim=feat_dim, hidden_dims=hidden_dims, embed_dim=embed_dim,
        dropout=dropout, use_residual=use_residual, knn_k=knn_k,
        temperature=temperature, gate_init_bias=gate_init_bias,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr * 0.1)


    if verbose:
        print("="*20,f"Seed {seed}","="*20)
        print(f"  Device={device}, feat_dim={feat_dim}, embed_dim={embed_dim}")
        print(f"  knn_k={knn_k}, gate_init_bias={gate_init_bias}")
        print(f"  LR={lr}, WD={wd}")

    # -- load source dataset ---
    train_batch_cache = {}

    if verbose:
        print(f"--- Loading source datasets ---")

    for ds in source_datasets:
        train_x_raw, _, _, _, _, _ = load_dataset_unified(ds, seed, data_dir)
        if train_x_raw.shape[0] < 10:
            if verbose:
                print(f"  [SKIP] {ds}: n={train_x_raw.shape[0]}")
            continue

        info = fit_dvs(train_x_raw, feat_dim, random_state=seed)
        train_x = transform_dvs(train_x_raw, info)
        train_batch_cache[ds] = train_x
    if verbose:
        print(f"  Loaded {len(train_batch_cache)} datasets")

    # --- training ----
    train_start = time.perf_counter()
    if verbose:
        print(f"--- Training ({n_epochs} epochs) ---")

    for epoch in range(n_epochs):
        model.train()
        shuffled = np.random.permutation(list(train_batch_cache.keys()))
        epoch_loss = 0.0
        n_batches = 0

        for name in shuffled:
            data = train_batch_cache[name]
            n_samples = data.shape[0]

            perm = np.random.permutation(n_samples)
            n_ctx = max(10, int(n_samples * 0.15))
            ctx_idx = perm[:n_ctx]
            qry_idx = perm[n_ctx:]

            x_context = torch.tensor(data[ctx_idx], dtype=torch.float32, device=device)
            x_query = torch.tensor(data[qry_idx], dtype=torch.float32, device=device)

            optimizer.zero_grad()
            loss = model.get_train_loss(x_query, x_context)

            if loss.requires_grad and not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            del x_context
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        if verbose and ((epoch + 1) == 1 or (epoch + 1) == n_epochs or (epoch + 1) % 10 == 0):
            model.eval()
            first_ds = list(train_batch_cache.keys())[0]
            sample = torch.tensor(
                train_batch_cache[first_ds][:min(500, len(train_batch_cache[first_ds]))],
                dtype=torch.float32, device=device
            )
            gs = model.get_gate_stats(sample)
            model.train()
            print(f"  Epoch {epoch+1}/{n_epochs}  loss={avg_loss:.4f}  gate={gs['mean']:.3f}  lr={scheduler.get_last_lr()[0]:.2e}")

    train_time = time.perf_counter() - train_start
    model.eval()
    if verbose:
        print(f"  Training done in {train_time:.2f}s")

    # ----------- eval -----------
    headers = ["Dataset", "Seed", "AUROC", "AUPRC", "F1"]
    if detailed_output_file and save_detailed:
        parent = os.path.dirname(str(detailed_output_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        if not os.path.exists(detailed_output_file):
            pd.DataFrame(columns=headers).to_csv(detailed_output_file, index=False)

    auroc_list, auprc_list, f1_list = [], [], []

    if verbose:
        print(f"--- Evaluating ---")

    for ds in target_datasets:
        try:
            train_x_raw, _, _, _, test_x_raw, test_y = load_dataset_unified(ds, seed, data_dir)
            info = fit_dvs(train_x_raw, feat_dim, random_state=seed)
            train_x = transform_dvs(train_x_raw, info)
            test_x = transform_dvs(test_x_raw, info)

            n_test = test_x.shape[0]
            support_x = torch.tensor(train_x, dtype=torch.float32, device=device)
            support_cache = model.encode_support(support_x)
            test_scores_parts = []
            with torch.no_grad():
                for start in range(0, n_test, batch_size):
                    end = min(n_test, start + batch_size)
                    query_x = torch.tensor(test_x[start:end], dtype=torch.float32, device=device)
                    scores = model.get_test_score_with_cached_support(query_x, support_cache, support_x)

                    if torch.isnan(scores).any():
                        scores = torch.zeros_like(scores)
                    test_scores_parts.append(scores.detach().cpu().numpy())
                    del query_x, scores
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            del support_x, support_cache
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            test_scores = np.concatenate(test_scores_parts) if test_scores_parts else np.zeros((0,))
            test_scores = np.nan_to_num(test_scores, nan=0.0, posinf=0.0, neginf=0.0)

            if len(np.unique(test_y)) > 1:
                auroc, auprc = auc_performance(test_scores, test_y)
                best_f1 = f1_performance(test_scores, test_y)
            else:
                auroc, auprc, best_f1 = 0.5, 0.0, 0.0

            if verbose:
                print(f"> {ds}:  AUROC={float(auroc):.4f}, AUPRC={float(auprc):.4f}, F1={float(best_f1):.4f},")

            row = {"Dataset": ds, "Seed": seed,
                   "AUROC": round(float(auroc), 4),
                   "AUPRC": round(float(auprc), 4),
                   "F1": round(float(best_f1), 4)}

            if detailed_output_file and save_detailed:
                pd.DataFrame([row]).to_csv(detailed_output_file, mode="a", header=False, index=False)

            auroc_list.append(float(auroc))
            auprc_list.append(float(auprc))
            f1_list.append(float(best_f1))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            if verbose:
                print(f"  [ERROR] {ds}: {e}")
            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()

    avg_auroc = float(np.mean(auroc_list)) if auroc_list else float("nan")
    avg_auprc = float(np.mean(auprc_list)) if auprc_list else float("nan")
    avg_f1 = float(np.mean(f1_list)) if f1_list else float("nan")

    if verbose:
        print(f"  AVG: AUROC={avg_auroc:.4f} AUPRC={avg_auprc:.4f} F1={avg_f1:.4f}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "seed": seed, "avg_auroc": avg_auroc, "avg_auprc": avg_auprc, "avg_f1": avg_f1,
        "src_load_time": 0, "train_time": train_time, "seed_time": 0,
    }


def generate_final_summary(detailed_csv, summary_csv):
    if not os.path.exists(detailed_csv):
        print(f"[WARN] {detailed_csv} not found")
        return

    df = pd.read_csv(detailed_csv)
    if df.empty:
        print("[WARN] No results.")
        return

    rows = []
    for ds in df["Dataset"].unique():
        sub = df[df["Dataset"] == ds]
        rows.append({
            "Dataset": ds,
            "AUROC_Mean": round(sub["AUROC"].mean(), 4),
            "AUROC_Std": round(sub["AUROC"].std(), 4),
            "AUPRC_Mean": round(sub["AUPRC"].mean(), 4),
            "AUPRC_Std": round(sub["AUPRC"].std(), 4),
            "F1_Mean": round(sub["F1"].mean(), 4),
            "F1_Std": round(sub["F1"].std(), 4),
        })

    rows.append({
        "Dataset": "AVERAGE",
        "AUROC_Mean": round(df["AUROC"].mean(), 4),
        "AUROC_Std": round(df.groupby("Seed")["AUROC"].mean().std(), 4),
        "AUPRC_Mean": round(df["AUPRC"].mean(), 4),
        "AUPRC_Std": round(df.groupby("Seed")["AUPRC"].mean().std(), 4),
        "F1_Mean": round(df["F1"].mean(), 4),
        "F1_Std": round(df.groupby("Seed")["F1"].mean().std(), 4),
    })

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_csv, index=False)
    print(f"\nSummary → {summary_csv}")
    print(summary.tail(1))


def main():
    p = argparse.ArgumentParser(description="CORE")

    p.add_argument("--data_dir", type=str, default='../Tabular_Data/')
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--feat_dim", type=int, default=80)
    p.add_argument("--unified_scaler", type=str, default='quantile',
                   choices=['std', 'minmax', 'quantile', 'none'])

    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=8000)

    p.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 128])
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--use_residual", type=bool, default=True)

    p.add_argument("--knn_k", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gate_init_bias", type=float, default=0.0)

    p.add_argument("--output_csv", type=str, default="result_detailed.csv")
    p.add_argument("--summary_csv", type=str, default="results_summary.csv")
    p.add_argument("--efficiency_csv", type=str, default="efficiency_v22.csv")
    p.add_argument("--quiet", type=bool, default=False)

    args = p.parse_args()

    all_datasets = [
        "abalone", "arrhythmia", "breastw", "cardio", "census", "donors", "fault", "Hepatitis",
        "lympho", "mammography", "mnist", "musk", "optdigits", "Parkinson", "pendigits", "pima",
        "satimage-2", "shuttle", "thyroid", "wbc", "WDBC", "WPBC", "yeast", "backdoor",
        "campaign", "cover", "glass", "ionosphere", "SpamBase", "speech", "vowels", "Wilt"
    ]


    source_datasets = ["vertebral", "annthyroid", "comm.and.crime", "Cardiotocography", "wine", "imgseg", "satellite"]
    target_datasets = [d for d in all_datasets if d not in source_datasets]

    verbose = not args.quiet

    headers = ["Dataset", "Seed", "AUROC", "AUPRC", "F1"]
    _backup_and_reset_csv(args.output_csv, headers)
    if args.efficiency_csv and os.path.exists(args.efficiency_csv):
        os.remove(args.efficiency_csv)

    all_results = []
    for seed in args.seeds:
        result = run_experiment(
            seed=seed, source_datasets=source_datasets, target_datasets=target_datasets,
            n_epochs=args.n_epochs, lr=args.lr, wd=args.wd, data_dir=args.data_dir,
            feat_dim=args.feat_dim, embed_dim=args.embed_dim, hidden_dims=args.hidden_dims,
            dropout=args.dropout, use_residual=args.use_residual, knn_k=args.knn_k,
            temperature=args.temperature,
            gate_init_bias=args.gate_init_bias,
            detailed_output_file=args.output_csv, save_detailed=True,
            batch_size=args.batch_size, verbose=verbose
        )
        all_results.append(result)
    generate_final_summary(args.output_csv, args.summary_csv)

if __name__ == "__main__":
    main()
