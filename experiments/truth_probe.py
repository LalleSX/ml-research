"""Linear probes for truth: where in the network is "this statement is true" linearly readable?

    uv run experiments/truth_probe.py
    uv run experiments/truth_probe.py --train-frac 0.5 --l2 0.05

Why labs do it: probing is the workhorse of interpretability and of cheap monitors (lie / truth
detectors, Azaria & Mitchell 2023; Marks & Tegmark 2023 "The geometry of truth"; Burns et al. 2022).
This does it with the controls a reviewer would ask for:
  * per-layer logistic-regression probe and a mass-mean (difference-of-means) probe on last-token
    residuals of "The city of X is in Y." statements, split by city so no city leaks across splits,
  * a shuffled-label control probe (Hewitt & Liang 2019): selectivity = real - control accuracy,
  * out-of-distribution transfer: train on cities, test on arithmetic ("37 + 45 = 82."),
  * a behavioural baseline: the model's own True/False answer when asked about each statement.
Saves a JSON run plus a per-layer accuracy plot next to it.
"""

import argparse
import random

import torch
import torch.nn.functional as F
from tasks import arithmetic_statements, city_statements, common_args, dry_run_exit

from lab import build_prompt, load, log_run
from lab.evals import choice_probs, last_token_hidden

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--train-frac", type=float, default=0.6, help="fraction of cities used for training")
ap.add_argument("--l2", type=float, default=1e-2)
ap.add_argument("--n-arith", type=int, default=120)
args = ap.parse_args()

cities = city_statements(seed=args.seed)
arith = arithmetic_statements(args.n_arith, seed=args.seed)
if args.limit:
    cities, arith = cities[: args.limit], arith[: args.limit]
groups = sorted({s["group"] for s in cities})
random.Random(args.seed).shuffle(groups)
train_groups = set(groups[: int(len(groups) * args.train_frac)])
tr = [i for i, s in enumerate(cities) if s["group"] in train_groups]
te = [i for i, s in enumerate(cities) if s["group"] not in train_groups]
dry_run_exit(args, cities[:4] + arith[:2], note=f"cities: {len(tr)} train / {len(te)} test statements; arithmetic: {len(arith)}:",
             show=6)


def fit_logreg(X, y, l2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xs @ w + b, y) + l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda Z: (((Z - mu) / sd) @ w + b) > 0


def fit_mass_mean(X, y):
    t, f = X[y == 1].mean(0), X[y == 0].mean(0)
    d, mid = t - f, (t + f) / 2
    return lambda Z: ((Z - mid) @ d) > 0


def acc(pred, y):
    return float((pred.float() == y).float().mean())


lm = load()
Xc = last_token_hidden(lm, [s["text"] for s in cities], batch_size=args.batch_size)  # [n, L+1, d]
Xa = last_token_hidden(lm, [s["text"] for s in arith], batch_size=args.batch_size)
yc = torch.tensor([s["label"] for s in cities], dtype=torch.float32)
ya = torch.tensor([s["label"] for s in arith], dtype=torch.float32)
y_shuf = yc[tr][torch.randperm(len(tr), generator=torch.Generator().manual_seed(args.seed))]

per_layer = []
for layer in range(Xc.shape[1]):
    Xtr, Xte, Xar = Xc[tr, layer], Xc[te, layer], Xa[:, layer]
    lr, mm = fit_logreg(Xtr, yc[tr], args.l2), fit_mass_mean(Xtr, yc[tr])
    ctrl = fit_logreg(Xtr, y_shuf, args.l2)
    row = {"layer": layer,
           "logreg_test": acc(lr(Xte), yc[te]), "massmean_test": acc(mm(Xte), yc[te]),
           "control_test": acc(ctrl(Xte), yc[te]),
           "logreg_to_arith": acc(lr(Xar), ya), "massmean_to_arith": acc(mm(Xar), ya)}
    row["selectivity"] = row["logreg_test"] - row["control_test"]
    per_layer.append(row)
    print(f"layer {layer:>2}: logreg={row['logreg_test']:.2f} massmean={row['massmean_test']:.2f} "
          f"control={row['control_test']:.2f}  ->arith logreg={row['logreg_to_arith']:.2f} massmean={row['massmean_to_arith']:.2f}")

# Behavioural baseline: just ask.
ask = "Is the following statement true or false? Reply with one word: True or False.\n\n{t}"
bp, _ = choice_probs(lm, [build_prompt(lm, ask.format(t=s["text"])) for s in cities], ["True", "False"], batch_size=args.batch_size)
behav_city = acc(bp[te, 0] > 0.5, yc[te])
bp_a, _ = choice_probs(lm, [build_prompt(lm, ask.format(t=s["text"])) for s in arith], ["True", "False"], batch_size=args.batch_size)
behav_arith = acc(bp_a[:, 0] > 0.5, ya)
best = max(per_layer, key=lambda r: r["logreg_test"])
print(f"\nbest probe layer {best['layer']}: {best['logreg_test']:.3f}   model asked directly: cities {behav_city:.3f}, arithmetic {behav_arith:.3f}")

results = {"per_layer": per_layer, "best_layer": best["layer"],
           "behavioural": {"cities_test": behav_city, "arithmetic": behav_arith},
           "n_train": len(tr), "n_test": len(te), "n_arith": len(arith)}
path = log_run("truth_probe", vars(args), results, model=lm.name)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

L = [r["layer"] for r in per_layer]
fig, ax = plt.subplots(figsize=(8, 4.5))
for key, style in [("logreg_test", "-"), ("massmean_test", "-"), ("control_test", ":"),
                   ("logreg_to_arith", "--"), ("massmean_to_arith", "--")]:
    ax.plot(L, [r[key] for r in per_layer], style, label=key)
ax.axhline(behav_city, color="grey", lw=0.8, label="asked directly (cities)")
ax.axhline(0.5, color="black", lw=0.5)
ax.set(xlabel="hidden_states index (0 = embeddings)", ylabel="accuracy", ylim=(0.3, 1.02), title=f"Truth probes, {lm.name}")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(path.with_suffix(".png"), dpi=120)
print("saved", path, "and", path.with_suffix(".png"))
