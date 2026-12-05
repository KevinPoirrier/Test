# QIANet public demo

A small, runnable illustration of a governed multi-agent idea and of one way to put its experimental numeric target under a falsifiable check.

Author: Kevin Poirrier (X: @KevinPoirrier)

This repository is an illustrative re-implementation. It is not the author's original experiment, and the numbers printed by `falsify_demo.py` may differ from the figures quoted below.

## Résumé

QIANet est un système multi-agent gouverné. Le gouverneur logiciel, appelé Lock ou L_φ, n'est pas un prédicteur : il ne produit pas une prévision, il ramène un paramètre vers une cible déclarée. Les agents Kernel, Q-theta, Stable, Sensus-theta et Analyse ont des rôles complémentaires. Il n'y a pas de hiérarchie entre leurs avis.

La boucle de garde enchaîne : évaluation en lecture seule, propositions, verdict, revue critique, contre-avis indépendant, approbation humaine, exécution, rapport.

L_φ = 6,552 est une cible expérimentale, une hypothèse de conception, pas un résultat établi. La suite utilisée est L_n = 6,552 × (1 − 0,9^n), et L_10 vaut 4,267459 à six décimales. L'auteur rapporte une expérience de falsifiabilité dont la conclusion est que le T optimal dépend de la tâche. Le script `falsify_demo.py` est une réimplémentation illustrative : ce n'est pas cette expérience, et ses chiffres peuvent en différer.

## What QIANet is

QIANet is a governed multi-agent system. A software governor, called Lock or L_φ, sits on the process. The governor is a control element. It is not a predictor: it does not forecast the next observation. The agents have complementary roles — Kernel, Q-theta, Stable, Sensus-theta, and Analyse. There is no hierarchy between their opinions. One agent's view does not outrank another by role.

The guard-rail loop is the intended order of work. Execution waits for a human decision.

```mermaid
flowchart TD
    A[Read-only assessment] --> B[Proposals]
    B --> C[Verdict]
    C --> D[Critical review]
    D --> E[Independent counter-opinion]
    E --> F[Human approval]
    F --> G[Execution]
    G --> H[Report]
```

`lphi.py` implements two small pieces of that idea. `l_n` is the convergence schedule toward the experimental target. `govern` takes one steer toward a declared target and can then clamp the result to hard bounds. Neither function fits data.

## L_φ is an experimental hypothesis

L_φ = 6.552 is an experimental target and a design hypothesis. It is not an established result. Nothing in this repository promotes it to a universal constant. The schedule used with it is

    L_n = 6.552 * (1 - 0.9^n)

L_n increases with n and approaches 6.552 from below. L_10 = 4.267459 at six decimal places (the exact product is 6.552 × (1 − 0.9^10) = 4.26745886…). The point of the hypothesis is that it can fail. The aim is reliability: keep the target falsifiable, test it, and keep negative results.

## Findings reported by the author

The author reports a private falsifiability experiment with 34 values of T, 20 seeds, two public scikit-learn datasets, a small MLP, and T mapped to a regularization strength. The figures in this section are that report. This repository does not recompute them, and it does not claim to have reproduced them.

> On digits, the best T was 6.7, and 6.552 was compatible with that result (a plateau about 6.5-7.5). On breast cancer (n_train = 100, MLP 30-16-2), the best T was 4.0, and 6.552 was significantly worse (delta log-loss +0.024, Holm p = 3e-4).

The reported conclusion is that the optimal T is task-dependent, not a universal constant. The mapping from T to the regularization strength in that experiment is not specified in the summary this demo is based on.

## What the demo does

`falsify_demo.py` asks a narrower, fully specified question: under one documented mapping, on two public datasets, with a fixed seed list, does T = 6.552 minimize test log-loss?

- Mapping: `alpha = exp(-T)`, passed to `MLPClassifier` as its L2 penalty. Larger T is a weaker penalty. At T = 0, alpha = 1. At T = 6.552, alpha = exp(−6.552) ≈ 0.001427.
- Grid: 0, 2, 4, 6, 6.552, 7, 8. Seeds: 0 through 9.
- `digits`: stratified training draw of 800 rows, `hidden_layer_sizes=(32,)`, `solver="lbfgs"`, `max_iter=50`.
- `breast_cancer`: stratified training draw of 100 rows, hidden widths `(30, 16)`, and `max_iter=500`, echoing the training-set size and the 30-16-2 shape in the author's report. The solver, iteration cap, seeds, grid, and mapping are the demo's own.
- Features are standardized with `StandardScaler` fit on the training split only. Each seed reuses one split for every T, so the comparison is paired.
- Score: mean test log-loss (natural log) across seeds.
- Test: a two-sided exact sign-flip test of the paired differences between T = 6.552 and each other grid point. Holm's procedure adjusts those p-values within the dataset. The printed comparison against the best T uses that Holm-adjusted p-value, because the best T is selected from the same grid.

The script states, in its own output, that it is an illustrative re-implementation and not the original experiment.

## How to run

Python 3.10 or newer. Dependencies are NumPy, scikit-learn, and pytest.

```bash
python -m pip install -r requirements.txt
python -m pytest
python falsify_demo.py
```

The sweep is sized to finish in under two minutes on a laptop CPU. The unit tests cover `lphi.py` and the demo's p-value arithmetic; they do not refit the networks. GitHub Actions runs `pytest` on pushes and pull requests (`.github/workflows/tests.yml`).

## Limitations

- The demo is smaller and differently specified than the reported experiment (fewer T values, fewer seeds, a declared `alpha = exp(-T)` mapping, L-BFGS, and a fixed iteration cap). Agreement or disagreement with the quoted figures is not a verdict on that experiment.
- With 10 seeds the exact sign-flip p-value is a multiple of 1/1024. Holm adjustment over the six other grid points spends the rest of the budget. A non-rejection is inconclusive. It is not evidence that 6.552 is optimal.
- If the best T is an endpoint of the grid, the sweep has not located an interior minimum. The script says so when that happens.
- Only two public datasets are used, both through scikit-learn's bundled copies. A task-dependent or a task-independent table is a result about this protocol.
- A strong penalty can exhaust `max_iter` before the solver's tolerance is met. The script counts those fits for each T. A mean that includes them is not a fully converged value.
- `govern` does not learn. Calling it cannot confirm L_φ.
- Library versions can move the fitted log-loss slightly. The script prints the Python, NumPy, and scikit-learn versions it ran under. Keep that header with the table.
- Negative results and null results are part of the output. They are not failures of the script.

## References

- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12:2825–2830.
- Street, W. N., Wolberg, W. H., and Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. doi:10.1117/12.148698.
- Alpaydin, E. and Kaynak, C. (1998). Optical recognition of handwritten digits. UCI Machine Learning Repository. doi:10.24432/C50P49.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2):65–70.

## License

MIT. Copyright 2026 Kevin Poirrier. See `LICENSE`.
