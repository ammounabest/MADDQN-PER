# DQN / Double DQN + iFogSim (pont transitions.csv)

## Algo

- `DOUBLE_DQN = True` dans `dqn_config.py` → **Double DQN** (policy choisit, target evalue)
- `DOUBLE_DQN = False` → DQN classique

## Workflow

```
1. IntelliJ : RunDqnMultiEpisode (sans args = 120 episodes : 96 train / 12 val / 12 test)
2. Terminal : python python_dqn/train.py --algo dqn
3. Terminal : python python_dqn/plot_dqn_curves.py
4. IntelliJ : RunDqnCHM
5. IntelliJ : CompareRandomFirstFit
6. Terminal : python python_dqn/plot_dqn_curves.py   # met a jour les barres
```

## Courbes (uniquement celles utilisees)

```powershell
cd C:\Users\LENOVO\Desktop\iFogSim-main\iFogSim-main
python python_dqn/plot_dqn_curves.py
```

| Figure | Fichier |
|--------|---------|
| Loss vs episode | `data/fig_loss_vs_episode.png` |
| Epsilon vs episode | `data/fig_epsilon_vs_episode.png` |
| Latence Random/FF/DQN | `data/fig_comparison_latency.png` |
| Energie Random/FF/DQN | `data/fig_comparison_energy.png` |

Necessite : `train.py` (loss/reward) + `results/*_results.txt` (comparaison).

## Comparaison DQN vs Double-DQN seule

Apres `RunDqnCHM` (modele classique, `DOUBLE_DQN=False` ou score sauvegarde)
et `RunDoubleDqnCHM` (modele Double DQN, `DOUBLE_DQN=True`) :

```
IntelliJ : CompareDqnDoubleDqn.java
```

Sorties :
- `results/comparison_dqn_ddqn.txt`
- `results/comparison_dqn_ddqn.csv`

## Fichier principal

| Fichier | Role |
|---------|------|
| `data/transitions.csv` | **Unique** : episode, step, etat, action, step_latency_ms, step_energy, done |
| `data/predict_state.csv` | Etat courant pour predict_server (runtime) |
| `data/reward.csv` | Resume par episode (benchmark) |
| `python_dqn/dqn_model.pth` | Modele PyTorch |

### Metriques par step (latence / energie)

Par defaut (`DqnBridgeConfig.realStepMetricsInterleaved = true`) : **un module DQN → deploiement → avance sim (`STEP_METRICS_WARMUP` = 8) → delta TimeKeeper + energie cumulee** dans `step_latency_ms` / `step_energy`. Desactiver : `DqnBridgeConfig.setRealStepMetricsInterleaved(false)` (proxy `estimateStepMetrics` + batch `PROCESS_PRS`).

## Recompense (formule unique 0.6 / 0.4)

```
R = -(0.6 * clip(L/lat_ref) + 0.4 * clip(E/en_ref))   # lat_ref, en_ref = P90
Train (chaque step) : r = R_step + 0.25 * R_episode   # totaux iFogSim dans reward.csv
```

- **Java** : poids 0.6/0.4 sur latence/energie brutes a l'export ( puis **train** reecrit `reward.csv` en **R normalise** ).
- **Graphiques collecte** : meme formule via `sync_reward_csv_column()`.

Ameliorations pour battre First-Fit :
- latence cloud corrige (proxy 75 ms, plus 0)
- action masking (seulement noeuds avec CPU/RAM suffisants)
- fallback First-Fit (fog avant cloud)
- donnees transitions a recolter apres reset

## Hyperparametres (`dqn_config.py`) — **identiques pour DQN, DDQN, MADQN**

| Parametre | Valeur | DQN | DDQN | MADQN |
|-----------|--------|-----|------|-------|
| Hidden layers | [256,128,64] | ✓ | ✓ | ✓ |
| Batch size | 512 | ✓ | ✓ | ✓ |
| Learning rate | 5e-5 | ✓ | ✓ | ✓ |
| Gamma | 0.95 | ✓ | ✓ | ✓ |
| Steps / episode | 40 | ✓ | ✓ | ✓ |
| Episodes (80/10/10) | 120 (96/12/12) | ✓ | ✓ | ✓ |
| Reward | 0.6 lat / 0.4 en | ✓ | ✓ | ✓ |
| Q tie margin (eval) | 0.25 | ✓ | ✓ | ✓ |
| Epsilon | 1.0 → 0.05 | ✓ | ✓ | ✓ |
| Best model | score 0.6/0.4 | ✓ | ✓ | ✓ |

Extensions algo (non partagees) : MADQN → PER + IQL (+ raffinement replay optionnel).

Split episodes (`dqn_config.py`) — **120 au total, chronologique** :

| Split | Ratio | Episodes | Role |
|-------|-------|----------|------|
| Train | 80% | 1–96 | gradient + replay + refs P90 |
| Val | 10% | 97–108 | selection du best.pth / raffinement |
| Test | 10% | 109–120 | score final held-out (jamais pour choisir le modele) |

`EPSILON_DECAY` est calcule sur les episodes **train** :
```
_n_decay = int(TRAIN_EPISODES * 0.75)
EPSILON_DECAY = (EPSILON_MIN / EPSILON_START) ** (1 / _n_decay)
```

Epsilon courant : `data/dqn_session.json` (decay apres chaque episode Java, pas pendant `train.py`).

Pour benchmark (greedy pur) : `"epsilon": 0, "epsilon_decay": false` dans `dqn_session.json`.
