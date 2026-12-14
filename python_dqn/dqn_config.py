"""
Hyperparametres communs DQN / Double-DQN / MADQN.

Formule reward (train + reward.csv apres sync) :
  R = -(w_L * clip(L/lat_ref) + w_E * clip(E/en_ref)),  w_L=0.4, w_E=0.6
Hybride : r = R_step + HYBRID_EPISODE_LAMBDA * R_episode (totaux iFogSim).

Apres changement de reward : re-entrainer les 3 algos + re-eval Java sur toutes les seeds.
"""

# False = DQN classique | True = Double-DQN (policy choisit, target evalue)
DOUBLE_DQN = False

# --- Reseau & optimisation (identique pour tous les modeles) ---
HIDDEN_LAYERS = [256, 128, 64]
BATCH_SIZE = 512
REPLAY_BUFFER_SIZE = 100000
GAMMA = 0.95
LEARNING_RATE = 0.00005
TAU = 0.0003
GRAD_CLIP = 0.5
MIN_REPLAY_BEFORE_TRAIN = 1000
STEPS_PER_EPISODE = 40

# 120 episodes : 80% train / 10% val / 10% test (chronologique)
TARGET_EPISODES = 120
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
TRAIN_EPISODES = int(TARGET_EPISODES * TRAIN_RATIO)  # 96
VAL_EPISODES = int(TARGET_EPISODES * VAL_RATIO)  # 12
TEST_EPISODES = TARGET_EPISODES - TRAIN_EPISODES - VAL_EPISODES  # 12
TRAIN_EPISODE_END = TRAIN_EPISODES  # 1..96
VAL_EPISODE_END = TRAIN_EPISODES + VAL_EPISODES  # 97..108
# test : 109..120

EPSILON_START = 1.0
EPSILON_MIN = 0.05
_n_decay = max(1, int(TRAIN_EPISODES * 0.75))
EPSILON_DECAY = (EPSILON_MIN / EPSILON_START) ** (1 / _n_decay)


def episode_split(episode: int) -> str:
    """Decoupe chronologique : train -> val -> test."""
    if episode <= TRAIN_EPISODE_END:
        return "train"
    if episode <= VAL_EPISODE_END:
        return "val"
    return "test"


def split_ranges() -> dict[str, tuple[int, int]]:
    return {
        "train": (1, TRAIN_EPISODE_END),
        "val": (TRAIN_EPISODE_END + 1, VAL_EPISODE_END),
        "test": (VAL_EPISODE_END + 1, TARGET_EPISODES),
    }


def filter_episode_ids(episode_ids, split_name: str) -> list[int]:
    return sorted(ep for ep in episode_ids if episode_split(int(ep)) == split_name)

# --- Reward & sauvegarde best.pth (identique pour tous) ---
REWARD_LATENCY_WEIGHT = 0.4
REWARD_ENERGY_WEIGHT = 0.6
REF_PERCENTILE = 90
HYBRID_EPISODE_REWARD = True
HYBRID_EPISODE_LAMBDA = 0.25

# --- Eval inference Java (identique DQN / MADQN) ---
Q_TIE_MARGIN = 0.25
EVAL_UPLINK_BIAS = 0.0
EVAL_ENERGY_BIAS = 0.0
EVAL_UPLINK_REF_MS = 100.0
EVAL_ENERGY_REF = 400000.0

# --- MADQN : extensions algo (PER + IQL) — hyperparams numeriques = DQN/DDQN ---
MADQN_USE_DOUBLE_DQN = True
MADQN_USE_PER = True
PER_ALPHA = 0.7
PER_BETA_START = 0.4
PER_BETA_END = 1.0
PER_EPSILON = 1e-6
MADQN_NON_CHOSEN_REWARD_DELTA = 0.02
MADQN_STEPS_PER_EPISODE = STEPS_PER_EPISODE
# Raffinement replay — identique pour DQN / Double-DQN / MADQN
REFINE_PASSES = 15
REFINE_STEPS = 80
REFINE_LR_FRAC = 0.35
MADQN_REFINE_PASSES = REFINE_PASSES
MADQN_REFINE_STEPS = REFINE_STEPS
MADQN_REFINE_LR_FRAC = REFINE_LR_FRAC

# --- Evaluation multi-seeds (meme hyperparams, graines differentes) ---
# Recommande : 5–10 seeds APRES avoir fixe les hyperparametres (pas pendant le tuning).
NUM_EVAL_SEEDS = 5
