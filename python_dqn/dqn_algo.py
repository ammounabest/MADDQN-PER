"""Profils DQN classique vs Double-DQN (modeles et loss separes)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent
DATA_DIR = PYTHON_DIR.parent / "data"

LEGACY_MODEL_FILE = PYTHON_DIR / "dqn_model.pth"


@dataclass(frozen=True)
class AlgoProfile:
    key: str
    label: str
    double_dqn: bool
    model_file: Path
    best_model_file: Path
    last_model_file: Path
    loss_file: Path


_PROFILES: dict[str, AlgoProfile] = {
    "dqn": AlgoProfile(
        key="dqn",
        label="DQN classique",
        double_dqn=False,
        model_file=PYTHON_DIR / "dqn_model_classic.pth",
        best_model_file=PYTHON_DIR / "dqn_model_classic_best.pth",
        last_model_file=PYTHON_DIR / "dqn_model_classic_last.pth",
        loss_file=DATA_DIR / "training_loss_dqn.csv",
    ),
    "ddqn": AlgoProfile(
        key="ddqn",
        label="Double-DQN",
        double_dqn=True,
        model_file=PYTHON_DIR / "dqn_model_ddqn.pth",
        best_model_file=PYTHON_DIR / "dqn_model_ddqn_best.pth",
        last_model_file=PYTHON_DIR / "dqn_model_ddqn_last.pth",
        loss_file=DATA_DIR / "training_loss_ddqn.csv",
    ),
    "madqn": AlgoProfile(
        key="madqn",
        label="MADQN+PER",
        double_dqn=False,
        model_file=PYTHON_DIR / "dqn_model_madqn.pth",
        best_model_file=PYTHON_DIR / "dqn_model_madqn_best.pth",
        last_model_file=PYTHON_DIR / "dqn_model_madqn_last.pth",
        loss_file=DATA_DIR / "training_loss_madqn.csv",
    ),
    "madqn_no_per": AlgoProfile(
        key="madqn_no_per",
        label="MADQN",
        double_dqn=False,
        model_file=PYTHON_DIR / "dqn_model_madqn_no_per.pth",
        best_model_file=PYTHON_DIR / "dqn_model_madqn_no_per_best.pth",
        last_model_file=PYTHON_DIR / "dqn_model_madqn_no_per_last.pth",
        loss_file=DATA_DIR / "training_loss_madqn_no_per.csv",
    ),
}

_ALIASES = {
    "dqn": "dqn",
    "classic": "dqn",
    "dqn-classic": "dqn",
    "ddqn": "ddqn",
    "double-dqn": "ddqn",
    "double_dqn": "ddqn",
    "madqn": "madqn",
    "madqn+per": "madqn",
    "multi-agent-dqn": "madqn",
    "madqn_no_per": "madqn_no_per",
    "madqn-no-per": "madqn_no_per",
}


def resolve_algo(algo: str) -> AlgoProfile:
    key = _ALIASES.get(algo.strip().lower())
    if key is None:
        valid = ", ".join(sorted(_PROFILES))
        raise ValueError(f"Algo inconnu '{algo}' — utiliser: {valid}")
    return _PROFILES[key]


def profile_with_seed(profile: AlgoProfile, seed: int | None) -> AlgoProfile:
    """Chemins modele / loss suffixes par seed (ex. dqn_model_classic_seed2.pth)."""
    if seed is None:
        return profile

    def _path(path: Path) -> Path:
        return path.with_name(f"{path.stem}_seed{seed}{path.suffix}")

    return AlgoProfile(
        key=profile.key,
        label=f"{profile.label} (seed {seed})",
        double_dqn=profile.double_dqn,
        model_file=_path(profile.model_file),
        best_model_file=_path(profile.best_model_file),
        last_model_file=_path(profile.last_model_file),
        loss_file=_path(profile.loss_file),
    )


def deploy_model_path(profile: AlgoProfile) -> Path:
    """Chemin deploye lu par Java (sans suffixe seed)."""
    base = _PROFILES[profile.key]
    return base.model_file


def clear_profile_checkpoints(profile: AlgoProfile) -> list[Path]:
    """Supprime les .pth du profil (repart avec init PyTorch par defaut)."""
    removed: list[Path] = []
    for path in (profile.model_file, profile.best_model_file, profile.last_model_file):
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def model_file_from_name(name: str) -> Path:
    p = Path(name)
    if p.is_absolute():
        return p
    direct = PYTHON_DIR.parent / p
    if direct.exists():
        return direct
    under_py = PYTHON_DIR / p.name
    return under_py
