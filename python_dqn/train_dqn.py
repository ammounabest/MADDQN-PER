"""Entrainement DQN classique — dqn_model_classic.pth, training_loss_dqn.csv."""
from train import run_train

if __name__ == "__main__":
    import argparse

    from dqn_config import BATCH_SIZE, GAMMA, STEPS_PER_EPISODE

    parser = argparse.ArgumentParser(description="Entrainement DQN classique")
    parser.add_argument("--steps-per-episode", type=int, default=STEPS_PER_EPISODE)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="supprimer les checkpoints DQN et repartir a zero",
    )
    parser.add_argument("--seed", type=int, default=None, help="graine aleatoire (ex. 0..4)")
    args = parser.parse_args()
    run_train("dqn", args.steps_per_episode, args.gamma, args.batch_size, fresh=args.fresh, seed=args.seed)
