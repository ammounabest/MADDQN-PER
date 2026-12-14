"""Entrainement MADQN — dqn_model_madqn.pth, training_loss_madqn.csv."""
from train import run_train

if __name__ == "__main__":
    import argparse

    from dqn_config import BATCH_SIZE, GAMMA, STEPS_PER_EPISODE

    parser = argparse.ArgumentParser(description="Entrainement Multi-Agent DQN (IQL partage)")
    parser.add_argument("--steps-per-episode", type=int, default=STEPS_PER_EPISODE)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="supprimer les checkpoints MADQN et repartir a zero (comportement par defaut)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reprendre dqn_model_madqn.pth au lieu de repartir a zero",
    )
    parser.add_argument("--seed", type=int, default=None, help="graine aleatoire (ex. 0..4)")
    args = parser.parse_args()
    if args.fresh and args.resume:
        parser.error("utiliser --fresh ou --resume, pas les deux")
    fresh = args.fresh or not args.resume
    run_train("madqn", args.steps_per_episode, args.gamma, args.batch_size, fresh=fresh, seed=args.seed)
