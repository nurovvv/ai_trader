"""
AI Self-Learning Trading Bot — Main Entry Point
=================================================
Ties all modules together with 3 modes:

    python main.py --mode train      → Download data, add indicators, train the RL agent
    python main.py --mode backtest   → Test the trained model on unseen data
    python main.py --mode trade      → Run live paper trading with Alpaca

Usage:
    python main.py --mode train
    python main.py --mode backtest
    python main.py --mode trade
    python main.py --mode retrain    → Force a retraining cycle
    python main.py --mode dashboard  → Launch the live dashboard
"""

import argparse
import sys
import os


def main():
    parser = argparse.ArgumentParser(
        description="AI Self-Learning Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train        Train the RL agent on historical data
  python main.py --mode backtest     Backtest the model on unseen data
  python main.py --mode trade        Start paper trading with Alpaca
  python main.py --mode retrain      Force a model retraining cycle
  python main.py --mode dashboard    Launch the live trading dashboard
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "backtest", "trade", "retrain", "dashboard"],
        help="Mode to run: train, backtest, trade, retrain, or dashboard",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )

    args = parser.parse_args()

    # Ensure we're running from the project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    print("=" * 60)
    print("  AI SELF-LEARNING TRADING BOT")
    print(f"  Mode: {args.mode.upper()}")
    print(f"  Config: {args.config}")
    print("=" * 60)
    print()

    if args.mode == "train":
        # Step 2-4: Download data, add indicators, train the RL agent
        print("[MAIN] Starting training pipeline...")

        # Step 2: Data pipeline
        from data_pipeline import run_pipeline
        print("\n--- STEP 2: Data Pipeline ---")
        df = run_pipeline(args.config)

        # Step 3-4: Train the agent (environment is created inside train)
        from train import train_agent
        print("\n--- STEP 3-4: Training RL Agent ---")
        model_path = train_agent(args.config)

        print(f"\n[MAIN] Training complete! Model saved to: {model_path}")
        print("[MAIN] Run 'python main.py --mode backtest' to evaluate.")

    elif args.mode == "backtest":
        # Step 5: Backtest the model on unseen data
        from backtest import run_backtest
        print("\n--- STEP 5: Backtesting ---")
        results = run_backtest(args.config)

        print("\n[MAIN] Backtesting complete!")
        print("[MAIN] Results saved to backtest/results.csv")
        print("[MAIN] Chart saved to backtest/backtest_results.png")

    elif args.mode == "trade":
        # Steps 7-8: Paper trading with Alpaca
        from paper_trader import run_paper_trading
        print("\n--- STEP 7-8: Paper Trading ---")
        print("[MAIN] Starting paper trading loop...")
        print("[MAIN] Press Ctrl+C to stop.\n")
        run_paper_trading(args.config)

    elif args.mode == "retrain":
        # Step 6: Force retraining
        from retrainer import retrain_model, mark_retrain_complete
        print("\n--- STEP 6: Retraining ---")
        updated = retrain_model(args.config)
        if updated:
            mark_retrain_complete()
            print("[MAIN] Model was updated!")
        else:
            print("[MAIN] Old model was kept (new one wasn't better).")

    elif args.mode == "dashboard":
        # Step 8: Launch dashboard
        from dashboard import run_dashboard, generate_static_dashboard
        print("\n--- STEP 8: Dashboard ---")
        try:
            run_dashboard(args.config)
        except Exception as e:
            print(f"[MAIN] Live dashboard failed ({e}). Generating static snapshot...")
            generate_static_dashboard(args.config)

    print("\n[MAIN] Done!")


if __name__ == "__main__":
    main()
