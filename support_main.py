"""
Quick Start Script - Run a demo of the support bot in one command.

    python support_main.py

(Fixed: previously this imported the non-existent ``support_bot_main``,
``evaluation_pipeline``, and ``dashboard`` modules. It now drives the real
``SupportBot`` from ``support_bot.py``, which is all that exists in this repo.)
"""

import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def check_env() -> bool:
    """Check if .env file exists and has an API key."""
    if not Path(".env").exists() and not os.getenv("OPENAI_API_KEY"):
        print("❌ .env file not found and OPENAI_API_KEY not set!")
        print("\nCreate a .env file with your OpenAI API key:")
        print("  OPENAI_API_KEY=sk-your-key-here")
        print("\nGet your key from: https://platform.openai.com/api-keys")
        return False

    from dotenv import load_dotenv

    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in .env file or environment!")
        return False

    print("✅ Environment configured")
    return True


def check_dependencies() -> bool:
    """Check if all dependencies are installed."""
    required = ["openai", "dotenv"]
    missing = []
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("  pip install openai python-dotenv")
        return False

    print("✅ Dependencies installed")
    return True


def run_demo() -> None:
    """Run the support bot demo."""
    from support_bot import SupportBot

    bot = SupportBot()

    print("\n" + "=" * 60)
    print("Support Bot Demo")
    print("=" * 60 + "\n")

    test_questions = [
        "What's your return policy?",
        "How long does shipping take?",
        "What are your customer service hours?",
    ]

    for q in test_questions:
        print(f"Q: {q}")
        result = bot.answer_question(q, prompt_version="v1")
        if "error" in result:
            print(f"A: ERROR -> {result['error']}")
        else:
            print(f"A: {result['answer']}")
            print(
                f"   Latency: {result['latency_ms']:.0f}ms | "
                f"Cost: ${result['cost_usd']:.6f}"
            )
        print()

    metrics = bot.get_metrics()
    if "error" in metrics:
        print(f"⚠️  No metrics yet: {metrics['error']}")
    else:
        print(f"✅ Processed {metrics['total_conversations']} conversations")
        print(f"   Avg Latency: {metrics['avg_latency_ms']:.0f}ms")
        print(f"   Avg Cost: ${metrics['avg_cost_usd']:.6f}")

    print("\n" + "=" * 60)
    print("✨ Demo complete! Logged conversations are in the SQLite database.")
    print("=" * 60)


def main() -> None:
    """Main entry point."""
    print("Starting Support Bot Demo...\n")

    if not check_env():
        sys.exit(1)
    if not check_dependencies():
        sys.exit(1)

    try:
        run_demo()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as exc:  # noqa: BLE001
        print(f"\n❌ Error: {exc}")
        print(
            "\nIf you get API errors, check:\n"
            "  1. Your API key is valid\n"
            "  2. You have credits in your OpenAI account\n"
            "  3. Your internet connection is working"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
