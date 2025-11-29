"""
Quick Start Script - Run complete demo in one command
python quickstart.py
"""

import os
import sys
from pathlib import Path

def check_env():
    """Check if .env file exists and has API key"""
    if not Path(".env").exists():
        print("❌ .env file not found!")
        print("\nCreate a .env file with your OpenAI API key:")
        print("  OPENAI_API_KEY=sk-your-key-here")
        print("\nGet your key from: https://platform.openai.com/api-keys")
        return False
    
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in .env file!")
        return False
    
    print("✅ Environment configured")
    return True

def check_dependencies():
    """Check if all dependencies are installed"""
    required = ["openai", "dotenv", "streamlit", "plotly", "pandas"]
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("  pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies installed")
    return True

def run_demo():
    """Run the complete demo"""
    print("\n" + "="*60)
    print("GenAI Performance Measurement Demo")
    print("="*60 + "\n")
    
    # Step 1: Test the bot
    print("📝 Step 1: Testing Support Bot\n")
    from support_bot_main import SupportBot
    
    bot = SupportBot()
    
    test_questions = [
        "What's your return policy?",
        "How long does shipping take?",
        "What are your customer service hours?"
    ]
    
    for q in test_questions:
        print(f"Q: {q}")
        result = bot.answer_question(q, prompt_version="v1")
        print(f"A: {result['answer'][:100]}...")
        print(f"   Latency: {result['latency_ms']:.0f}ms | Cost: ${result['cost_usd']:.6f}")
        print()
    
    metrics = bot.get_metrics()
    print(f"✅ Processed {metrics['total_conversations']} conversations")
    print(f"   Avg Latency: {metrics['avg_latency_ms']:.0f}ms")
    print(f"   Avg Cost: ${metrics['avg_cost_usd']:.6f}")
    
    # Step 2: Run evaluation
    print("\n" + "="*60)
    print("📊 Step 2: Running Evaluation Suite")
    print("="*60 + "\n")
    
    from evaluation_pipeline import Evaluator
    
    evaluator = Evaluator()
    
    print("Testing prompt versions: v1, v2, v3")
    print("(This will take ~30 seconds)\n")
    
    comparison = evaluator.compare_prompt_versions(bot, ["v1", "v2", "v3"])
    
    print("\n" + "="*60)
    print("🏆 EVALUATION RESULTS")
    print("="*60)
    
    evaluator.print_comparison_report(comparison)
    
    # Step 3: Dashboard instructions
    print("\n" + "="*60)
    print("📈 Step 3: Launch Dashboard")
    print("="*60 + "\n")
    
    print("To see the interactive dashboard, run:")
    print("\n  streamlit run dashboard.py\n")
    print("Then open your browser to http://localhost:8501")
    
    print("\n" + "="*60)
    print("✨ Demo Complete!")
    print("="*60)
    print("\nYou now have:")
    print("  • SQLite database with logged conversations")
    print("  • Evaluation results for 3 prompt versions")
    print("  • Performance metrics and comparisons")
    print("\nNext steps:")
    print("  1. Launch the dashboard to explore visualizations")
    print("  2. Customize the knowledge base for your domain")
    print("  3. Add your own test cases and metrics")
    print("\n🎤 Ready for your interview!")

def main():
    """Main entry point"""
    print("Starting GenAI Performance Demo...\n")
    
    if not check_env():
        sys.exit(1)
    
    if not check_dependencies():
        sys.exit(1)
    
    try:
        run_demo()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nIf you get API errors, check:")
        print("  1. Your API key is valid")
        print("  2. You have credits in your OpenAI account")
        print("  3. Your internet connection is working")
        sys.exit(1)

if __name__ == "__main__":
    main()