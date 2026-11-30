"""Command line entry point for the Shopgent."""
import argparse, json, sys
from shopgent.workflow import run_shopgent

def main():
    parser = argparse.ArgumentParser(description="Shopgent (Gemini with OpenRouter fallback + Tavily + YouTube)")
    parser.add_argument("--query", help="Shopping query")
    parser.add_argument("--email", help="Optional email for the recommendation")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    try:
        result = run_shopgent(args.query or "Best smartphones under $1000", args.email)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("Check GOOGLE_API_KEY (or GEMINI_API_KEY), optional OPENROUTER_API_KEY fallback, and TAVILY_API_KEY.", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2 if args.pretty else None, ensure_ascii=False))

if __name__ == "__main__":
    main()
