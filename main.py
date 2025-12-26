# main.py
"""
Research Assistant - Main Entry Point

Multi-agent sistem za naučno istraživanje.

Korišćenje:
    python main.py                    # Demo mod sa primerima
    python main.py --interactive      # Interaktivni mod
    python main.py --query "pitanje"  # Single query

Autori: [Vaša imena]
Tim: [Ime tima]
"""

import sys
import argparse
from system import AgentSystem
from llama import OllamaLLM


# def print_banner():
#     banner = """
# ╔══════════════════════════════════════════════════════════════════╗
# ║                                                                  ║
# ║        🔬 INTELLIGENT RESEARCH ASSISTANT 🔬                      ║
# ║                                                                  ║
# ║        Multi-Agent System for Scientific Research                ║
# ║                                                                  ║
# ╚══════════════════════════════════════════════════════════════════╝
# """
#     print(banner)


def print_result(result: dict, show_summary: bool = True):
    """
    Prikazuje rezultat izvršavanja sistema.

    Args:
        result: Result dictionary od system.run()
        show_summary: Da li prikazati kompletan summary
    """
    print("\n" + "-" * 70)
    print("result:")
    print("-" * 70)

    print(f"\nSuccess: {result['success']}")
    print(f"Iterations: {result['iterations']}")
    print(f"Agents executed: {' → '.join(result['agents_executed'])}")

    if not result['success']:
        print(f"\nerror: {result.get('error')}")
        return

    final_output = result.get('final_output', {})
    print(final_output.keys())
    if final_output.get('error'):
        print("\n" + "=" * 70)
        print(final_output['error'])
        print("=" * 70)
        print("\nPlease refine your query and try again.")
        return

    if 'summary' in final_output and show_summary:
        print("\n" + "-" * 70)
        print("research summary")
        print("-" * 70)
        print(final_output['summary'])
        print("\n" + "=" * 70)
        # print("USAOOOOOOOOOOOOOOOO")
        print(final_output.keys())
        # Metadata
        if final_output.get('papers'):

            if final_output.get('papers'):
                print("\n" + "-" * 70)
                print("papers: ")
                print("-" * 70)

                for i, p in enumerate(final_output['papers'], 1):
                    title = p.get("title", "Untitled")
                    link = p.get("link", "") or p.get("pdf_url", "")
                    short = p.get("short_content", "") or p.get("snippet", "")

                    print(f"{i}. {title}")
                    if link:
                        print(f"   Link: {link}")
                    if short:
                        print(f"   {short}")
                    print()

            if final_output.get("cross_paper_insights"):
                print("\n" + "-" * 70)
                print("Cross paper insights")
                print("-" * 70)
                for bullet in final_output["cross_paper_insights"]:
                    print(f"- {bullet}")

        if final_output.get('confidence'):
            print(f"\nconfidence: {final_output['confidence']}")

    elif 'paper_count' in final_output:
        print(f"\npapers found: {final_output['paper_count']}")

    elif 'analyzed_papers' in final_output:
        print(f"\npapers analyzed: {len(final_output['analyzed_papers'])}")

def interactive_mode():
    print("Type your research questions. Type 'quit' or 'exit' to stop.\n")

    system = AgentSystem()

    conversation_count = 0

    while True:
        print("\n" + "-" * 70)
        user_query = input("Your question: ").strip()

        if user_query.lower() in ['quit', 'exit', 'q']:
            print("\nbye!")
            break

        if not user_query:
            print("please enter a question.")
            continue

        if user_query.lower() == 'history':
            print(system.get_conversation_summary(include_full_output=False))
            continue

        if user_query.lower() == 'reset':
            system.reset()
            print("conversation history reset.")
            continue

        conversation_count += 1
        print(f"\n[Conversation {conversation_count}]")

        result = system.run(user_query, max_iterations=10)

        print_result(result, show_summary=True)

        # Ponudi čuvanje
        # save = input("\nSave this conversation? (y/n): ").strip().lower()
        # if save == 'y':
        #     filename = f"conversation_{conversation_count}.json"
        #     system.save_conversation(filename)

        print("\nAsk follow-up questions or type 'reset' to start fresh")
        reset_choice = input("start fresh conversation? (y/n): ").strip().lower()
        if reset_choice == 'y':
            system.reset()
            print("conversation history reset\n")


def main():
    # Argument parser
    parser = argparse.ArgumentParser(
        description="Intelligent Research Assistant - Multi-agent system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Run demo mode
  python main.py --interactive            # Interactive mode
        """
    )

    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive mode'
    )

    args = parser.parse_args()
    try:

        if args.interactive:
            # Interaktivni mod
            interactive_mode()

    except KeyboardInterrupt:
        print("\n\ninterruped by user.")
        sys.exit(0)

    except Exception as e:
        print(f"\nerror: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()