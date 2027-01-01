import sys
import os

# Add the parent directory to sys.path to allow importing from the rag_project package
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from rag_project.pipeline import RAGPipeline
from rag_project.rag_config import config

def main():
    """
    CLI Entry point for the Document Intelligence Platform.
    Usage: python main.py "your query" [mode]
    """
    # 1. Determine mode
    mode = sys.argv[2].lower() if len(sys.argv) > 2 else config.RETRIEVAL_MODE
    
    # 2. Setup Pipeline
    pipeline = RAGPipeline()
    print(f"Initializing Intelligence Engine (Mode: {mode.upper()})...")
    try:
        pipeline.initialize(mode=mode)
    except Exception as e:
        print(f"Initialization Error: {e}")
        sys.exit(1)

    # 3. Handle specific query or enter chat mode
    if len(sys.argv) > 1 and sys.argv[1] not in ["--chat", "-c"]:
        # Run single query from CLI
        query = sys.argv[1]
        print(f"Processing Query: {query}")
        
        # We use a simplified stream consumer for CLI
        stream = pipeline.stream_query(query, top_k=5)
        for chunk in stream:
            if isinstance(chunk, dict):
                if "sources" in chunk:
                    print(f"Retrieved {len(chunk['sources'])} relevant sources.")
            else:
                print(chunk, end="", flush=True)
        print("\n" + "="*40)
    else:
        # Enter Interactive Chat Mode
        print(f"\n--- Enterprise Document Intelligence CLI ({mode.upper()}) ---")
        print("Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["exit", "quit"]:
                    print("Goodbye!")
                    break
                if not user_input:
                    continue
                
                print("Assistant: ", end="", flush=True)
                stream = pipeline.stream_query(user_input, top_k=5)
                for chunk in stream:
                    if not isinstance(chunk, dict):
                        print(chunk, end="", flush=True)
                print()
            except KeyboardInterrupt:
                print("\nSession terminated.")
                break

if __name__ == "__main__":
    main()
