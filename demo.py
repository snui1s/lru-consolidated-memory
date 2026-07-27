"""
demo.py - Standalone example demonstrating LRU Memory Capping & LLM Consolidation pattern.
"""

from datetime import datetime
import json

# --- Simulated In-Memory Database Table ---
memory_db = []
MEMORY_FACT_LIMIT = 5
CONSOLIDATION_THRESHOLD = 8
CONSOLIDATION_TARGET = 4


def save_memory_fact(fact_text):
    now = datetime.now().isoformat()
    memory_db.append({
        "id": len(memory_db) + 1,
        "fact_text": fact_text,
        "extracted_at": now,
        "last_used_at": now
    })
    print(f" Saved new fact: '{fact_text}'")


def load_all_memory(limit=MEMORY_FACT_LIMIT):
    """Tier 1: LRU Eviction Cap - Returns top N most recently used facts."""
    # Sort by last_used_at descending
    sorted_facts = sorted(memory_db, key=lambda x: x["last_used_at"], reverse=True)
    loaded_rows = sorted_facts[:limit]

    # Refresh last_used_at timestamp (LRU Hot Set)
    now = datetime.now().isoformat()
    for row in loaded_rows:
        row["last_used_at"] = now

    return [row["fact_text"] for row in loaded_rows]


def consolidate_memory_simulated():
    """Tier 2: Consolidation - Merges and prunes facts when threshold is exceeded."""
    global memory_db
    total = len(memory_db)
    if total <= CONSOLIDATION_THRESHOLD:
        return

    print(f"\n [Consolidation Triggered]: {total} facts exceed threshold ({CONSOLIDATION_THRESHOLD})")
    
    # In real app, this prompt is sent to OpenRouter/LLM
    print(" 🤖 Sending all facts to LLM for merging, deduplication, and superseding...")
    
    # Simulated LLM output (merged down to target size)
    simulated_llm_merged_output = [
        "User's name is Nell and works as a Senior DevOps Engineer",
        "User switched from React to Vue for frontend development",
        "User prefers TypeScript and uv for Python environment management",
        "User enjoys jazz music and locked-room mystery novels"
    ]

    now = datetime.now().isoformat()
    # Atomic Swap
    memory_db = [
        {"id": idx + 1, "fact_text": fact, "extracted_at": now, "last_used_at": now}
        for idx, fact in enumerate(simulated_llm_merged_output)
    ]
    print(f" [Consolidation Complete]: Memory compressed from {total} -> {len(memory_db)} facts.\n")


# --- Demonstration Run ---
if __name__ == "__main__":
    print("=== 1. Adding initial facts ===")
    save_memory_fact("User's name is Nell")
    save_memory_fact("User likes React")
    save_memory_fact("User works as DevOps")
    save_memory_fact("User uses TypeScript")
    save_memory_fact("User likes jazz music")
    save_memory_fact("User switched from React to Vue")
    save_memory_fact("User uses uv for Python")

    print("\n=== 2. Loading Memory for System Prompt (Capped at 5) ===")
    prompt_facts = load_all_memory(limit=MEMORY_FACT_LIMIT)
    print(f"Facts injected to System Prompt ({len(prompt_facts)} items):")
    for f in prompt_facts:
        print(f"  - {f}")

    print("\n=== 3. Adding more facts to trigger consolidation (> 8) ===")
    save_memory_fact("User likes locked-room mystery novels")
    save_memory_fact("User works as Senior DevOps Engineer")

    consolidate_memory_simulated()

    print("=== 4. Final Memory State after Consolidation ===")
    final_facts = load_all_memory(limit=MEMORY_FACT_LIMIT)
    for f in final_facts:
        print(f"  - {f}")
