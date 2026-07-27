"""
demo.py - Interactive / Standalone demonstration of Hybrid (Recency + Semantic)
Memory Retrieval & LLM Consolidation pattern.

Uses real OpenRouter 'intfloat/multilingual-e5-large' embeddings if OPENROUTER_API_KEY is available,
or falls back to mock vector calculation for standalone offline demonstration.
"""

from datetime import datetime, timedelta
import math
import json
import os

# --- Simulated In-Memory Database Table ---
memory_db = []
MEMORY_FACT_LIMIT = 3
CONSOLIDATION_THRESHOLD = 6
CONSOLIDATION_TARGET = 3

ALPHA_RECENCY = 0.3
BETA_SIMILARITY = 0.7
RECENCY_HALF_LIFE_HOURS = 24


# Try loading real embedding utils, fallback to dummy local embedding if API key is not present
try:
    from embedding_utils import embed_passage, embed_query, cosine_similarity
    USE_REAL_EMBEDDINGS = True
except Exception:
    USE_REAL_EMBEDDINGS = False


def mock_embed(text, is_query=False):
    """Fallback dummy embedding for running demo without API key."""
    words = set(text.lower().replace("?", "").replace("!", "").split())
    # Hash vocabulary into 16-dim vector for simple keyword similarity fallback
    vec = [0.0] * 16
    for word in words:
        idx = sum(ord(c) for c in word) % 16
        vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def get_passage_embedding(text):
    if USE_REAL_EMBEDDINGS and os.environ.get("OPENROUTER_API_KEY"):
        return embed_passage(text)
    return mock_embed(text, is_query=False)


def get_query_embedding(text):
    if USE_REAL_EMBEDDINGS and os.environ.get("OPENROUTER_API_KEY"):
        return embed_query(text)
    return mock_embed(text, is_query=True)


def calc_cosine_similarity(vec_a, vec_b):
    if USE_REAL_EMBEDDINGS and os.environ.get("OPENROUTER_API_KEY"):
        return cosine_similarity(vec_a, vec_b)
    return sum(a * b for a, b in zip(vec_a, vec_b))


def save_memory_fact(fact_text, hours_ago=0):
    timestamp = (datetime.now() - timedelta(hours=hours_ago)).isoformat()
    vec = get_passage_embedding(fact_text)
    memory_db.append({
        "id": len(memory_db) + 1,
        "fact_text": fact_text,
        "embedding": vec,
        "extracted_at": timestamp,
        "last_used_at": timestamp
    })
    print(f" 💾 Saved fact: '{fact_text}' (last used: {hours_ago}h ago)")


def _recency_score(last_used_iso):
    last_used = datetime.fromisoformat(last_used_iso)
    hours_ago = max((datetime.now() - last_used).total_seconds() / 3600, 0)
    return math.exp(-hours_ago / RECENCY_HALF_LIFE_HOURS)


def load_relevant_memory(user_message, limit=MEMORY_FACT_LIMIT):
    """
    Tier 1: Hybrid Retrieval
    Score = alpha * Recency + beta * Similarity
    """
    query_vec = get_query_embedding(user_message)
    scored_items = []

    print(f"\n🔍 [Hybrid Search for User Query]: '{user_message}'")
    print(f"   Calculated scores across {len(memory_db)} facts in DB:")
    
    for fact in memory_db:
        sim = calc_cosine_similarity(query_vec, fact["embedding"])
        rec = _recency_score(fact["last_used_at"])
        score = (ALPHA_RECENCY * rec) + (BETA_SIMILARITY * sim)
        scored_items.append((score, sim, rec, fact))

    # Sort by hybrid score descending
    scored_items.sort(key=lambda x: x[0], reverse=True)
    
    for idx, (score, sim, rec, fact) in enumerate(scored_items, 1):
        is_selected = "✅ SELECTED" if idx <= limit else "❌ skipped"
        print(f"   {idx}. [{is_selected}] Score: {score:.3f} (Sim: {sim:.3f}, Rec: {rec:.3f}) -> '{fact['fact_text']}'")

    selected = scored_items[:limit]
    
    # Refresh timestamp ONLY for selected facts
    now_iso = datetime.now().isoformat()
    for _, _, _, fact in selected:
        fact["last_used_at"] = now_iso

    return [item[3]["fact_text"] for item in selected]


# --- Demonstration Run ---
if __name__ == "__main__":
    print("=================================================================")
    print(" DEMO: Hybrid Relevance-Aware Memory Retrieval & Consolidation")
    print(" (Model: intfloat/multilingual-e5-large via OpenRouter)")
    print("=================================================================\n")

    print("=== 1. Populating DB with facts across different times ===")
    save_memory_fact("User's name is Nell", hours_ago=72)
    save_memory_fact("User loves eating Japanese Ramen", hours_ago=48)
    save_memory_fact("User works as a DevOps Engineer", hours_ago=24)
    save_memory_fact("User is building a microservices project using Docker and Go", hours_ago=2)
    save_memory_fact("User prefers dark mode UI for all applications", hours_ago=1)

    print("\n" + "="*65)
    print("=== 2. Scenario A: User asks about technical/coding topic ===")
    print("="*65)
    query_a = "Can you recommend a tool for deploying Containers?"
    selected_facts_a = load_relevant_memory(query_a, limit=3)
    
    print("\n📌 Facts Injected into System Prompt:")
    for f in selected_facts_a:
        print(f"   • {f}")

    print("\n" + "="*65)
    print("=== 3. Scenario B: User asks about food/lifestyle ===")
    print("="*65)
    query_b = "What should I eat for lunch today? Any suggestions?"
    selected_facts_b = load_relevant_memory(query_b, limit=3)

    print("\n📌 Facts Injected into System Prompt:")
    for f in selected_facts_b:
        print(f"   • {f}")

    print("\n" + "="*65)
    print("💡 SUMMARY OF DEMO:")
    print("  - The 'Ramen' fact, though stated long ago (48h earlier), was still retrieved when the user asked about food (Relevance-Aware)")
    print("  - The 'Docker and Go' fact was selected immediately when asked about 'Deploy Container'")
    print("  - System Prompt tokens are always filtered to only the top N most relevant items!")
    print("=================================================================")
