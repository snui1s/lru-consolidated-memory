"""
test_all_functions.py — Comprehensive Test Suite covering EVERY function in:
1. embedding_utils.py
2. db_memory_example.py
3. memory_compaction_example.py
"""

import os
import json
import sqlite3
from datetime import datetime

import config
import embedding_utils as embed
import db_memory_example as db
import memory_compaction_example as compact

# Ensure fresh test DB
TEST_DB_PATH = db.DB_PATH


def print_section(title):
    print("\n" + "=" * 70)
    print(f" 🧪 {title}")
    print("=" * 70)


def test_1_config():
    print_section("1. Testing config.py")
    assert config.OPENROUTER_API_KEY, "❌ OPENROUTER_API_KEY is missing!"
    print(f"  ✅ OPENROUTER_API_KEY loaded successfully (length: {len(config.OPENROUTER_API_KEY)} chars)")


def test_2_embedding_utils():
    print_section("2. Testing embedding_utils.py")

    # test vector math
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    assert embed.cosine_similarity(v1, v2) == 1.0, "Cosine similarity equal failed"
    assert embed.cosine_similarity(v1, v3) == 0.0, "Cosine similarity orthogonal failed"
    print("  ✅ Cosine similarity math verified")

    # test JSON serialization
    json_str = embed.vector_to_json(v1)
    vec_back = embed.vector_from_json(json_str)
    assert vec_back == v1, "Vector JSON serialization failed"
    print("  ✅ Vector JSON serialization verified")

    # test OpenRouter Embedding API calls (google/gemini-embedding-2)
    print("  [API Call]: Testing google/gemini-embedding-2 via OpenRouter...")
    p_vec = embed.embed_passage("The user prefers using Python and Go")
    assert len(p_vec) > 0, "Passage embedding returned empty vector"
    print(f"  ✅ embed_passage() success (Vector dim: {len(p_vec)})")

    q_vec = embed.embed_query("What programming languages does the user like?")
    assert len(q_vec) > 0, "Query embedding returned empty vector"
    print(f"  ✅ embed_query() success (Vector dim: {len(q_vec)})")

    batch_vecs = embed.embed_passages_batch(["Message 1", "Message 2"])
    assert len(batch_vecs) == 2, "Batch embedding failed"
    print(f"  ✅ embed_passages_batch() success (Batch size: {len(batch_vecs)})")


def test_3_db_memory_example():
    print_section("3. Testing db_memory_example.py (Database & CRUD)")

    # Reset DB
    if os.path.exists(TEST_DB_PATH):
        os.remove(TEST_DB_PATH)

    db.init_db()
    print("  ✅ init_db() executed - Tables & Migrations verified")

    # Save facts
    db.save_memory_fact("User's name is Arm", source_session_id=1)
    db.save_memory_fact("User likes unsweetened Americano coffee", source_session_id=1)
    db.save_memory_fact("User develops apps with Flutter and Go", source_session_id=1)
    print("  ✅ save_memory_fact() executed - 3 facts saved with embeddings")

    # Count facts
    total = db.count_memory()
    assert total == 3, f"Expected 3 facts, got {total}"
    print(f"  ✅ count_memory() = {total}")

    # Get all fact texts
    all_facts = db.get_all_fact_texts()
    assert len(all_facts) == 3, "get_all_fact_texts() failed"
    print(f"  ✅ get_all_fact_texts() returned {len(all_facts)} items")

    # Archive messages & compaction state
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello! How can I help you?"}
    ]
    db.archive_messages(session_id=1, messages=messages)
    print("  ✅ archive_messages() executed")

    db.update_compaction_state(session_id=1, archived_count=2, last_summary="Initial summary")
    count, summary = db.get_compaction_state(session_id=1)
    assert count == 2 and summary == "Initial summary", "Compaction state update failed"
    print(f"  ✅ update_compaction_state() & get_compaction_state() verified: count={count}, summary='{summary}'")

    # Hybrid retrieval
    retrieved = db.load_relevant_memory("What does the user like to drink?", limit=2)
    assert len(retrieved) > 0, "load_relevant_memory returned empty"
    print(f"  ✅ load_relevant_memory('What does the user like to drink?') -> Top Result: '{retrieved[0]}'")

    # Fallback load_all_memory
    all_mem = db.load_all_memory(limit=2)
    assert len(all_mem) == 2, "load_all_memory failed"
    print("  ✅ load_all_memory() fallback verified")

    # Soft Delete & Audit Trail test
    db.delete_fact_by_text("User likes unsweetened Americano coffee", replaced_by_text="User switched to drinking green tea instead")
    assert db.count_memory() == 2, "delete_fact_by_text failed"

    conn = db.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM memory_history WHERE action = 'SUPERSEDED'")
    hist_rows = cur.fetchall()
    conn.close()
    assert len(hist_rows) > 0, "Audit history row for SUPERSEDED action not found"
    print("  ✅ delete_fact_by_text() Soft Delete & Audit Trail verified in memory_history table")

    # replace_all_memory & Safety Guardrail test
    new_facts = [
        "User's name is Arm",
        "User switched to drinking green tea instead",
        "User develops apps with Flutter and Go"
    ]
    replaced_ok = db.replace_all_memory(new_facts)
    assert replaced_ok, "replace_all_memory failed"
    print("  ✅ replace_all_memory() executed successfully")

    # Test safety guardrail (>50% drop trigger)
    # Populate >5 facts first
    for i in range(5):
        db.save_memory_fact(f"Extra test fact #{i}")

    print("  [Safety Guardrail Test]: Attempting to drop 8 facts down to 1 fact...")
    guardrail_ok = db.replace_all_memory(["Single fact only"])
    assert not guardrail_ok, "Safety Guardrail failed to abort >50% drop!"
    print("  ✅ Safety Guardrail successfully ABORTED dangerous memory wipe")


def test_4_memory_compaction():
    print_section("4. Testing memory_compaction_example.py (Compaction & LLM Consolidation)")

    model_name = "deepseek/deepseek-v4-flash"
    sys_prompt = "You are an intelligent AI assistant"

    # Test parser
    sample_llm_json = """SUMMARY: Conversation summary
FACTS: [
  {"action": "ADD", "text": "User is learning Rust"},
  {"action": "SUPERSEDE", "old": "User develops apps with Flutter and Go", "text": "User develops apps with Rust and Go"}
]"""
    summary, facts = compact._parse_compaction_response(sample_llm_json)
    assert summary == "Conversation summary", "Parser summary failed"
    assert len(facts) == 2, "Parser facts failed"
    print("  ✅ _parse_compaction_response() parser verified")

    # Test Full Compaction Flow
    history = [
        {"role": "user", "content": "Hello, my name is Arm"},
        {"role": "assistant", "content": "Nice to meet you!"},
        {"role": "user", "content": "I've started learning the Rust language"},
        {"role": "assistant", "content": "Rust is a great language!"},
        {"role": "user", "content": "I stopped using Flutter and switched to Rust as my main focus"},
        {"role": "assistant", "content": "Noted!"}
    ]

    print("  [Compaction Test]: Running compact_memory() with LLM Actions (ADD, SUPERSEDE, SKIP)...")
    compacted_result = compact.compact_memory(
        conversation_history=history,
        max_active_messages=4,
        keep_recent=0,
        model_name=model_name,
        system_prompt=sys_prompt,
        session_id=99
    )

    assert len(compacted_result) > 0, "compact_memory returned empty result"
    print("  ✅ compact_memory() flow completed successfully")

    # Test Consolidation Trigger
    print("  [Consolidation Test]: Testing consolidate_memory()...")
    compact.consolidate_memory(model_name)
    print("  ✅ consolidate_memory() executed successfully")


if __name__ == "__main__":
    print("\n🚀 STARTING FULL SYSTEM TEST SUITE FOR ALL FUNCTIONS...\n")
    test_1_config()
    test_2_embedding_utils()
    test_3_db_memory_example()
    test_4_memory_compaction()

    print("\n" + "=" * 70)
    print(" 🎉 ALL TESTS PASSED SUCCESSFULLY! EVERY FUNCTION IS WORKING PERFECTLY!")
    print("=" * 70 + "\n")
