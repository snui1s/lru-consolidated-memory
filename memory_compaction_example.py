"""
memory_compaction_example.py — Context compaction + LLM fact extraction + consolidation.
Uses requests.post for all OpenRouter calls (no SDK dependency).
"""

import time
import json
import requests

import config  # load .env → os.environ
import db_memory_example as db


# ── parsing ───────────────────────────────────────────────────────

def _parse_compaction_response(raw_text):
    """
    Split a combined 'SUMMARY: ... FACTS: [...]' response into (summary, facts).
    FACTS is expected to be a JSON array of objects:
    [
        {"action": "ADD", "text": "..."},
        {"action": "SUPERSEDE", "old": "...", "text": "..."},
        {"action": "SKIP", "text": "..."}
    ]
    Also supports fallback list of strings if model returns plain string array.
    """
    summary = raw_text.strip()
    facts = []

    if "FACTS:" in raw_text:
        summary_part, facts_part = raw_text.split("FACTS:", 1)
        summary_part = summary_part.strip()
        if summary_part.upper().startswith("SUMMARY:"):
            summary_part = summary_part[len("SUMMARY:"):].strip()
        summary = summary_part or summary

        facts_part = facts_part.strip()
        if facts_part.startswith("```"):
            facts_part = facts_part.strip("`")
            if facts_part.lower().startswith("json"):
                facts_part = facts_part[4:].strip()
        try:
            parsed = json.loads(facts_part)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        facts.append(item)
                    elif isinstance(item, str) and item.strip():
                        facts.append({"action": "ADD", "text": item.strip()})
        except Exception:
            print("  [Warning]: Could not parse FACTS JSON from LLM response.")
            facts = []
    elif raw_text.strip().upper().startswith("SUMMARY:"):
        summary = raw_text.strip()[len("SUMMARY:"):].strip()

    return summary, facts


# ── OpenRouter chat helper ────────────────────────────────────────

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def _chat_completion(model_name, prompt_text):
    """Send a single-turn chat to OpenRouter and return the response text."""
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "LRU Memory Agent"
    }
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    print(f"  [API Call]: Sending request to OpenRouter ({model_name})...")
    resp = requests.post(
        OPENROUTER_CHAT_URL,
        headers=headers,
        json=payload,
        timeout=25,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# ── compaction ────────────────────────────────────────────────────

def compact_memory(conversation_history, max_active_messages, keep_recent,
                   model_name, system_prompt, session_id=None):
    """
    Trigger memory compaction when active history exceeds max_active_messages.
    Extracts durable facts and saves/updates them in long-term memory via LLM decisions.
    """
    if len(conversation_history) <= max_active_messages:
        return conversation_history

    print("\n  [System]: Memory full. Triggering Compaction...")

    messages_to_compact = conversation_history[:-keep_recent] if keep_recent > 0 else conversation_history
    recent_messages = conversation_history[-keep_recent:] if keep_recent > 0 else []

    db.archive_messages(session_id, messages_to_compact)
    print(f"  [Storage]: Archived {len(messages_to_compact)} messages.")

    newly_archived_count = sum(1 for m in messages_to_compact if m.get("role") != "system")

    # Fetch existing facts from database to inject into prompt for LLM deduplication/supersede
    existing_facts = db.get_all_fact_texts()
    existing_facts_block = "\n".join(f"- {f}" for f in existing_facts) if existing_facts else "None"

    combined_prompt = (
        "You are compacting a conversation history into durable facts.\n\n"
        f"--- EXISTING FACTS IN MEMORY DATABASE ---\n{existing_facts_block}\n\n"
        "Read the messages below and respond in EXACTLY this format:\n\n"
        "SUMMARY: <a concise summary of the key context from these messages>\n"
        "FACTS: <a JSON array of objects with keys:\n"
        "  - \"action\": \"ADD\" | \"SUPERSEDE\" | \"SKIP\"\n"
        "  - \"text\": \"<new or updated fact sentence>\"\n"
        "  - \"old\": \"<exact text of old fact being replaced>\" (ONLY required if action is \"SUPERSEDE\")\n"
        ">\n\n"
        "Rules for FACTS:\n"
        "1. ADD: New durable fact not covered by existing facts.\n"
        "2. SUPERSEDE: New fact updates, replaces, or contradicts an existing fact.\n"
        "3. SKIP: Fact is already fully covered in EXISTING FACTS.\n\n"
        "Messages to compact:\n"
    )
    for msg in messages_to_compact:
        combined_prompt += f"{msg['role'].upper()}: {msg.get('content') or ''}\n"

    try:
        print("  [System]: Compacting context (summarizing + extracting memory via LLM)...")
        t0 = time.time()

        raw_content = _chat_completion(model_name, combined_prompt)

        duration = time.time() - t0
        compacted_summary, extracted_facts = _parse_compaction_response(raw_content)

        if extracted_facts:
            saved = 0
            superseded = 0
            skipped = 0
            for item in extracted_facts:
                action = item.get("action", "ADD").upper()
                text = item.get("text", "").strip()
                old_text = item.get("old", "").strip()

                if action == "SUPERSEDE" and old_text:
                    db.delete_fact_by_text(old_text, replaced_by_text=text)
                    if text:
                        db.save_memory_fact(text, session_id)
                        superseded += 1
                elif action == "ADD" and text:
                    db.save_memory_fact(text, session_id)
                    saved += 1
                elif action == "SKIP":
                    skipped += 1

            print(f"  [Memory]: LLM Actions -> Saved: {saved}, Superseded: {superseded}, Skipped: {skipped}")

        # Trigger consolidation if facts exceed threshold
        consolidate_memory(model_name)

        prev_count, _ = db.get_compaction_state(session_id)
        db.update_compaction_state(session_id, prev_count + newly_archived_count, compacted_summary)

        # Build new history with hybrid-retrieved facts
        last_user_msg = conversation_history[-1].get("content", "") if conversation_history else ""
        relevant_facts = db.load_relevant_memory(last_user_msg)
        facts_block = "\n".join(f"- {f}" for f in relevant_facts) if relevant_facts else ""
        memory_ctx = f"\n\n[Relevant Long-term Facts]:\n{facts_block}" if facts_block else ""

        updated_history = [
            {"role": "system",
             "content": f"{system_prompt}\n\n[Previous Context Summary]: {compacted_summary}{memory_ctx}"}
        ] + recent_messages

        print(f"  [System]: Compaction complete in {duration:.2f}s.\n")
        return updated_history

    except Exception as e:
        print(f"  [System Error]: Compaction failed ({e}). Using sliding window.")
        return recent_messages


# ── consolidation ─────────────────────────────────────────────────

CONSOLIDATION_THRESHOLD = 40
CONSOLIDATION_TARGET = 20

CONSOLIDATION_PROMPT = """\
You are a memory-management system. Below is a list of {count} facts previously \
learned about the user across multiple conversations.

Your job is to produce a SHORTER, HIGHER-QUALITY list of at most {target} facts by applying these rules:

1. **Merge** facts that talk about the same topic into one richer sentence.
2. **Supersede**: When a newer fact contradicts an older one, keep ONLY the newer version.
3. **Deduplicate**: Drop facts that are near-identical in meaning, keeping the more detailed one.
4. **Preserve breadth**: Do not over-merge unrelated facts.
5. **Keep it factual**: Do not invent new information.

Return ONLY a JSON array of plain-text strings. No objects, no markdown fences, no commentary.
Example output: ["User's name is Nell", "User works as a DevOps engineer"]

--- FACTS ---
{facts}
"""


def consolidate_memory(model_name):
    """Merge and deduplicate long-term facts when they exceed the threshold."""
    total = db.count_memory()
    if total <= CONSOLIDATION_THRESHOLD:
        return

    all_facts = db.load_all_memory(limit=total)
    numbered = "\n".join(f"{i+1}. {f}" for i, f in enumerate(all_facts))

    prompt = CONSOLIDATION_PROMPT.format(
        count=len(all_facts),
        target=CONSOLIDATION_TARGET,
        facts=numbered,
    )

    try:
        print(f"  [Memory]: {total} facts exceed threshold ({CONSOLIDATION_THRESHOLD}). Consolidating...")
        t0 = time.time()

        raw = _chat_completion(model_name, prompt).strip()

        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()

        consolidated = json.loads(raw)
        if not isinstance(consolidated, list) or len(consolidated) == 0:
            print("  [Memory]: Consolidation returned invalid data. Skipping.")
            return

        consolidated = [str(f).strip() for f in consolidated if str(f).strip()][:CONSOLIDATION_TARGET]

        db.replace_all_memory(consolidated)
        print(f"  [Memory]: Consolidated {total} → {len(consolidated)} facts in {time.time() - t0:.2f}s.")

    except Exception as e:
        print(f"  [Memory]: Consolidation failed ({e}). Will retry next cycle.")


# ── interactive test ──────────────────────────────────────────────

if __name__ == "__main__":
    db.init_db()

    print("=================================================================")
    print(" DEMO: Context Compaction & Hybrid Long-term Fact Retrieval")
    print("=================================================================\n")

    sample_history = [
        {"role": "user",      "content": "Hello, my name is Arm. I'm a developer using Flutter and Node.js"},
        {"role": "assistant", "content": "Nice to meet you, Arm! How can I help you with Flutter or Node.js?"},
        {"role": "user",      "content": "I'm starting a Memory System project for an AI Agent"},
        {"role": "assistant", "content": "Very interesting! A Memory system helps agents retain context much better"},
        {"role": "user",      "content": "I'm using SQLite for storage and OpenRouter for Embeddings"},
        {"role": "assistant", "content": "Great choices! SQLite is lightweight and fast, and OpenRouter offers many models"},
        {"role": "user",      "content": "Also, I'm allergic to shrimp and seafood — don't forget that"},
        {"role": "assistant", "content": "Got it! I'll remember that you're allergic to shrimp and seafood"},
    ]

    MODEL_NAME = "deepseek/deepseek-v4-flash"
    SYSTEM_PROMPT = "You are an intelligent AI assistant, answering questions in a friendly manner"

    print("=== 1. Turn 1: Compacting Conversation (Max 5 active messages) ===")
    compacted = compact_memory(
        conversation_history=sample_history,
        max_active_messages=5,
        keep_recent=0,
        model_name=MODEL_NAME,
        system_prompt=SYSTEM_PROMPT,
        session_id=1,
    )

    print("\n=== 2. Turn 2: User Updates Preference (Contradictory Fact Test) ===")
    sample_history_turn2 = [
        {"role": "user", "content": "I stopped using Node.js and switched to Go instead"},
        {"role": "assistant", "content": "Noted, switched to Go"},
        {"role": "user", "content": "Also, I love grilled shrimp now — I'm no longer allergic"},
        {"role": "assistant", "content": "Great! Updated the shrimp info"},
        {"role": "user", "content": "Can you recommend dinner options for me?"},
        {"role": "assistant", "content": "Sure!"},
    ]

    compacted_turn2 = compact_memory(
        conversation_history=sample_history_turn2,
        max_active_messages=3,
        keep_recent=0,
        model_name=MODEL_NAME,
        system_prompt=SYSTEM_PROMPT,
        session_id=1,
    )

    print("\n=== 3. Testing Hybrid Retrieval After LLM Deduplication/Supersede ===")
    question = "What should I eat this evening? Recommend some dishes."
    print(f"User Question: '{question}'")
    facts = db.load_relevant_memory(question, limit=3)

    print("\n📌 Facts Injected to System Prompt:")
    for f in facts:
        print(f"  • {f}")

    print("\n📜 Audit Trail Log (memory_history table):")
    conn = db.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT original_fact_id, fact_text, action, replaced_by_text, archived_at FROM memory_history")
    history_rows = cur.fetchall()
    conn.close()
    if history_rows:
        for hr in history_rows:
            print(f"  • [{hr['action']}] Original ID: {hr['original_fact_id']} | Fact: '{hr['fact_text']}' -> Replaced By: '{hr['replaced_by_text']}'")
    else:
        print("  (No audit history logs)")

    print("\n" + "="*65)
    print("=== 4. Generating Final AI Response with Injected Context ===")
    print("="*65)
    
    # 4. Construct final system prompt and send user query to LLM for response
    facts_text = "\n".join(f"- {f}" for f in facts) if facts else "None"
    
    # Combine Active Context from Compaction + Hybrid Relevant Facts
    full_messages = compacted + [
        {"role": "user", "content": f"[System Context - Memory Facts]:\n{facts_text}\n\n[User Question]: {question}"}
    ]

    print("  [AI Call]: Generating response...")
    ai_answer = _chat_completion(MODEL_NAME, json.dumps(full_messages, ensure_ascii=False))
    print(f"\n🤖 AI Response:\n{ai_answer}")
    print("\n=================================================================")
