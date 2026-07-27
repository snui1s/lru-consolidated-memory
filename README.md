# Dual-Tier Memory System: Solving Token Bloat for AI Agents with LRU Eviction & LLM Consolidation

> **Category:** AI Engineering, LLM Agent, Software Architecture  
> **Tech Stack:** Python, SQLite, LLM Prompt Engineering, OpenRouter API  

---

Have you ever wondered why most AI Agents or Chatbots start **slowing down**, **becoming increasingly expensive in token usage**, or sometimes **forgetting critical information** previously discussed after prolonged use across multiple sessions?

The primary root cause is usually not the LLM itself, but an **unbounded memory management system** growing without limits.

This article explores the **Long-Term Memory Management** architecture we designed and implemented to solve real-world issues in the [losna-cli](https://github.com/snui1s/losna-cli) project by seamlessly combining **Database Management (SQLite)** with **LLM Semantic Consolidation**.

---

## 1. The Hidden Pitfall of Traditional AI Agent Memory Systems

Typically, when creating an AI Agent to retain user context across sessions (e.g., name, preferences, language choices, preferred tech stacks), the standard workflow looks like this:

```mermaid
flowchart LR
    A["User Conversation"] --> B["Extract Long-Term Facts"]
    B --> C["Save to SQLite DB"]
    C --> D["Load ALL Facts into System Prompt"]
```

This seems fine initially... but after 1–2 months of active use, accumulated facts grow from 5 to 50, 200, or even 500 items!

### Consequences:
1. **Unbounded System Prompt Size**: On every conversation turn, all 500 facts are loaded into the System Prompt.
2. **Exponential Token Costs**: API costs scale linearly ($ O(n) $) with total facts.
3. **Latency & Response Slowdowns**: The LLM must process an unnecessarily long context.
4. **Stale & Contradictory Facts**: Contradictions accumulate in memory:
   - Fact #02: `"User prefers React for frontend"`
   - Fact #84: `"User switched from React to Vue"`
   - Fact #102: `"User uses Vue with TypeScript"`
   *(The LLM becomes confused about what the user actually currently uses.)*

---

## 2. New Architecture: 2-Tier Memory Strategy

To resolve these issues, we designed a **2-Tier Dual Strategy** architecture that clearly separates responsibilities between **Short-Term Compaction**, **Hot-Memory Retrieval (LRU)**, and **Background Semantic Consolidation**.

```mermaid
flowchart TD
    User["User Input / Conversation"] --> Compaction["1. Context Compaction & Fact Extraction<br/>Compact context and extract new facts"]
    Compaction --> DB[("2. SQLite Long-Term Storage<br/>(memory table with last_used_at)")]

    subgraph DualStrategy ["Dual-Tier Memory Strategy"]
        direction LR
        Tier1["Tier 1: Hard Cap + LRU Eviction<br/>- Fetch latest 30 facts only<br/>- Refresh last_used_at = now()<br/>- Token Cost O(1)"]
        Tier2["Tier 2: LLM Consolidation<br/>- Triggers when Facts > 40<br/>- Merge / Deduplicate / Supersede<br/>- Consolidates down to ≤ 20 Facts"]
    end

    DB -->|Every prompt loop| Tier1
    DB -->|When Facts > 40| Tier2

    Tier1 --> Prompt["Inject 30 Facts into System Prompt"]
    Tier2 -->|Atomic Swap| DB
```

---

## 3. Deep Dive into Database & Memory Code

### Tier 1: Hybrid Relevance-Aware & LRU Retrieval (OpenRouter `intfloat/multilingual-e5-large`)

Instead of pulling all facts or relying purely on timestamps, we compute a **Hybrid Score** combining semantic relevance to the current user message and temporal recency:

$$\text{Score} = \alpha \cdot \text{Recency} + \beta \cdot \text{Similarity}$$

1. Add `embedding` (OpenRouter `intfloat/multilingual-e5-large`) and `last_used_at` columns in SQLite.
2. When a user sends a message, embed the query (`query: <message>`) and calculate cosine similarity against stored fact embeddings (`passage: <fact>`).
3. Select the **Top N (e.g., 30 Facts)** with highest hybrid score and update `last_used_at = now()` **only** for those selected facts.

#### Code example (Tier 1 Implementation):

```python
MEMORY_FACT_LIMIT = 30  # Cap for facts injected into System Prompt

def load_relevant_memory(current_message, limit=MEMORY_FACT_LIMIT, alpha=0.3, beta=0.7):
    """
    Hybrid Memory Retrieval: Score = alpha * Recency + beta * Similarity
    Uses OpenRouter 'intfloat/multilingual-e5-large' embeddings.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, fact_text, embedding, last_used_at FROM memory WHERE embedding IS NOT NULL")
    rows = cur.fetchall()

    if not rows:
        conn.close()
        return []

    query_vec = embed_query(current_message)
    now = datetime.now()

    scored = []
    for row in rows:
        fact_vec = vector_from_json(row["embedding"])
        similarity = cosine_similarity(query_vec, fact_vec)
        recency = _recency_score(row["last_used_at"], now)
        score = alpha * recency + beta * similarity
        scored.append((score, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:limit]

    # Refresh last_used_at only for selected top-N facts
    now_iso = now.isoformat()
    cur.executemany(
        "UPDATE memory SET last_used_at = ? WHERE id = ?",
        [(now_iso, item[1]["id"]) for item in top]
    )
    conn.commit()
    conn.close()
    return [item[1]["fact_text"] for item in top]
```

> **Key Advantage:** System Prompt token cost is **capped at $ O(1) $**, while ensuring facts relevant to the current conversation turn are dynamically retrieved even if they haven't been accessed in a long time.

---

### Tier 2: LLM Periodic Consolidation (AI Semantic Summarization & Deduplication)

While LRU manages prompt size effectively, the database can still accumulate redundant or conflicting facts over time.

Whenever total facts in the database exceed **40 items** (`CONSOLIDATION_THRESHOLD = 40`), a background job invokes the LLM to run **Semantic Consolidation**, reducing total facts back down to **20 items** (`CONSOLIDATION_TARGET = 20`).

#### Code example (Tier 2 Implementation):

```python
CONSOLIDATION_THRESHOLD = 40
CONSOLIDATION_TARGET = 20

CONSOLIDATION_PROMPT = """\
You are a memory-management system. Below is a list of {count} facts previously learned about the user.
Your job is to produce a SHORTER, HIGHER-QUALITY list of at most {target} facts by applying these rules:

1. **Merge**: Combine facts about the same topic into one richer sentence.
2. **Supersede**: When a newer fact contradicts an older one, keep ONLY the newer version.
3. **Deduplicate**: Drop facts that are near-identical in meaning.
4. **Preserve breadth**: Keep distinct topics intact.
5. **Keep it factual**: Do not invent new info.

Return ONLY a JSON array of strings.
--- FACTS ---
{facts}
"""

def consolidate_memory(model_name):
    total = db.count_memory()
    if total <= CONSOLIDATION_THRESHOLD:
        return

    # 1. Fetch all facts uncapped
    all_facts = db.load_all_memory(limit=total)
    numbered = "\n".join(f"{i+1}. {f}" for i, f in enumerate(all_facts))

    prompt = CONSOLIDATION_PROMPT.format(
        count=len(all_facts),
        target=CONSOLIDATION_TARGET,
        facts=numbered,
    )

    # 2. Send facts to LLM for semantic compression
    response = client.chat.send(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    consolidated_facts = json.loads(response.choices[0].message.content)

    # 3. Atomic Swap: Replace all old entries in DB with consolidated set
    db.replace_all_memory(consolidated_facts)
```

---

## 4. Demonstration Results

Running the simulation script:

```bash
uv run .\example-memory\demo.py
```

### Execution Output:

```text
=== 1. Adding initial facts ===
 Saved new fact: 'User's name is Nell'
 Saved new fact: 'User likes React'
 Saved new fact: 'User works as DevOps'
 Saved new fact: 'User uses TypeScript'
 Saved new fact: 'User likes jazz music'
 Saved new fact: 'User switched from React to Vue'
 Saved new fact: 'User uses uv for Python'

=== 2. Loading Memory for System Prompt (Capped at 5) ===
Facts injected to System Prompt (5 items):
  - User uses uv for Python
  - User switched from React to Vue
  - User likes jazz music
  - User uses TypeScript
  - User works as DevOps

=== 3. Adding more facts to trigger consolidation (> 8) ===
 Saved new fact: 'User likes locked-room mystery novels'
 Saved new fact: 'User works as Senior DevOps Engineer'

 [Consolidation Triggered]: 9 facts exceed threshold (8)
 Sending all facts to LLM for merging, deduplication, and superseding...
 [Consolidation Complete]: Memory compressed from 9 -> 4 facts.

=== 4. Final Memory State after Consolidation ===
  - User's name is Nell and works as a Senior DevOps Engineer
  - User switched from React to Vue for frontend development
  - User prefers TypeScript and uv for Python environment management
  - User enjoys jazz music and locked-room mystery novels
```

Key Observations:
- Outdated facts such as `"User likes React"` were automatically removed, superseded by `"switched from React to Vue"`.
- Related facts like `"User works as DevOps"` and `"Senior DevOps Engineer"` were merged into a complete sentence.
- Fact count was reduced from 9 to 4 higher-quality items.

---

## 5. Comparison Summary (Key Takeaways)

| Metric / Dimension | Naive Memory System | 2-Tier Memory Strategy (Our Approach) |
| :--- | :--- | :--- |
| **System Prompt Size** | Grows continuously ($ O(n) $) | **Constant $ O(1) $** (Capped at 30 items) |
| **Token Cost / Turn** | Increases over time | **Predictable and constant** |
| **Data Accuracy** | Duplications & contradictions accumulate | Facts are continually updated, merged, & superseded |
| **Response Latency** | Degrades over time | **Consistently fast** |

---

## 6. Architectural Limitations & Improvement Roadmap

While the initial 2-Tier strategy effectively solves prompt token bloat, real-world deployment reveals several critical limitations that need to be addressed for production robustness:

### 1. Relevance-Aware Retrieval vs. Recency-Only Eviction (Most Critical)
* **Limitation:** Pulling facts based solely on `last_used_at` timestamps ignores whether a fact is relevant to the current conversation turn.
* **Roadmap:** Implement **Hybrid Retrieval** ($\text{Score} = \alpha \cdot \text{Recency} + \beta \cdot \text{Similarity}$) by generating query embeddings and comparing cosine similarity against stored fact vectors.

### 2. Semantic Fact Deduplication vs. Character Matching
* **Limitation:** String Edit Distance (`difflib`) fails on semantic negation (e.g. `"User likes React"` vs `"User no longer likes React"` share high text similarity, causing incorrect deduplication).
* **Roadmap:** Shift to LLM-driven compaction actions (`ADD`, `SUPERSEDE`, `SKIP`) by passing existing memory context into the prompt so the LLM flags replacements directly.

### 3. Soft Delete & Audit Trail vs. Direct Deletion
* **Limitation:** `replace_all_memory()` uses hard deletes (`DELETE FROM memory`), risking permanent data loss if LLM consolidation hallucinates or returns invalid JSON.
* **Roadmap:** Archive snapshots to a `memory_history` table before deletion to preserve traceability and allow rollback.

### 4. Concurrency & Transaction Control
* **Limitation:** Multi-session write operations can cause race conditions or `database is locked` errors during background consolidation.
* **Roadmap:** Enable SQLite WAL mode (`PRAGMA journal_mode = WAL`) and wrap consolidation read-writes inside atomic `BEGIN IMMEDIATE` transactions.

### 5. Pinned Facts Support
* **Limitation:** Critical static information (such as user identity or safety constraints) risks being evicted or merged during periodic consolidation.
* **Roadmap:** Add a `pinned` boolean flag in schema to ensure critical facts are always retrieved first and protected from consolidation merging.

### 6. Error Visibility in Parsing
* **Limitation:** `_parse_compaction_response()` silently falls back to empty facts when LLM output formats are malformed, hiding data loss.
* **Roadmap:** Add explicit warning logs when response parsing fails so malformed LLM responses are immediately diagnosable.

---

## Version 0.2.0 Updates: Production Hardening & Architecture Enhancements

In the latest **v0.2.0 update**, we addressed these limitations with core production-grade enhancements:

### 1. LLM-Driven Fact Deduplication & Superseding (ADD / SUPERSEDE / SKIP)
* Existing facts are passed directly into the LLM Compaction prompt, allowing structured JSON actions: `ADD`, `SUPERSEDE`, and `SKIP`.

### 2. Soft Delete & Audit Trail (`memory_history` Table)
* All superseded or consolidated facts are snapshot-archived into `memory_history` before deletion.

### 3. Production Safety Guardrails
* Added a `min_retention_ratio` guardrail to abort consolidation if total memory unexpectedly drops by **>50%**.

### Automated Test Suite
Run the comprehensive test suite covering all modules and new features:
```bash
uv run python test_all_functions.py
```

---

## Applying This to Your Projects

You can adapt this pattern for your AI Agents or LLM frameworks:
1. **Design DB schema** to support `last_used_at` timestamps.
2. **Cap retrieved facts** injected into System Prompts using LRU retrieval.
3. **Trigger background LLM consolidation** when DB entry thresholds are crossed.



