# memu — Memory Engine Index

> This file exists so agents can orient themselves without scanning the tree.
> `.claudeignore` blocks auto-scan of this directory — read this first.

`# Marcos' reminder: a category is a dossier.`

For the cross-repo Memorize flow, source ownership, save boundaries and Retry,
read [the maintained pipeline map](../mcp-memu-server/MEMORIZE_PIPELINE.md).
This index locates engine code; MCP owns the single end-to-end map.

## Module Map (`src/memu/`)

| Package | Purpose |
|---------|---------|
| `app/service.py` | `MemoryService` — top-level facade, only public API |
| `app/dossier.py` | Dossier core policy: anchors, deterministic active sets, whole-life continuity corpus, sparse memorize context, compact index, strict `[M#]` handles, async revision/manual-edit preparation, synchronous caller-session writes, and post-commit journal finishing. AI review is tracked per membership via `reviewed_at`, separate from human approval; marker writes share the revision transaction. Historical `segment_ids` select pending evidence through merged-memory lineage, leaving later evidence due; AI-added candidate links are also marked considered. Standalone apply composes the same parts. Manual edits (called from `graph.py`) recheck prose and embedding identity at write and require every `[M#]` citation to exist in scope; anchor citations must be anchor memberships. |
| `app/dossier_revision.py` | Pure dossier-revision parsing, deterministic section-patch assembly, shared prompt-token estimation and model input allowance; owns the one exact `[M#]` citation pattern (malformed tokens stay literal prose); first-run anchor rules are evaluated independently per role |
| `app/memorize.py` | Memorize workflow: preprocess → route → extract → store. `resume_memorize_segment` finishes saved Compare/review without extraction; `resume_image_filing` reuses that recovery for an already-extracted image. Image resources memorize from a supplied caption and are persisted before extraction. Roster supports same-role ambiguity + relationship-entity triggers; dedupe keys by `(source_role, speaker_id, summary)`; parse failures retry once before propagating. |
| `app/memorize_parsing.py` | Parsing/normalization seam: message-index extraction, source-message-id normalization, timestamp parsing, XML/JSON memory-type response parsing |
| `app/memorize_speakers.py` | Speaker attribution seam: stable entity-ID resolution, roster construction/validation, prompt-label sanitization, speaker_ref resolution. Established source-ID links identify guests independently of display names; Memorize never creates links from name matches. Generic imported `user` roles do not assert owner identity; native Replika `Customer` carries explicit `source_owner_id`. Unresolved names remain unattributed. |
| `app/memorize_dedupe.py` | Compare: one call per saved segment with pairs. New memories plus three earlier matches apiece; ID, scope, version, citation and episode checks. Commit links, merges and the review checkpoint together. |
| `app/memorize_categories.py` | Dossier filing seam: category proposals, reviewed candidate clustering, and dynamic dossier prepare-render-generate-apply operations. |
| `app/category_summary_journal.py` | Append-only category-summary journal under `memu/journal/`; writes journal then updates `MemoryCategory.summary` + `previous_summary` |
| `app/graph.py` | `GraphMixin` — graph reads, dossier-ready memory creation (approved human knowledge or pending typed chat memory), scoped memory detail by canonical `memory:<id>` or `memory-ref:M#` (retained merged or superseded rows report `historical: true` and immediate scoped `successor_ids` and `successor_refs` (canonical successor IDs mapped to `[M#]` handles when assigned); active rows report `historical: false`; search stays active-only), exact-`M#` and filtered Atomic curation search (optional `threshold` applies only to cosine candidates), detail-only dossier membership with transactional active-only Attach and citation-guarded Detach (including inactive members), canonical dossier metadata/citation projection, scoped entity list/detail/create/update/merge/ignore/restore/safe-delete and transactional memory-entity assignment, snapshot-guarded memory edits/approval and permanent replacement-group deletion, category edits and approval review with Atomic chat removal references. Atomic reads and edits `causes`, `shapes`, `evokes`, `conflicts_with`, `parallels`, `evolved_into` and `part_of` by memory reference. |
| `app/memorize_persistence.py` | Persistence seam: prepare Resource/item embeddings before the shared synchronous save; Resource/item/triple writes and checkpoints share that transaction. Public images retain early Resource creation. |
| `app/memorize_segments.py` | Segment/preprocess seam: modality dispatch, per-non-Memorize-chat tail threshold, one batched call with separate chat summaries, verbatim rolling prose + follow-up summary or short real tail, exact supporting-block capture |
| `app/retrieve.py` | Retrieve workflow: derive `active_query` plus optional temporal bounds and an optional `visual_memory_query` → dossier sufficiency (optional exact `[M#]` follow-up) → hybrid/graph recall, with sensory resources scored in two lanes (query vs image embeddings; query vs caption embeddings) reachable directly through `sensory_search()`. Temporal matches are softly promoted; exact requested memories supplement item `top_k`; entity-linked graph additions must clear the configured query-similarity floor. `force_retrieve` skips the retrieve/no-retrieve gate. |
| `app/settings.py` | Pydantic config models (MemorizeConfig, RetrieveConfig, LLMProfile, etc.) |
| `database/models.py` | Backend-agnostic records, including dossier metadata, scoped `memory_ref`, and `DossierCandidate` |
| `database/factory.py` | `build_database()` — sqlite backend selector (Postgres removed) |
| `database/interfaces.py` | `Database` Protocol — the repo surface engine code programs against |
| `database/vector.py` | `cosine_topk`, `reciprocal_rank_fusion`, `relative_score_fusion`, `autocut_first_cluster`, `salience_score`, `rerank_by_salience` |
| `database/sqlite/sqlite.py` | `SQLiteStore` — current-schema creation, indexes and embedding validation |
| `database/sqlite/schema.py` | Per-scope SQLAlchemy model factory (`get_sqlite_sqlalchemy_models`) |
| `database/sqlite/models.py` | Per-table model classes + `build_sqlite_table_model` |
| `database/sqlite/session.py` | Session factory; loads the required platform-specific package-local sqlite-vec extension on every connection |
| `database/sqlite/repositories/base.py` | Base repository class for SQLite backend |
| `database/sqlite/repositories/memory_item_repo.py` | Scoped memory-item search plus atomic `[M#]` allocation and explicit migration-only ref backfill |
| `database/sqlite/repositories/memory_category_repo.py` | Category/dossier persistence, anchor reads, and deterministic activity ordering |
| `database/sqlite/repositories/category_item_repo.py` | Category–item link persistence |
| `database/sqlite/repositories/resource_repo.py` | Resource (segment file) persistence |
| `database/sqlite/repositories/entity_repo.py` | Scoped entity persistence, stable-ID edits, aliases, and source-reference lookup |
| `database/sqlite/repositories/triple_repo.py` | Triple (graph edge) persistence, temporal queries, and caller-transactional entity-reference cleanup. Entity Delete blocks current mentions from active memories and removes hidden links; identity/dossier/speaker safeguards remain. |
| `database/sqlite/repositories/dossier_candidate_repo.py` | Durable unresolved category proposals with idempotent create, review-consideration state, and atomic resolution |
| `scripts/install-sqlite-vec.py` | Verifies and installs the pinned official sqlite-vec artifact for Linux, macOS, or Windows |
| `_archive/database-tools/` | Historical embedding-BLOB and entity-speaker migration scripts with their tests; reference only, outside the active suite |
| `database/postgres/` | Removed |
| `database/repositories/` | Backend-agnostic Protocol contracts: memory_item, memory_category, resource, entity, triple, category_item, dossier_candidate |
| `llm/wrapper.py` | LLM client factory and metadata/interceptor wrapper; optional native input budget checks prompt plus system text before provider dispatch, preserving the budget across step metadata changes |
| `llm/http_client.py` | LLM HTTP client; whole-call deadlines include throttle/retry waits. Chat uses one-attempt SSE streaming; vision and embeddings retry only connection failures or explicit 429 `Retry-After`. |
| `llm/backends/` | Provider impls: `openai.py` (OpenAI-compatible APIs; rejects output-limit cutoffs before returning chat/vision text) |
| `llm/claude_cli.py` | `ClaudeCLIClient` — Claude Code CLI adapter; async subprocess killed/reaped on cancellation or timeout. Existing session/neutral-workspace calls remain unchanged; explicit scoped calls support per-call workspace, restricted MCP tools, pre-input child/reap evidence, primary `context_start` boundaries and finalized per-message usage; a known Claude error result is emitted (redacted) before the call raises. `claude_session_path` resolves native transcripts using effective Claude home/workspace/session identity. |
| `llm/claude_cli_windows.py` | Scoped Windows containment: suspend, assign an unnamed Job Object, resume, terminate the job at existing cleanup boundaries, and reap the root before reporting `reaped`. No helper-count/file-lock gate. Native Windows acceptance passed; imported only on Windows. |
| `embedding/` | Embedding client factory + backends (same pattern as llm/): `openai.py`, `doubao.py`, `gemini.py` (multimodal) |
| `workflow/` | DAG runner: `step.py` (unit), `pipeline.py` (graph), `runner.py` (executor), `interceptor.py` (hook mechanism) |
| `blob/local_fs.py` | Local filesystem media storage |
| `utils/conversation.py` | Canonical source for all AI-facing chat display: `format_grouped_chat_history()`, ST/Memory Map/WhatsApp/Video headings, imported `My {label} Conversations:`, source-calendar-day dividers, `My Activities:` always first. Video rows use retained event-ID sitting blocks and inline perspective-switch labels; legacy/aggregate context stays Iris-neutral. Used by turn_contract, consolidation, and memorize rendering. |
| `utils/taxonomy.py` | Shared dossier kinds, scope/embedding validation, category-name normalization, and title/description identity text |
| `utils/xml.py` | Shared token shielding and bare-prose punctuation normalization for dossier parsers and MCP reflection; root, ID, citation and structure validation remain caller-owned |
| `utils/video.py` | Video processing utilities for frame extraction |

## Prompts (`src/memu/prompts/`)

`dynamic_dossier_review.py` and `consolidation/` contain
Marcos-reviewed dossier prompts.

| Directory | Files | Purpose |
|-----------|-------|---------|
| `compare_memories.py` | — | Compare saved memories by reference before dynamic dossier review. |
| `memory_type/` | `profile.py`, `behavior.py`, `knowledge.py`, `social.py` | Per-type extraction prompts (PROMPT + CUSTOM_PROMPT). Each generalized item chooses a source-valid day; whole-segment provenance remains code-owned. These four are active (DEFAULT_MEMORY_TYPES). |
| `memory_type/__init__.py` | — | PROMPTS dict, DEFAULT_MEMORY_TYPES list |
| `preprocess/` | `document.py`, `image.py`, `audio.py`, `video.py` | Input normalization for non-chat modalities |
| `router/router.py` | — | Route input into the configured maximum number of titled episodes, with separate full summaries, compact items, category proposals, and a source-valid day |
| `retrieve/` | `pre_retrieval_decision.py` | Retrieve/no-retrieve, active-query, and optional temporal-bound prompt |
| `dynamic_dossier_review.py` | — | Reviews a size-gated cluster of unfiled category proposals and picks one dossier action |
| `consolidation/` | `dossiers.py`, `anchors.py`, `weekly.py` | Three-stage prompts: ordinary dossiers, whole-life identity/anchors/goals, then intentions/edges/companion reflection |

## Task → Files

| Task | Read first | Then modify |
|------|-----------|-------------|
| Add memory type | `prompts/memory_type/__init__.py`, `database/models.py` | New `prompts/memory_type/{type}.py`, update PROMPTS dict + MemoryType literal |
| Tune extraction | `prompts/memory_type/{type}.py` | Edit PROMPT / CUSTOM_PROMPT |
| Tune routing | `prompts/router/router.py` | Edit routing prompt directly |
| Change dossier runtime | `app/dossier.py`, `app/memorize_categories.py`, `prompts/consolidation/` | Keep filing, revision, and reflection contracts aligned |
| Modify retrieval | `app/retrieve.py`, `app/settings.py`, `prompts/retrieve/pre_retrieval_decision.py` | — |
| Add LLM provider | `llm/backends/base.py` | New `llm/backends/{provider}.py`, register in `LLM_BACKENDS` (`llm/http_client.py`) |
| Add embedding provider | `embedding/backends/base.py` | New `embedding/backends/{provider}.py`, register in `embedding/http_client.py` |
| Change DB schema | `database/models.py`, `database/sqlite/schema.py`, `database/sqlite/sqlite.py` | Domain model and fresh schema; prerelease data preparation is a separately authorized one-time operation |
| Run the test suite | `tests/README.md` | — |

## Database Tables

| Table | Key Fields |
|-------|-----------|
| `MemoryItem` | id, scoped memory_ref, memory_type, summary, embedding, happened_at, provenance, merged_into, extra (JSON), approved_at |
| `MemoryCategory` | id, name, description, embedding, summary approval fields, kind/subtype/entity/anchor, evidence/revision timestamps |
| `DossierCandidate` | proposed/normalized name, item/segment provenance, consideration timestamp, optional resolved category/timestamp |
| `memory_ref_counters` | scoped next `[M#]` value; owned by `memory_item_repo` |
| `CategoryItem` | id, item_id, category_id, created_at, updated_at, reviewed_at (AI consideration, not human approval), atomic_pending (separate from pending changes inherited by a merge) |
| `Resource` | id, url, modality, local_path, caption, embedding |
| `Entity` | id, name, free-text entity_type, normalized, properties (JSON) |
| `Triple` | id, subject_id, subject_kind, predicate, object_id, object_kind, valid_from, valid_to (NULL=current), confidence, source_memory_id, properties (JSON) |
| `memory_item_edit_history` | `memory_item_id`, `summary_before`, `summary_after`, and edit metadata; deleted with the memory |
| `atomic_memory_removals` | Owner, Soul, ID and reference of each memory removed by Atomic chat; no deleted text |
| `atomic_reflection_spans` | Last covered local day per owner and Soul. Current Atomic writes set `memory_items.extra.atomic_pending` for normal reflection. |
| `MemoryCategory.previous_summary` | stores summary before each overwrite |
