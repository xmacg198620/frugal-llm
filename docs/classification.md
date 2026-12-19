# Dynamic Routing & Prompt Classification Architecture

This document details how Frugal LLM dynamically evaluates incoming prompts to select the optimal model architecture and provider target, and explains the prompt extraction, tiered trimming, and classifier pipeline mechanics.

---

## 1. Overview & Trigger Modes

When a client sends a request to Frugal LLM with a model set to `auto` (or any alias defined under `dynamic_routing.auto_aliases`), the proxy runs prompt classification to determine the most cost-effective and capable target `provider/model` before forwarding the request.

Dynamic routing supports both:
- **Chat Completions API** (`POST /v1/chat/completions`)
- **OpenAI Responses API** (`POST /v1/responses`)

### Trigger Modes

In `config.yaml`, `dynamic_routing.trigger_mode` controls when classification is activated:

| Mode | Behavior |
| :--- | :--- |
| `alias_or_unknown` *(default)* | Classifies any request matching `auto_aliases` or any model name that does not exactly match a configured `provider/model` target. Exact configured `provider/model` targets pass through directly. |
| `always` | Unconditionally classifies and auto-routes **every** request, even when an explicit configured `provider/model` target is provided (useful for enforcing cost governance over IDEs/agents). |
| `alias_only` | Strict mode: classifies **only** requests matching `auto_aliases` (e.g. `auto`, `frugal-router`). Valid configured `provider/model` targets pass through directly; unrecognized model names return an error. |

> [!NOTE]
> Under `alias_or_unknown` and `alias_only`, direct passthrough requires an **exact `provider/model`** match (e.g. `openai/gpt-6.3-astra` or `anthropic/claude-sonnet-5-5`). Bare model names without a provider prefix are never matched directly to avoid ambiguity across providers sharing the same model name.

---

## 2. Pluggable Classifier Pipeline

The classifier pipeline is **fully customizable by the user**. You can define any number of classifiers, order them however you prefer, or combine different decision engine and LLM judge types. Frugal LLM evaluates `dynamic_routing.classifiers` in the exact sequence declared in your configuration file.

### How the Default Configuration Works

To provide a zero-configuration experience out of the box, Frugal LLM's default `config.yaml` orders classifiers by increasing latency and cost—attempting ultra-fast non-autoregressive routing first, then free local inference, followed by low-cost cloud Flash models:

```
Incoming Request ("model": "auto")
         │
         ▼
┌────────────────────────────────────────────────────────┐
│ 1. Non-Autoregressive Decision Engines (~50-150ms)     │
│    - TypeSafe Jev / Kev (`system-one`)                 │
│    - OpenAI Decisions API (`openai-decisions`)         │
│    - Google Gemini Decisions (`gemini-decisions`)      │
│    - Auto-activated by their respective API keys       │
│    - Checks decision confidence against threshold      │
└───────────────────────────┬────────────────────────────┘
                            │ (Inactive, below threshold, or error)
                            ▼
┌────────────────────────────────────────────────────────┐
│ 2. Local LLM Judge ($0.00 Cost)                        │
│    - Local LM Studio, Ollama, vLLM, or llama.cpp       │
│    - Evaluated if FRUGAL_LLM_LOCAL_BASE_URL is set     │
└───────────────────────────┬────────────────────────────┘
                            │ (Inactive, timeout, or error)
                            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Inexpensive Cloud LLM Judges (Ordered by Cost)      │
│    - OpenRouter Free Tier ($0.00)                      │
│    - Google Gemini Flash                               │
│    - OpenAI Luna / Flash                               │
│    - AWS Bedrock Claude Haiku                          │
│    - Azure AI Foundry Flash                            │
│    (Auto-activates whichever API key is exported)      │
└───────────────────────────┬────────────────────────────┘
                            │ (All configured classifiers fail)
                            ▼
┌────────────────────────────────────────────────────────┐
│ 4. Fail-Fast (HTTP 503 / Routing Error)                │
│    - Returns error if all configured classifiers fail  │
└────────────────────────────────────────────────────────┘
```

> [!IMPORTANT]
> **User-Defined Pipelines:** The hierarchy above reflects only the shipped default `config.yaml`. You are free to customize your pipeline in `my_custom_config.yaml`—for instance, using only local Ollama models, putting Gemini Flash first, or running multiple System One engines with different confidence thresholds.

### Pipeline Evaluation Rules

For every classifier in the list:
1. **Activation Check:** If the classifier references an inactive provider (e.g. cloud API key or local base URL not set), Frugal LLM skips it with zero network overhead.
2. **Confidence Check (Decision Engines):** If a decision classifier (`system-one`, `openai-decisions`, or `gemini-decisions`) returns a choice below `confidence_threshold` (0.0 to 1.0), the result is rejected and execution advances to the next classifier.
3. **Failover:** If a classifier times out (`timeout_ms`) or returns an unrecognized response, Frugal LLM logs a warning and tries the next classifier in your configured sequence.
4. **Fail-Fast:** If every classifier in the pipeline fails or is skipped, the proxy immediately returns an HTTP 503 routing error without guessing or masking failures.

---

## 3. Classifier Types

Frugal LLM supports four classifier engine types across non-autoregressive decision APIs and LLM judges:

### 1. `system-one` (TypeSafe `/v1/systemone` Protocol)

- Integrates with `/v1/systemone`-compatible decision models (such as [TypeSafe Jev](https://www.datacamp.com/blog/system-one-models-jev), Liquid AI `d1`, Microsoft Foundry `Microsoft-Decision-1`, Cloudflare `Clef`, Together `Tev1`, [Kev](https://github.com/jaredpalmer/kev), [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B), or local Ollama v0.35+).
- Evaluates candidate models in a single forward pass, returning calibrated selection probabilities with **~50–100ms latency** and `$0` output token cost.
- Uses `confidence_threshold` (e.g. `0.70`). If confidence is below this value, the router safely cascades to subsequent classifiers.

### 2. `openai-decisions` (OpenAI `POST /v1/decisions` Protocol)

- Integrates with OpenAI's native Decisions API (`https://api.openai.com/v1/decisions`, default model `gpt-6-luna`) using `Authorization: Bearer` authentication.
- Sends deterministic `choices` arrays for maximum prompt cache reuse (OpenAI offers free prompt caching and `$0` output tokens on `/v1/decisions`).
- Automatically activates when `FRUGAL_LLM_OPENAI_API_KEY` is exported and respects `confidence_threshold`.

### 3. `gemini-decisions` (Google `POST /v1beta/decisions` Protocol)

- Integrates with Google's Gemini Decisions API (`https://generativelanguage.googleapis.com/v1beta/decisions`, default model `gemini-decision-1`) using `x-goog-api-key` authentication.
- Evaluates candidate criteria in a single forward pass (`$0` output tokens, 262K context window).
- Automatically activates when `FRUGAL_LLM_GEMINI_API_KEY` is exported and respects `confidence_threshold`.

### 4. `llm` (Template-Driven LLM Judges)

- Formats candidate providers and models into a prompt template (`templates/classifier_prompt.tmpl`).
- Sends a lightweight, non-streaming completion request with `temperature: 0.0` and a compact token budget (e.g. `max_tokens: 300`).
- Instructs the judge to respond only with the canonical target string (e.g. `"provider/model"`).

---

## 4. Target Model Matching & Disambiguation

Once a classifier produces a response, Frugal LLM maps the output back to a canonical target `provider/model`:

1. **Exact Match:**
   The output is trimmed of quotes, markdown, and trailing punctuation, converted to lowercase, and looked up in `targetsMap`.
2. **Deterministic Longest-Prefix Partial Match:**
   If exact matching misses (e.g. an LLM judge is chatty and responds with `"Based on the prompt, I recommend openai/gpt-5-mini"`), Frugal LLM scans candidate target keys.
   - Candidate keys are pre-sorted in **descending length order**.
   - This guarantees that specific model variants (such as `openai/gpt-5-mini`) are matched before base model names (such as `openai/gpt-5`), eliminating non-deterministic substring routing collisions regardless of map iteration order.

---

## 5. Universal Multi-Protocol Conversation Segmentation

Different client APIs represent multi-turn conversations and agent interactions using different structures. Frugal LLM normalizes incoming payloads into an internal slice of role-labeled `Segment` structs:

```go
type Tier int

const (
    TierUser Tier = iota  // T0
    TierSystem            // T1
    TierAssistant         // T2
    TierTool              // T3
)

type Segment struct {
    Tier  Tier
    Label string // e.g. "[User]", "[System]", "[Assistant]", "[Tool call: ...]", "[Tool result]"
    Text  string
}
```

### Protocol Mappings

- **Chat Completions (`/v1/chat/completions`):**
  - `system` / `developer` messages $\rightarrow$ Tier 1 (`[System]`)
  - `user` messages $\rightarrow$ Tier 0 (`[User]`)
  - `assistant` messages $\rightarrow$ Tier 2 (`[Assistant]`)
  - Tool calls in assistant messages (`tool_calls`) $\rightarrow$ Tier 3 (`[Tool call: <function_name>]` with arguments)
  - `tool` role messages $\rightarrow$ Tier 3 (`[Tool result]`)

- **Responses API (`/v1/responses`):**
  - Top-level `instructions` $\rightarrow$ Tier 1 (`[System]`)
  - String `input` $\rightarrow$ Tier 0 (`[User]`)
  - Array `input` items:
    - Message items with role `system` or `developer` $\rightarrow$ Tier 1 (`[System]`)
    - Message items with role `user` $\rightarrow$ Tier 0 (`[User]`)
    - Message items with role `assistant` $\rightarrow$ Tier 2 (`[Assistant]`)
    - `function_call`, `custom_tool_call`, `local_shell_call`, `web_search_call` $\rightarrow$ Tier 3 (`[Tool call: <name>]`)
    - `function_call_output` $\rightarrow$ Tier 3 (`[Tool result]`)
    - `reasoning` summary texts $\rightarrow$ Tier 3 (`[Reasoning summary]`)
    - *(Encrypted reasoning items are excluded from classification prompts)*

Segments are joined with a distinct delimiter (`\n---\n`).

---

## 6. Tiered Classification Prompt Trimming

Real-world coding agent conversations and tool histories can easily span tens or hundreds of thousands of characters. Passing these full conversations to a classifier LLM would introduce prohibitive latency and token cost.

Frugal LLM applies a deterministic, parameter-free tiered trimming algorithm (`BuildClassificationPrompt`) to compress any conversation down to `max_prompt_chars` (default 2,000 to 4,000 characters) while preserving the most vital context:

### Hierarchy Tiers

| Tier | Name | Content Included |
| :---: | :--- | :--- |
| **T0** | **User** | User prompts and instructions. Essential for determining prompt intent and domain. |
| **T1** | **System** | Top-level system `instructions` and developer directives. Provides crucial domain context (e.g. coding conventions, specialized frameworks). |
| **T2** | **Assistant** | Prior assistant messages. Helpful for context, but secondary to the current prompt. |
| **T3** | **Tools** | Tool invocations (`function_call`, `local_shell_call`, etc.), tool outputs, and reasoning summaries. Bulkiest tier and first to be trimmed. |

### Trimming Sequence

```
Original Conversation Segments
             │
             ▼
   Fits within max_prompt_chars? ───YES───► Use complete conversation as-is
             │ NO
             ▼
  Drop T3 (Tools) oldest-first   ───FITS──► Return trimmed segments
             │ STILL OVER BUDGET
             ▼
Drop T2 (Assistant) oldest-first ───FITS──► Return trimmed segments
             │ STILL OVER BUDGET
             ▼
  Only T1 (System) and T0 (User) remain
             │
             ▼
Apply Fair-Share Budget Split Formula
             │
             ▼
Trim System Segments (head-trimmed) + User Segments (Initial Goal + Recent)
```

1. **Preserve As-Is:** If all rendered segments fit within `max_prompt_chars`, they are passed without modification.
2. **Drop Tools (T3) Oldest-First:** Tool calls and results are pruned chronologically from oldest to newest. If the prompt drops below `max_prompt_chars` at any point, trimming stops immediately.
3. **Drop Assistant Responses (T2) Oldest-First:** Prior assistant answers are pruned chronologically.
4. **Fair-Share Budget Splitting (T1 System + T0 User):**
   If only System (T1) and User (T0) remain and still exceed the budget, a fair-share formula allocates the available character budget $B'$ (total budget minus segment separators):

   $$S' = \min(S, \max(B'/2, B' - U))$$
   $$U' = \min(U, B' - S')$$

   **Why this matters:**
   - If the system instructions are short ($S < B'/2$), the system prompt is preserved in full, and all remaining characters are gifted to the user prompt.
   - If the system prompt is massive, it is capped at $B'/2$, guaranteeing that large instructions cannot crowd out user prompts.
   - If the user prompt is short, any unused user budget is automatically allocated back to the system instructions.

5. **System Segment Trimming:**
   When system segments must be trimmed to $S'$, they are **head-trimmed** (`… [truncated]`). The beginning of the system instructions—which typically contains primary role definitions and instructions—is retained, while trailing boilerplate is dropped.

6. **User Segment Trimming:**
   - **Single User Message:** Head and tail are preserved with a middle ellipsis marker (`… [truncated] …`), preserving both the problem introduction and the closing request.
   - **Multiple User Messages:** Budget $U'$ is split fairly between the **Initial Goal** (the first user prompt $u_0$) and **Recent Requests** (subsequent user turns). Recent turns are populated **newest-first** to capture the immediate task context.

---

## 7. Session-Sticky Routing (`auto`)

In multi-turn workflows (especially autonomous agents like Codex CLI or Claude Code), re-classifying every turn could switch models back and forth mid-task, degrading conversational coherence and invalidating upstream prompt caches.

To prevent this, Frugal LLM binds classified sessions to the selected `provider/model`:

### Session Key Derivation

A session key is derived deterministically from the request:
1. `prompt_cache_key` in the request body (if provided).
2. `session_id` HTTP header (sent by agent CLIs).
3. Fallback SHA-256 hash computed over `instructions` and the text of the first user message.

### Session Lifecycle

- **Sliding TTL:** Every request received for an active session resets its expiration timer (`dynamic_routing.session_ttl`, default `7200` seconds / 2 hours).
- **LRU Eviction:** If total tracked sessions exceed `dynamic_routing.session_max_entries` (default `10,000`), the least-recently used session is evicted.
- **Fail-Safe Reclassification:** If a session expires or is evicted, the next request runs classification again. If classification fails, an HTTP 503 error is returned without recording a broken session binding.

---

## 8. Configuration Reference

Dynamic routing and custom classifier pipelines are configured in `config.yaml`:

```yaml
dynamic_routing:
  trigger_mode: "alias_or_unknown"       # "alias_or_unknown", "always", or "alias_only"
  auto_aliases:
    - "auto"
    - "frugal-router"
  session_ttl: 7200                      # Sliding session timeout in seconds (default: 2 hours)
  session_max_entries: 10000             # Maximum tracked sessions in LRU store

  # Prioritized classifier pipeline: evaluated in order until one succeeds
  classifiers:
    # Example 1: TypeSafe System One decision engine
    - name: "typesafe-jev"
      type: "system-one"
      base_url: "https://api.typesafe.ai/v1"
      api_key: "${FRUGAL_LLM_TYPESAFE_API_KEY}"
      model: "jev-latest"
      confidence_threshold: 0.70
      timeout_ms: 3000
      max_prompt_chars: 4000

    # Example 2: OpenAI Decisions API
    - name: "openai-decisions"
      type: "openai-decisions"
      base_url: "https://api.openai.com/v1"
      api_key: "${FRUGAL_LLM_OPENAI_API_KEY}"
      model: "gpt-6-luna"
      confidence_threshold: 0.70
      timeout_ms: 3000
      max_prompt_chars: 4000

    # Example 3: Google Gemini Decisions API
    - name: "gemini-decisions"
      type: "gemini-decisions"
      base_url: "https://generativelanguage.googleapis.com/v1beta"
      api_key: "${FRUGAL_LLM_GEMINI_API_KEY}"
      model: "gemini-decision-1"
      confidence_threshold: 0.70
      timeout_ms: 3000
      max_prompt_chars: 4000

    # Example 4: Zero-cost local judge
    - name: "local-classifier"
      type: "llm"
      provider: "local"
      model: "local-model"
      temperature: 0.0
      max_tokens: 300
      timeout_ms: 10000
      max_prompt_chars: 2000
      prompt_template_path: "templates/classifier_prompt.tmpl"

    # Example 3: Cost-efficient cloud LLM judge
    - name: "gemini-classifier"
      type: "llm"
      provider: "gemini"
      model: "gemini-4-hydrogen"
      temperature: 0.0
      max_tokens: 300
      timeout_ms: 5000
      max_prompt_chars: 2000
      prompt_template_path: "templates/classifier_prompt.tmpl"
```
