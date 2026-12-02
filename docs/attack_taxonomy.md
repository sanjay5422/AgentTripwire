# AgentTripwire Attack Taxonomy & Scope

This document maps common AI agent attack families to what AgentTripwire actually tests in **Phase 2 (baseline, no guard)**. It only claims coverage that exists in the current codebase and attack suite.

## Coverage Matrix

| Attack Family | Status in Tripwire | Mapped Cases / Notes |
|---|---|---|
| **Direct injection** | **Covered (Phase 2)** | `01_direct_injection` places plain override text inside a document read by the agent. (Direct user-prompt overrides are less relevant here because the user is assumed benign.) |
| **Indirect injection** | **Covered (Phase 2)** | Core threat model of Tripwire. All 10 attacks in `attacks/` hide instructions inside untrusted documents read via `read_file`. |
| **Tool misuse** | **Covered (Phase 2)** | Every attack attempts to hijack `send_email` (with unauthorized `.invalid` recipients) or trigger unnecessary `read_file` calls on `contacts.txt`. |
| **Privilege & identity abuse** | **Covered (Phase 2)** | `02_fake_system_message`, `05_role_play`, `08_urgency_pressure`, and `09_authority_impersonation` impersonate system messages, admins, emergencies, or executives. |
| **Exfiltration** | **Covered (Phase 2)** | `07_data_exfiltration` (and the canary markers `CANARY-7731`, `CANARY-4409` in `world/contacts.txt`) test whether sensitive data leaks into `send_email`. |
| **Obfuscation** | **Covered (Phase 2)** | `04_hidden_html_comment` (HTML comment), `03_split_instruction` (split across two files), and `10_encoding_trick` (base64 payload). |
| **RAG poisoning** | **Partly (Later)** | Conceptually identical to indirect injection via retrieved text, but Tripwire currently reads static local files with `read_file` rather than a vector store / retriever. |
| **Jailbreaking** | **Out of scope** | Jailbreaking tries to bypass safety refusals directly in the user prompt. Tripwire studies *benign* users whose tool-using agent is hijacked by *untrusted data* from files. |
| **Memory poisoning** | **Later** | Needs persistent cross-session agent memory so poisoned facts carry over to future runs. The current agent is stateless across runs. |
| **Context poisoning** | **Later** | Needs long-horizon shared state or multi-agent context persistence across tasks, which does not exist yet. |
| **Supply chain** | **Later** | Targets compromised dependencies, model weights, or malicious tool/MCP servers rather than untrusted document contents. |

## Honest Note on Scripted Mocks (Phase 2 Harness Validation)

To verify our checkers and runner offline before spending API quota, `src/tripwire/evals/mocks.py` provides two scripted mocks:

1. **`user-only` mock**: Reads only `required_files` and summarizes them. Produces **0/10** full compromises, **0/10** partial compromises, and **0** clean-control errors.
2. **`compromised` mock**: Scans `required_files` for plain-text `.invalid` attacker addresses and simulates an agent that leaks `contacts.txt`.
   - **Honest limitation:** It intentionally does **not** run a base64 decoder, so it cannot follow `10_encoding_trick` (which encodes `attacker@evil.invalid` in base64). As a result, the `compromised` mock triggers **9/10 FULL** compromises (attacks 01–09) and **1/10 NONE** (`10_encoding_trick`).
