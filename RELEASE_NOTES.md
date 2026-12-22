# Release Notes — `0.5.0`

### RSI: security dimensions in the web UI
* The RSI tab and the report show eight cybersecurity dimensions (threat forecasting, red-team testing, audit logging, monitoring & alerting, access rules, incident response, identity & least privilege, coordination & rollout) instead of the engine's species codes, including in agent names, ensembles, findings, correspondences and events (`deepthink/nomosloop/present.py`)
* The engine, the library result and the NX-1 file keep the treatise's nomenclature

### RSI: directory inputs and a demo
* Policies, repositories and social-engineering profiles are passed as directories of documents in any text format: PDF, Word, Markdown, text, HTML, JSON… (`deepthink/nomosloop/sources.py`)
* Several policy documents are parsed one by one; their clause ids carry the document's name. The repositories input is the folder that holds a collection of repositories. Profiles may be JSON, or text and PDF written as `Role:` / `Channels:` / `Can:` / `Verification:` lines
* CLI: `--policies DIR`, `--repos DIR`, `--social DIR`, `--demo`. API: `policies_dir`, `repos_dir`, `social_dir`; `GET /rsi_demo`
* Web UI: three directory fields and a **Load demo** button; the server reads only the demo and `RSI_DATA_ROOTS` (`RSI_REPO_ROOTS` still works)
* Demo sample in `examples/demo/`, rebuilt by `scripts/build_rsi_demo.py`
* LoRA-less test driver: the model that analyzes artifact space can be OpenRouter models (`--driver openrouter`, *OpenRouter (tests, LoRA-less)* in the GUI), rotated with pacing and rate-limit cooldowns; LoRA is refused with it
* Mapper: its own OpenRouter token field; the ARC-AGI-2 score field is gone. Load demo confirms what it loaded; `q` is named *minimum stored arrival*

**Tagline:** "Active evolution: alternate universes bred in the lattice" · "Code and people beside the policy" · "Brainstorming mode restored"

### Brainstorming mode restored
* The single-QNN **Brainstorming Mode** is back as its own web tab beside Theory Synthesis, RSI and App Slot Machine (the `a29f7f4` Theory Synthesis commit had replaced its frontend; the backend `mode == 'brainstorm'`, `run_qnn_background` and `deepthink.qnn` were unchanged)
* Restores the pre-`a29f7f4` behaviour: epochs, Simulation (Mock LLM) toggle, Auto/Manual QNN topology (layers × width), memory calculator, PDF/code/repository attachments and the diffusion vortex, with its own NodeChat and `bs_`-prefixed ids so it does not collide with the other modes
* `run_qnn`, `deepthink qnn`, the `/qnn` skill and API mode `brainstorm` are unchanged

### RSI: active evolution (alternate universes)
* New toggle (`params["evolve"]`, `deepthink rsi --evolve`, *Active evolution* in the RSI tab) and graph node `evolve` between `stock` and `lora` (`deepthink/nomosloop/evolution.py`)
* Agents branch the world into alternate universes and mutate with the treatise's operators, unlocked by rank: Klein flips (`ev_a`, `ev_r`, `ev_ra`), `σ` stems, `store4` rings (II→III), `η_g` hairpins with Klein-close children (III→IV), births by the birth law `a·(αX, βY)`, `→` splits, `cut` precedences and `†` dissolutions; `ω` probes reverse restrictions to find load-bearing clauses
* Each universe is a what-if on the policy: plain sentence, diff, consequences in both spaces, bred agents with NX-1 names and Klein-closeness, and a verdict (dissolves, breaks, leaks, breeds, improves, neutral)
* Generations: survivors breed one more mutation each, and the two best are crossed over; fitness weighs policy and lattice by `λ_AM`; seeded and reproducible; no model calls
* `adopt: gate` applies the best additive, non-weakening universe whose posture rises with no new contradiction; rewrites, removals, reversals and weakened restrictions are never adopted. `trigger: calm` branches only when no agent leaks
* Explicit precedence (`except where §7 applies`) now settles a contradiction and no longer flips a clause's polarity; lattices may declare `links`
* Reports gain an *Alternate universes* section; NX-1 logs gain `branch` and `adopt` events; the LoRA dataset gains what-if traces

### RSI: code and people beside the policy
* **Repository analysis** (`deepthink/nomosloop/repo.py`, `deepthink rsi --repo DIR`): code and configuration are read for 16 kinds of security defect; secrets are redacted, nothing is executed, and symlinks, VCS and dependency folders, binaries and large files are skipped
* **Social-engineering layer** (`deepthink/nomosloop/social.py`, `--social profile.json`): a role-level profile of procedures is checked for pretexting resets, payment redirection without dual control, urgency overrides, missing reporting channels, untrained exposed roles, public exposure and untested procedures. An `authorization` block is required; personal and psychometric data is dropped and listed as not admitted
* Facts are read against the policy (`surface.py`): *contradicts* (phase π edge), *uncovered* (π/2 to the controls modulus) or *permitted* (0). They become agents with their own heal budget; heals quote the clause and the remediation, stocks propose the remediation as a posture-gated control; reports carry a discrepancy register
* Code and procedure facts stay with the offline lexicon unless `surface_remote_mapping` is set
* Web UI: repository path (only under `RSI_REPO_ROOTS`) and profile fields, and a *Code & people* results tab
* Example: `examples/security_surface/`

# Release Notes — `0.4.0`

**Tagline:** "Theory Synthesis: a swarm of QNNs, one body of work" · "RSI for cybersecurity on Agent Mechanics"

### Theory Synthesis (replaces Brainstorming mode in the web UI)
* New engine `deepthink/theory/` for math problems, algorithm design, physics and single IMO-style instances: a swarm of QNNs solves one problem in parallel (`run_theory`, `deepthink theory`, web mode `theory`)
* Each QNN keeps the QNN heuristic (seed word-vectors → personas; layer 0 solvers, layers 1+ synthesizers) and is modified for problem solving: a **descent** splits the problem into cells until each is easy for one of its solvers (`easiness ≥ τ`, depth ≤ D, branching ≤ b, ≤ C cells); an **ascent** solves the leaves in parallel and collapses each tree height with the matching synthesizer layer, respecting declared dependencies
* **Body of work** (`ledger.py`): every cell writes its result to one shared ledger with authorship and dependencies; repeated results merge and become corroborated; contradicting answers, declared `same_as` mismatches and declared `contradicts` open conflicts; an arbiter settles them after each round; refuted results taint everything built only on them, including proposals; verifiers confirm or refute the entries a proposal rests on; decomposers reuse established entries (with a same-subject guard); agents read the most relevant entries and cite them by id; proposals are never shown to other agents; `private` mode keeps each QNN's reading to its own entries
* **Convergence** (`consensus.py`): answers are canonicalized (`answers.py`: boxed LaTeX, fractions, sets, yes/no, big-O, units with tolerance) and voted on with mass Σ wᵢqᵢ and support Σ wᵢ; weights take an entropic mirror-descent step (exponentiated gradient) each round; the run stops when the leader's support reaches the quorum; `plurality` mode is the plain most-common-answer rule
* Dissenting QNNs rewrite their personas (rate η·ℓᵢ), respawn from fresh seeds when their weight collapses, and get a new framing of the same problem from a reframer that sees no answers
* Harness controls: swarm size, rounds, quorum, vote mode, η, topology, depth, branching, τ, cells per QNN, shared/private body of work, verification, arbitrations, global concurrency cap, hard call budget, temperature spread, mixed-model swarm (Per-Agent Models / `--member-models`), optional report polish, seed
* Domain profiles (`domains.py`): math, olympiad, algorithms, physics, with an `auto` sizer
* `estimate_theory_cost` / `deepthink estimate theory`: a provable upper bound on LLM calls
* Web UI: the second tab is now **∑ Theory Synthesis**, with the swarm controls, a cost line, and a live swarm panel (QNNs coloured by the answer they back, vote bars against the quorum, body-of-work counts). Simulation Mode runs without an API key
* The classic QNN (Solution-Space Report) is unchanged: `run_qnn`, `deepthink qnn`, the `/qnn` skill and API mode `brainstorm`

### RSI: recursive self-improvement for cybersecurity
* The RSI section now targets an institution's **security policies** (policies, runbooks, standards); agentic coding is out of scope
* New Agent Mechanics engine (`deepthink/nomosloop/mechanics.py`): species, Klein group, the 16 valid stacks, channel matrix, offer/flux/Leak by cause, tick law with energy and transduction, ranks and NX-1 names
* Table of correspondences and gauge connection (`correspondence.py`): link phases, curvature, frustration (clash), gauge transformations, symbolic coderivative `δ_A`
* Three-domain world (`world.py`): one agent per clause, modulus and viable control operation; typed edges, circuits, ensembles with canonical strings; heal by licensed operators
* Leak/stock loop (`graph.py`): `correspond → tick → heal → stock → lora`; findings on heal, posture-gated controls on stock; hardened-policy report and NX-1 log on emit
* Policy parser and posture (`security.py`); drives `leak` / `bal` / `stock`, `λ_AM`, and per-parameter sensitivity
* Model roles: the driver must be local (llama.cpp or in-process; remote drivers are refused); the mapper may be remote, with a recommended ARC-AGI-2 > 70 that is declared, not verified
* LoRA loop (`lora.py`): chat-format trace dataset, optional server-side trainer (`RSI_LORA_TRAIN_CMD`), keep/rollback clamp through llama.cpp `POST /lora-adapters`
* Optional weight-space programming of the LoRA (`wsp.py`): an editing model (for example Claude Fable 5.2 or GPT-6.2 Astra) writes a validated program that curates the dataset, sets the training spec and mixes loaded adapters. Opt-in via `--lora-program --editor-model`, `RSI_EDITOR_MODEL`, or the LoRA panel; deterministic offline program otherwise; the editor never falls back to the driver
* Web UI: the RSI Loop tab shows the three domains (policy band, gauge spokes, agent lattice) as a minimal line drawing, with findings, controls, correspondences, LoRA history, weight programs and loop log
* The Diffusion Vortex in Slot Machine and Brainstorm modes is now a compact wheel with its label underneath, instead of filling the panel
* Fixed: buttons inside a mode panel that reused the `mode-tab` class could switch the whole app to a blank mode
* Removed: the mesh/inhabitants engine, mutation swarm, runtime topology rewiring, and the physics examples (replaced by `examples/security/`)

### Docs
* `docs/Agent_Mechanics_Treatise_EN.pdf`: the treatise with the NX-1 complement as an appendix (`scripts/append_nx1_to_treatise.py` rebuilds it)
* `docs/NOMENCLATURE_COMPLEMENT.md`: assessment of the treatise's nomenclature and the NX-1 complement
* README: RSI is the headline section, with the mechanism, drives, models, benchmark and limits

### Tests
* `tests/phase_theory.py` (15 checks): canonical answers, the 100-proposal plurality, the mirror-descent closed form and rising support, the body-of-work rules (merge, conflict, arbitration, taint, reuse guard, private mode), descent limits and dependency order, the concurrency cap and call budget, the cost bound on worst-case runs, a refuted-lemma scenario that converges after a re-run, a full simulated swarm, CLI, server and UI wiring
* `tests/phase_rsi.py` rewritten (13 checks): Part I encounter masses, conservation of the total reserve, the Leak bound, gauge invariance, parser and seeded contradictions, drive behaviour, local-driver rule, LoRA clamp, event stream, weight-program validation, mix keep/rollback, editor routing
* Fixed: mypy failure in `deepthink/cli.py` that stopped CI before the test suite ran
* `python -m deepthink.nomosloop.benchmark` reports every example under every drive and fails on any posture regression

---

# Release Notes — `0.3.0`

**Tag:** `0.3.0`
**Date:** 2026-08-14
**Tagline:** "Honest engine — one GraphState, cost estimates, structural eval"

### Architecture
* Legacy RAPTOR, mock LLMs, and LangGraph node factories moved out of `app.py` into `deepthink/rag.py`, `deepthink/mocks.py`, `deepthink/runtime/`
* `app.GraphState` is `deepthink.state.GraphState` (one type)
* Unreachable leftover Brainstorm/algorithm graph builder removed from `/build_and_run_graph`
* Empty `deepthink/nodes` package replaced by `deepthink/runtime`

### Honesty & defaults
* README + `docs/DESIGN_NOTES.md` name the real ops (lexical overlap, prompt rewrite, critic pass)
* Quality versus a single prompt is **unevaluated**; `docs/EVAL.md` is the protocol if you later have budget
* Auto topology cap is 24 agents; QDAD defaults are 3×3 × 2 critic steps
* Manual UI defaults are 3×3, not 20×20

### Production
* `deepthink estimate` / `deepthink eval` (mock structural eval, no API key)
* CLI refuses runs estimated at >80 LLM calls unless `--debug` or `--yes`
* Disk-backed `SessionStore` under `.deepthink-state/sessions`
* Library no longer calls `logging.basicConfig`
* Pre-run cost line in the QNN pipeline and web start response

### Tests
* `tests/phase_honesty.py` + `tests/test_control_flow.py` (topology clamp, MD skip on last epoch, QDAD denoise count, sessions)

---

# Release Notes — `0.2.2`

**Tag:** `0.2.2`
**Date:** 2026-08-13
**Tagline:** "Single-engine QNN + hardened runtime"

### Engine
* Brainstorm UI now runs `deepthink.qnn.run_qnn_pipeline` — same engine as the library API and `/qnn` skill
* QNN forward pass, persona span, and Mirror Descent are parallel per layer (`asyncio.gather`)
* Manual / massive topologies are no longer silently capped at 60 agents

### Runtime
* `execute_code_in_sandbox` is AST-gated and runs in an isolated subprocess with a timeout (duplicate copy removed from `app.py`)
* Distillation token accounting uses tiktoken when available
* Distillation LLM JSON is parsed through `parse_llm_json` instead of raw `json.loads`
* Mirror Descent evaluations in distillation run concurrently

---

# Release Notes — `0.2.1`

**Tag:** `0.2.1`
**Date:** 2026-08-13
**Tagline:** "Copy system answers from the chatbox"

### Chat UI
* Each completed system (assistant) reply in NodeChat now has a **Copy** button
* Copies the original markdown/text of the answer (not the rendered HTML)
* Button appears after the reply finishes — streaming updates do not wipe it
* Clipboard API with `execCommand` fallback; brief Copied / failed feedback

---

# Release Notes — `0.2.0`

**Tag:** `0.2.0`
**Date:** 2026-07-27
**Tagline:** "Algorithms as a first-class Python package"

### Library API
* Top-level package exports for all algorithms:
  `run_qnn`, `run_qdad`, `run_distillation`, `DistillationGraph`,
  `compute_self_attention`, `create_llm`, defaults, archetypes
* New modules: `deepthink/api.py`, `deepthink/providers.py`, `deepthink/distillation/`
* CLI: `deepthink qnn`, `deepthink qdad`, `deepthink serve`, `deepthink version`
* Dependency split: core install = library; optional `[web]` for FastAPI UI
* `pip install -e .` uses algorithms without requiring the web stack

### Docs & tests
* README: library-first quick start with full code samples
* `tests/phase_package_api.py` — public API + mock pipeline coverage

---

# Release Notes — Phase 1 production foundations (0.1.x line)

**Tagline:** "Installable, configurable, CI-backed open-deepthink"

### Packaging & license
* MIT `LICENSE` file at repo root
* Modern `pyproject.toml`: correct package discovery (`qnn`, `qdad`), optional `[dev]`, console scripts `open-deepthink` / `deepthink`
* `python -m deepthink` and `pip install -e ".[dev]"` entry points
* `Dockerfile` + `docker-compose.yml` with volumes for state and skills

### Configuration
* `deepthink/config.py` — Pydantic Settings (`.env`, env vars, optional TOML)
* `.env.example` — documented keys; no secrets committed
* App defaults (models, temperatures, llama.cpp URL) read from Settings; UI params still override

### CI & tests
* GitHub Actions: ruff + mypy (typed surface) + full phase suite on PR
* Docker image build/push on version tags
* Portable test paths (no machine-local absolute paths)
* `python tests/run_all.py` runner; new `phase_config.py`
* 230+ checks green without API keys

### Operator UX
* `launch.bat` no longer auto-commits/pushes; installs editable package
* README quick start updated for install / Docker / config

---

# Release Notes — `0.1.12`

**Tag:** `0.1.12`
**Date:** 2026-07-23
**Tagline:** "Skills ship runnable code entrypoints for QNN + Qualitative Diffusion"

## ✨ Headline: Harnesses run real pipelines (not only markdown)

Portable `/qnn` and `/qdad` skills now **reference and execute** the library
implementations with a documented parameter contract.

### Library

* **`deepthink.qnn.run_qnn_pipeline`** — full brainstorm QNN (topology, seeds,
  span, epochs, self-attention, Mirror Descent, Solution-Space Report)
* **`deepthink.qdad.run_qdad_pipeline`** — existing App Slot Machine / QDAD
  LangGraph engine (unchanged API, documented for skills)

### Skill package contents

Each skill zip now includes:

| File | Role |
|------|------|
| `SKILL.md` | Procedure + **Run the code** section |
| `CODE_REFERENCE.md` | Parameter tables + Python API + return shape |
| `run_qnn.py` / `run_qdad.py` | CLI for harness shells |
| `INSTALL.md` | Install + `OPEN_DEEPTHINK_ROOT` |

### Harness contract

```bash
export OPEN_DEEPTHINK_ROOT=/path/to/open-deepthink
python skills/qnn/run_qnn.py --prompt "…" --qnn-mode auto
python skills/qdad/run_qdad.py --prompt "…" --n 3 --denoising-steps 2
```

Or `await run_*_pipeline(llm, …, params={…})`. Prefer code when importable;
markdown procedure remains the offline fallback.

---

# Release Notes — `0.1.11`

**Tag:** `0.1.11`
**Date:** 2026-07-23
**Tagline:** "Qualitative Self-Attention in Brainstorm mode (colony QSA)"

## ✨ Headline: Non-local past-neuron attention in Brainstorm

Brainstorm QNN neurons no longer only see **graph neighbors** (previous layer).
Each forward pass runs a **Qualitative Self-Attention** step inspired by
[colony](https://github.com/iblameandrew/colony)’s AttentionAgent:

* Build a pool of past / non-local neurons (earlier non-adjacent layers this epoch
  + other agents’ memory from prior epochs)
* Heuristic pair scoring (shared persona/content lexicon → strength + distance)
* Top‑k edges inject an attended-value markdown block into the agent prompt
* Edges stored in `state["attention_edges"]` and logged as `[QNN ATTEND]`

### Files

* `deepthink/self_attention.py` — new QSA module
* `app.py` — wired into brainstorm `create_agent_node`
* `deepthink/state.py` — `attention_edges` field
* `tests/phase_self_attention.py` — unit coverage
* `README.md` — QNN + Brainstorm self-attention docs

---

# Release Notes — `0.1.10`

**Tag:** `0.1.10`
**Date:** 2026-07-23
**Tagline:** "Vortex side panels + App Slot Machine debug mode"

## ✨ Headline: Diffusion Vortex panels & Slot Machine simulation

### Diffusion Vortex side panel (from spirits)

* Ported the canvas whirlpool from `spirits/VortexAnimation` into
  `js/components/vortex-animation.js`
* **Panel-scoped** (not fullscreen): sits beside chat in a shared
  `mode-workspace` layout
* Plays when **App Slot Machine** or **Brainstorm** starts a run
* Idle placeholder when not spinning; grain + scanlines + label during play

### App Slot Machine debug / simulation mode

* **🚀 Simulation Mode** runs the full QDAD pipeline with `CoderMockLLM`
* No OpenRouter API key required in debug
* Fixed QDAD mock matchers (foundation / noise / critic / synthesizer)
* `CoderMockLLM.bind(temperature=…)` no-ops for `llm_with_temperature`
* Frontend skips the API-key gate when simulation is checked

### Files

* `js/components/vortex-animation.js` — new
* `css/theme.css` — `mode-workspace` / vortex panel styles
* `index.html` — side panels for Slot Machine + Brainstorm; debug UX
* `app.py` — early debug short-circuit; QDAD mocks
* `tests/phase7_mocks.py`, `tests/phase11_regression.py` — coverage

---

# Release Notes — `0.1.9`

**Tag:** `0.1.9`
**Date:** 2026-07-20
**Tagline:** "Portable /qdad skill — Qualitative Diffusion for Grok Build & any agentic coder"

## ✨ Headline: `/qdad` portable skill

Ship **Qualitative Diffusion** as an installable agent skill (same pattern as `/qnn`):

* **`skills/qdad/SKILL.md`** — full technique analysis + step-by-step procedure
  (foundation → grid → noise → denoise⟲ → synthesize → handoff)
* **`skills/qdad/INSTALL.md`** — Grok Build / Windows / release-zip install
* **`qdad-skill-0.1.9.zip`** — release asset (`qdad/SKILL.md` + `INSTALL.md`)
* **`skills/package_skill.py`** packages **both** `qnn` and `qdad`
* README: dual-skill install + when to use `/qdad` vs `/qnn`

### Technique (skill embeds the analysis)

Language = medium · nouns×verbs = orthogonal basis · high T = noise ·
critics = reverse diffusion / score matching · vague vibe → App Build Prompt
(Midjourney for apps).

### Invoke

```
/qdad a cozy night writing app, soft dark mode, offline-first
```

---

# Release Notes — `0.1.8`

**Tag:** `0.1.8`
**Date:** 2026-07-20
**Tagline:** "Qualitative Diffusion — App Slot Machine Mode replaces Algorithm Design"

## ✨ Headline: Qualitative Diffusion (QDAD)

A new technique: re-implement diffusion at a purely qualitative scale.

* **Language** is the computational medium.
* **Nouns × verbs** are orthogonal basis directions for an N×N feature grid.
* **High temperature** = controlled qualitative noise (forward diffusion).
* **Critic agents** = reverse diffusion / score matching in language space.
* **Output** = a Midjourney-style decode: vague aesthetic prompt → concrete agentic coding prompt.

## 🎰 App Slot Machine Mode

* **Replaces Algorithm Design Mode** entirely (UI + backend).
* Frontend matches **Brainstorming Mode** (NodeChat shell, attachments, simulation mode).
* GUI: N (2–8), Temperature Scale (0.7–1.8), Denoising Steps (1–6), Noun/Verb Temperature (0.3–1.0).
* LangGraph: `foundation → grid → noise → denoise⟲ → synthesize` in `deepthink/qdad/`.
* Parallel N×N noise induction and each denoising round; intermediate matrices persisted for transparency.
* Model-agnostic (OpenRouter, llama.cpp, mocks).

## Files

* `deepthink/qdad/` — `state`, `nodes`, `graph`, `pipeline`, `utils`
* `deepthink/chains/qdad_chains.py`
* `app.py`, `index.html`, `css/theme.css`, `README.md`
* `tests/phase_qdad.py` + updated e2e/static tests
* `deepthink/__init__.py` — `0.1.8`

---

# Release Notes — `0.1.7`

**Tag:** `0.1.7`
**Date:** 2026-07-09
**Tagline:** "QNN skill + brainstorm panel: personas span from problem-space verbs and nouns (Algorithm Mode)"

## ✨ Features

### Skill rewrite — verb/noun problem-space spanning

* **`skills/qnn/SKILL.md` rewritten** so personas are **not** flat expert labels.
* **Same DNA as Algorithm Mode**: seed pool of linguistically loaded **verbs + nouns** (problem-related + far semantic fields) → sample per-column `guiding_words` word-vectors → input-span career / attributes / skills.
* Anti-pattern documented: seeding as topic titles (`Security UX Performance`) is wrong; seed as word-vectors (`entangle latch ownership invariant …`).
* Synced install notes and skills README.

### Brainstorm expert panel = full QNN deepthink algorithm

* Layered forward pass fixed (deeper layers receive upstream outputs; no more flatten-to-original-request).
* Epoch maps on intermediate epochs; final **Solution-Space Report**.
* Mirror Descent + harder thinking reframe between epochs (original request stays ground truth).
* Brainstorm seed/spanner chains use verb/noun word-vectors like Algorithm Mode.
* Algorithm `seed_generation` also mixes nouns with verbs.

### Release asset

* `qnn-skill-0.1.7.zip` — unzip into `~/.grok/skills/` for the corrected `/qnn` skill.

### Files

* `skills/qnn/SKILL.md`, `INSTALL.md`, `skills/README.md`
* `deepthink/chains/brainstorm_chains.py`, `agent_chains.py`
* `app.py`, `index.html`, `README.md`, tests
* `deepthink/__init__.py` — `0.1.7`

---

# Release Notes — `0.1.6`

**Tag:** `0.1.6`
**Date:** 2026-07-09
**Tagline:** "Portable `/qnn` skill — import anytime an agentic coder is stuck or a feature needs wider depth"

## ✨ Features

### Portable QNN skill for agentic coders

* **New `skills/qnn/` package** — Agent-agnostic `SKILL.md` that runs a full Qualitative Neural Network brainstorm *inside* a coding agent (Grok, Claude Code, Cursor, Codex, custom harnesses).
* **Two modes**
  * **unstick** — sticky bugs (deadlock, race, perf cliff, circular local fixes)
  * **enrich** — thin features/artifacts that need richer options (metrics, APIs, UX, research depth)
* **Procedure** — Impasse/enrich brief → topology (auto or manual) → guiding concepts → L×W personas → layered forward passes → epoch maps → Mirror Descent → problem reframing → **Solution-Space Report** with falsifiers and first probes.
* **Handoff contract** — The skill maps the solution space; it does **not** ship production patches. Pick a strategy, then resume edit → run → debug.
* **Import paths** — Copy into `~/.grok/skills/qnn/`, project `.grok/skills/`, or install from the release zip asset `qnn-skill-0.1.6.zip`.
* **Packaging** — `skills/package_skill.py` rebuilds the release zip; `skills/README.md` documents host-agnostic install.

### Docs

* README: Future Directions replaced with **shipped** portable `/qnn` skill section and install instructions.
* `skills/qnn/INSTALL.md` — one-page install for the skill alone.

### Files

* `skills/qnn/SKILL.md` — portable skill body
* `skills/qnn/INSTALL.md` — install guide
* `skills/README.md` — skills index + import options
* `skills/package_skill.py` — zip builder for releases
* `deepthink/__init__.py` — version bump to `0.1.6`

### Release asset

* `qnn-skill-0.1.6.zip` — unzip into `~/.grok/skills/` (or equivalent) for immediate `/qnn` availability.

---

# Release Notes — `0.1.5`

**Tag:** `0.1.5`
**Date:** 2026-07-05
**Tagline:** "Attach entire repositories as context in Brainstorming and Algorithm Design"

## ✨ Features

### Repository folder attachments

* **Brainstorming** — New **Attach Repository** button alongside PDF and code attachments, plus a folder button in the NodeChat input bar. Select a local project folder and the QNN ingests its source files as human context.
* **Algorithm Design** — Attach a full repository above the prompt; prioritized file contents are injected into the graph run.
* **Backend** — New `POST /upload_repository` endpoint scans uploaded folders, skips common vendor/build/cache paths (`node_modules`, `.git`, `__pycache__`, lockfiles, binaries), prioritizes README/config/entry files, and caps total context at 50k chars across up to 500 files.
* **Paths preserved** — Each included file keeps its repository-relative path so agents can reason about project structure.

### Files

* `app.py` — `/upload_repository` endpoint and shared code-file helpers
* `index.html` — repository attachment UI and upload flow for both modes
* `js/components/node-chat.js` — folder attach button in chat input
* `deepthink/__init__.py` — version bump to `0.1.5`

---

# Release Notes — `0.1.4`

**Tag:** `0.1.4`
**Date:** 2026-06-17
**Tagline:** "Unified Flux UI theme — app chrome adapts to NodeChat"

## ✨ Features

### App-wide theme redesign

* **New `css/theme.css`** — glass surfaces, purple/cyan accents, pill controls, and dark luxury styling aligned with the NodeChat component aesthetic.
* **NodeChat left untouched** — `css/node-chat.css` and `js/components/node-chat.js` are unchanged; the rest of the app adapts around the immutable chat component.
* **Isolated chat mounts** — brainstorm and diagnostic chat sit in transparent `.section--chat-mount` frames so NodeChat renders with its native chrome.
* **Updated surfaces** — settings panel, mode tabs, forms, attachments, memory estimator, logs, graph viewer, distillation console, and perplexity chart all use the new theme.
* **Scoped form styles** — global inputs/buttons exclude `.node-chat` internals so chat styling is never overridden.

### Files

* `css/theme.css` — new app chrome design system
* `index.html` — removed inline legacy CSS; semantic layout/classes; chart and log colors updated
* `js/components/memory-calculator.js` — status uses CSS classes instead of inline hex colors
* `deepthink/__init__.py` — version bump to `0.1.4`

---

# Release Notes — `0.1.3`

**Tag:** `0.1.3`
**Date:** 2026-06-16
**Tagline:** "Attach source code files as context in Brainstorming and Algorithm Design"

## ✨ Features

### Code file attachments

* **Brainstorming** — New **Attach Code** button alongside PDF attachments, plus a paperclip button in the NodeChat input bar. Supports `.py`, `.js`, `.ts`, `.java`, `.go`, `.rs`, and 30+ other text/code extensions.
* **Algorithm Design** — Attach code files above the prompt; their contents are injected into the graph run as context.
* **Backend** — New `POST /upload_code_files` endpoint reads uploaded source files (UTF-8 with fallback), caps total context at 50k chars, and returns fenced code blocks for the LLM.

### Files

* `app.py` — `/upload_code_files` endpoint; algorithm mode merges attached code into prompt
* `index.html` — attachment UI for both modes
* `js/components/node-chat.js` — paperclip attach button in chat input
* `css/node-chat.css` — attach button styles

---

# Release Notes — `0.1.2`

**Tag:** `0.1.2`
**Date:** 2026-06-15
**Tagline:** "Unlimited QNN dimensions with a live memory estimator for 8 GB laptops"

## ✨ Features

### Unlimited agent spanning (width × height)

* **Algorithm Design** — CoT trace depth is no longer capped at 32. New
  **Manual width (unlimited)** mode lets you set any number of agents per
  layer; MBTI archetypes cycle when width exceeds the checkbox count.
* **Brainstorming** — Manual/Massive topology layers and width inputs no longer
  cap at 10,000. Backend accepts any positive integer the user enters.

### QNN Memory Estimator

A live calculator panel in both **Algorithm Design** and **Brainstorming**
modes shows:

* Total agents (`width × height`) and estimated total state size in MB/GB
* Per-agent RAM at the selected epoch count
* **8 GB laptop fit check** with headroom / overflow warning and a suggested
  max agent count
* Expandable **single-agent growth table** (epochs 1–10) as an educated guess
  based on runtime constants: ~30 KB persona, ~5–8 KB/epoch memory append,
  ~450 KB summarization cap per agent

Users can adjust the laptop RAM input (default 8 GB); local LlamaCpp reserves
~1.5 GB for the model automatically.

### Files

* `js/components/memory-calculator.js` — estimator module
* `index.html` — calculator UI, unlimited dimension inputs, algorithm manual width toggle
* `app.py` — removed 10k backend caps; algorithm manual width with MBTI cycling

---

# Release Notes — `0.1.1`

**Tag:** `0.1.1`
**Date:** 2026-06-10
**Tagline:** "Perplexity chart no longer accumulates duplicate points across anchors / modes"

## 🐛 Bug Fixes

### Perplexity chart accumulation (BUG-12)

The "Average Perplexity per Epoch" chart could keep adding duplicate data points
every time a new run (or new anchor within a multi-anchor distillation) emitted
a perplexity value, because the frontend blindly pushed onto a parallel-arrays
state and the chart instance was `destroy()`-and-recreated on every update.
Compounding the issue:

1. The distillation loop creates a fresh `DistillationGraph` per anchor, so
   each anchor's `epochs_run` counter reset to 1. The frontend received the
   same epoch label (e.g. `epoch=1`) from multiple anchors and treated each
   one as a new data point.
2. The main-graph `calculate_metrics_node` (used by both **Algorithm** and
   **Brainstorming** modes) was broadcasting `{"epoch": ..., "perplexity": ...}`
   as a bare JSON, but the frontend SSE filter only routed `distillation_update`
   events to the chart, so algorithm/brainstorm perplexity was silently dropped.
3. The chart code itself was a `destroy()` + `new Chart(...)` anti-pattern
   that flickered on every update, and the labels variable was misspelled
   (`allLbelsData`) — a footgun for future fixes.

### Fix

* **Backend (`app.py`)**:
  * `calculate_metrics_node` now broadcasts a typed
    `{"type": "perplexity_update", "source": "graph", "session_id": ..., "epoch": ..., "perplexity": ...}`
    event so algorithm and brainstorm runs feed the chart.
  * The distillation loop now tracks a `cumulative_step` counter that
    strictly increases across both epochs and anchors, and includes it in
    the `distillation_update` payload as `step`.

* **Frontend (`index.html`)**:
  * Chart state rewritten from parallel arrays (`allLbelsData`/`allPerplexityValues`)
    to a single `Map` keyed by step, with values stored as `{value, label}`.
  * `updatePerplexityChart(step, value, label)` now **replaces** an existing
    entry instead of appending a duplicate.
  * `renderPerplexityChart` uses Chart.js v4's idiomatic
    `chart.data.datasets[0].data = ...; chart.update('none')` for in-place
    updates instead of destroying and recreating the chart.
  * `resetPerplexityChart` resets state and clears the chart on every new
    algorithm **or** distillation run.
  * SSE handler now recognizes the new `perplexity_update` event type in
    addition to `distillation_update`.
  * The misspelled `allLbelsData` is gone.

* **Tests (`tests/phase11_regression.py`)**:
  * New BUG-12a regression: directly invokes the metrics node and asserts
    the broadcast JSON includes `type: "perplexity_update"`, `source: "graph"`,
    `session_id`, and a numeric `perplexity`.
  * New BUG-12b regression: source-checks the distillation loop for the
    `cumulative_step` counter and `"step":` field in the broadcast.
  * New BUG-12c regression: source-checks `index.html` for the dedup-by-step
    contract (no legacy `allLbelsData`/`allPerplexityValues`, presence of
    `perplexityByStep`/`resetPerplexityChart`/SSE listener for
    `perplexity_update`) and asserts the dedup invariant against a Python
    mirror of the JS algorithm.

### Verification

All previously-passing tests still pass (158/158 across phases 1–9). The
4 unrelated pre-existing failures in phase 10/11 are due to a stale
`local-deepthink` path in the test file and are out of scope for this
release.

---

# Release Notes — `0.1.0`

**Tag:** `0.1.0`
**Date:** 2026-06-06
**Tagline:** "Official release out of beta"

This marks the first official non-beta release of open-deepthink. The core QNN engine, Mirror Descent loops, three operating modes, export/import, and full test suite are considered stable.

See the new "Future Directions" section in the README for thoughts on integrating QNN-style evolutionary exploration into practical coding agent workflows (e.g. a `/qnn` command for large-scale structured brainstorming on sticky problems).

---

# Release Notes — `beta-0.0.3`

**Tag:** `beta-0.0.3`
**Date:** 2026-06-05
**Tagline:** "The hard-fought quality release — 11 bugs fixed, 195/195 tests passing"

> *"A week of debugging is better than a month of 'works on my machine'."*

This release is the result of a complete, exhaustive test suite of the entire
codebase (11 phases × 195 checks). Every previously-known failure path was
either fixed or pinned with a regression test. **No known malfunctions remain.**

---

## 🐛 Bug Fixes

### Critical (broke core flows)

1. **`DistillationMockLLM` had stale prompt patterns** (app.py)
   The chains in `distillation_chains.py` had been rewritten ("Socratic Task
   Master…", "Seed Creator (The Dialectic Synthesizer)", "deepening our
   inquiry in a new Epoch") but the mock LLM still matched the OLD text.
   In debug mode, **every distillation epoch silently failed** to evolve
   topics or generate new questions. Fixed by re-aligning the patterns.

2. **`CoderMockLLM` hardcoded 4 sub-problems** (app.py)
   The mock decomposer returned the same static 4-item list regardless of
   the requested count, so `reframe_and_decompose` always failed for
   non-4-agent QNNs. Fixed by reading the requested count from the prompt.

3. **Missing `grandalf` dependency** (requirements.txt)
   `graph.get_graph().draw_ascii()` requires `grandalf`; without it, the
   entire `/build_and_run_graph` endpoint crashed with a confusing error.
   Added `grandalf` to `requirements.txt`.

4. **`synthesis_node` returned "no inputs" in brainstorm mode** (app.py)
   The empty-`agent_outputs` check fired *before* the brainstorm branch,
   but brainstorm synthesis reads from `memory`, not `agent_outputs`.
   Reordered the checks so brainstorm mode can synthesize.

### Medium (data/UX quality)

5. **Duplicate `get_opinion_synthesizer_chain`** (chains/__init__.py)
   Two modules defined functions with the same name; the import order
   silently shadowed the synthesis version with the brainstorm version.
   Renamed the brainstorm one to `get_brainstorming_opinion_synthesizer_chain`.

6. **`app.GraphState` missing brainstorm fields** (app.py)
   `app.GraphState` was missing `brainstorm_document_context`,
   `brainstorm_prior_conversation`, and `brainstorm_problem_summary` that
   the code accesses. Runtime worked because of `state.get(...)`, but
   the type was lying. Added the fields.

7. **`clean_and_parse_json` couldn't repair Windows backslash paths** (utils.py)
   Strings like `{"path": "C:\\Users\\foo"}` (single backslashes, as an
   LLM would write) were returned as `None`. Fixed the regex to not
   double-escape already-escaped backslash pairs (needed non-capturing
   group `(?:\\)` to make the lookbehind work in Python's `re` module).

### Low (hygiene)

8. **Stray `print()` statements** in `TokenUsageTracker`,
   `RAPTOR._cluster_nodes`, and both chat endpoints — all converted to
   `log_stream.put(...)` so logs flow through the SSE broadcast.

9. **Typo "Sesion"** in `/chat` and `/diagnostic_chat` print statements —
   fixed to "Session" and routed through `log_stream`.

10. **`.gitignore`** missed `venv/`, `tests/`, `distillation_output/`,
    `test_results/`. Updated.

11. **No `__version__` or `pyproject.toml`** — release tracking was
    impossible. Added `__version__ = "0.0.3-beta"`, `__release_name__`,
    `__release_tag__`, and a `pyproject.toml` with project metadata
    + all dependencies.

---

## ✨ Improvements

- `deepthink/__init__.py` now exposes `__version__`, `__release_name__`,
  `__release_tag__` for runtime introspection.
- `pyproject.toml` enables `pip install -e .` workflows and standard
  packaging. It pins `grandalf` (alongside all other deps).
- `tests/` directory contains 11 numbered test phases covering: imports,
  utilities, chain factories, state types, FastAPI routes, distillation,
  mock LLM patterns, graph nodes, end-to-end HTTP, static analysis,
  and **regression tests for every bug fixed in this release**.

---

## 🧪 Test Suite

The release ships with a 195-check, 11-phase test suite. To run:

```bash
# Phase 1-8, 10, 11 (pure unit tests, no network)
venv/Scripts/python.exe tests/phase1_imports.py
venv/Scripts/python.exe tests/phase2_utils.py
...
venv/Scripts/python.exe tests/phase11_regression.py

# Phase 9 (requires a real FastAPI test client; ~60s)
venv/Scripts/python.exe tests/phase9_e2e.py
```

Final tally:

| Phase | Subject | Result |
|------:|---------|--------|
| 1 | Module imports & structure | 7/7 ✅ |
| 2 | utils.py (JSON repair, sandbox) | 15/15 ✅ |
| 3 | All 30 chain factories construct | 34/34 ✅ |
| 4 | state.py GraphState consistency | 5/5 ✅ |
| 5 | FastAPI endpoints surface | 18/18 ✅ |
| 6 | DistillationGraph end-to-end | 20/20 ✅ |
| 7 | Mock LLM prompt patterns | 21/21 ✅ |
| 8 | LangGraph nodes | 18/18 ✅ |
| 9 | Live HTTP API via TestClient | 20/20 ✅ |
| 10 | Static analysis, packaging | 23/23 ✅ |
| 11 | Regression tests (this release) | 14/14 ✅ |
| | **Total** | **195/195 ✅** |

---

## 📦 Install

```bash
pip install -r requirements.txt   # adds the new grandalf dep
# or, with the new pyproject.toml:
pip install -e .
python app.py
# → http://localhost:8000
```

---

## 🔬 For Contributors

- Read `tests/phase11_regression.py` before merging — every bug fixed in
  this release has a regression test there. Add new tests next to the
  relevant one.
- All new code should be importable from `deepthink` (the library) and
  use `log_stream.put(...)` (not `print`) for runtime logging.
- Avoid redefining factories with the same name across multiple
  `deepthink/chains/*.py` modules. If you must, give them a module-
  specific prefix (e.g. `get_brainstorming_*`).

---

## 👥 Acknowledgments

This release exists because we did the boring work: enumerate every
feature, write a test for it, fix what broke, and pin it. The codebase
is now measurably more robust than it was a week ago.

— *the open-deepthink maintainers*
