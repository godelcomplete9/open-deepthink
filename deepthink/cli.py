"""
Console entry points for open-deepthink.

Usage::

    deepthink                 # start web UI (default)
    deepthink serve           # same
    deepthink theory --prompt "…" [--swarm 5] [--domain olympiad] [--debug]
    deepthink qnn  --prompt "…" [--debug]
    deepthink qdad --prompt "…" [--debug]
    deepthink rsi  --policies DIR [--repos DIR] [--social DIR] [--evolve] [--drive leak|stock|bal] [--offline]
    deepthink rsi  --demo --offline
    deepthink version
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys


def _print_log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _build_llm(args: argparse.Namespace):
    if getattr(args, "debug", False):
        try:
            from deepthink.mocks import CoderMockLLM

            return CoderMockLLM()
        except Exception:
            from langchain_core.runnables import Runnable

            class _Stub(Runnable):
                def invoke(self, input_data, config=None, **kwargs):
                    return asyncio.get_event_loop().run_until_complete(
                        self.ainvoke(input_data, config=config, **kwargs)
                    )

                async def ainvoke(self, input_data, config=None, **kwargs):
                    text = str(input_data).lower()
                    if "noun" in text or "verb" in text:
                        return json.dumps(
                            {
                                "nouns": ["canvas", "ink", "lamp", "desk"],
                                "verbs": ["write", "glow", "focus", "rest"],
                            }
                        )
                    if "complexity" in text:
                        return json.dumps(
                            {
                                "complexity_score": 4,
                                "recommended_layers": 2,
                                "recommended_width": 2,
                                "recommended_epochs": 1,
                                "reasoning": "debug",
                            }
                        )
                    if "solution-space" in text or "polisher" in text or "synthesizer" in text:
                        return "## Solution-Space Report\nDebug stub strategy with falsifiers."
                    return json.dumps(
                        {
                            "proposed_solution": "Debug stub solution.",
                            "reasoning": "debug",
                        }
                    )

            return _Stub()

    from deepthink.providers import create_llm

    return create_llm(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=getattr(args, "base_url", None),
    )


def cmd_serve(_args: argparse.Namespace) -> int:
    from deepthink.__main__ import main as serve_main

    serve_main()
    return 0


def cmd_version(_args: argparse.Namespace) -> int:
    from deepthink import __release_name__, __version__

    print(f"open-deepthink {__version__} ({__release_name__})")
    return 0


def _theory_log(verbose: bool):
    """Progress lines to stderr; structured SWARM_EVENT and FINAL_ANSWER lines are skipped."""
    if not verbose:
        return None

    def _log(msg: str) -> None:
        if msg.startswith("SWARM_EVENT:") or msg.startswith("FINAL_ANSWER:"):
            return
        _print_log(msg)

    return _log


def cmd_theory(args: argparse.Namespace) -> int:
    from deepthink import default_theory_params, run_theory
    from deepthink.cost import estimate_theory_cost

    params = default_theory_params()
    if args.input:
        try:
            with open(args.input, encoding="utf-8", errors="replace") as f:
                problem = f.read().strip()
        except OSError as e:
            print(f"Failed to read --input {args.input!r}: {e}", file=sys.stderr)
            return 2
    else:
        problem = (args.prompt or "").strip()
    if not problem:
        print("Give a problem with --prompt or --input.", file=sys.stderr)
        return 2
    overrides = {
        "domain": args.domain,
        "answer_type": args.answer_type,
        "swarm_size": args.swarm,
        "rounds": args.rounds,
        "quorum": args.quorum,
        "vote": args.vote,
        "learning_rate": args.lr,
        "max_depth": args.depth,
        "branching": args.branching,
        "easiness": args.easiness,
        "max_cells": args.max_cells,
        "concurrency": args.concurrency,
        "max_calls": args.max_calls,
        "temperature_min": args.temperature_min,
        "temperature_max": args.temperature_max,
        "seed": args.seed,
        "ledger": "private" if args.private_ledger else None,
        "max_arbitrations": args.arbitrations,
    }
    for key, value in overrides.items():
        if value is not None:
            params[key] = value
    if args.layers or args.width:
        params["qnn_mode"] = "manual"
        params["manual_layers"] = args.layers or params["manual_layers"]
        params["manual_width"] = args.width or params["manual_width"]
    if args.no_verify:
        params["verify"] = False
    if args.polish:
        params["polish"] = True

    est = estimate_theory_cost(
        swarm_size=int(params["swarm_size"]),
        rounds=int(params["rounds"]),
        layers=int(params["manual_layers"]),
        width=int(params["manual_width"]),
        max_depth=int(params["max_depth"]),
        branching=int(params["branching"]),
        max_cells=int(params["max_cells"]),
        verify=bool(params["verify"]),
        max_arbitrations=int(params["max_arbitrations"]),
        polish=bool(params["polish"]),
    )
    print(est.summary_line() + " (upper bound)", file=sys.stderr)
    capped = bool(params.get("max_calls")) and int(params["max_calls"]) <= 80
    if not args.debug and not args.yes and not capped and est.llm_calls > 80:
        print(
            "Refusing large run without --yes "
            f"({est.llm_calls} estimated calls at most). Shrink the swarm, the depth or "
            "the rounds, cap it with --max-calls 80, or pass --yes.",
            file=sys.stderr,
        )
        return 2

    llm = _build_llm(args)
    member_llms = None
    member_models = None
    if args.member_models and not args.debug:
        from deepthink.providers import create_llm

        member_models = [m.strip() for m in args.member_models.split(",") if m.strip()]
        member_llms = [
            create_llm(
                provider=args.provider,
                model=m,
                api_key=args.api_key,
                base_url=getattr(args, "base_url", None),
            )
            for m in member_models
        ]

    async def _run():
        return await run_theory(
            llm,
            problem,
            params=params,
            member_llms=member_llms,
            member_models=member_models,
            log=_theory_log(args.verbose),
        )

    result = asyncio.run(_run())
    print(result.get("proposed_solution") or json.dumps(result.get("final_solution"), indent=2))
    calls = (result.get("calls") or {}).get("total", "?")
    print(
        f"\nAnswer: {result.get('final_answer') or '(none)'} · "
        f"{'converged' if result.get('converged') else 'not converged'} · "
        f"support {float(result.get('support') or 0):.0%} · {calls} LLM calls",
        file=sys.stderr,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 0


def cmd_qnn(args: argparse.Namespace) -> int:
    from deepthink import default_qnn_params, run_qnn

    params = default_qnn_params()
    if args.layers:
        params["qnn_mode"] = "manual"
        params["manual_layers"] = args.layers
        params["manual_width"] = args.width or params["manual_width"]
    if args.epochs:
        params["num_epochs"] = args.epochs

    from deepthink.cost import estimate_qnn_cost

    est = estimate_qnn_cost(
        layers=params["manual_layers"],
        width=params["manual_width"],
        epochs=params["num_epochs"],
        qnn_mode=params["qnn_mode"],
    )
    print(est.summary_line(), file=sys.stderr)
    if not args.debug and not getattr(args, "yes", False) and est.llm_calls > 80:
        print(
            "Refusing large run without --yes "
            f"({est.llm_calls} estimated calls). Shrink topology or pass --yes.",
            file=sys.stderr,
        )
        return 2

    llm = _build_llm(args)

    async def _run():
        return await run_qnn(
            llm,
            args.prompt,
            params=params,
            log=_print_log if args.verbose else None,
        )

    result = asyncio.run(_run())
    text = result.get("proposed_solution") or result.get("final_solution") or result
    if isinstance(text, dict):
        text = text.get("proposed_solution") or json.dumps(text, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 0


def cmd_qdad(args: argparse.Namespace) -> int:
    from deepthink import default_qdad_params, run_qdad

    params = default_qdad_params()
    if args.n:
        params["grid_size"] = params["n"] = args.n
    if args.steps:
        params["denoising_steps"] = args.steps
    if args.temperature is not None:
        params["temperature_scale"] = args.temperature

    from deepthink.cost import estimate_qdad_cost

    est = estimate_qdad_cost(
        n=int(params.get("n") or params.get("grid_size") or 3),
        denoising_steps=int(params.get("denoising_steps") or 2),
    )
    print(est.summary_line(), file=sys.stderr)
    if not args.debug and not getattr(args, "yes", False) and est.llm_calls > 80:
        print(
            "Refusing large run without --yes "
            f"({est.llm_calls} estimated calls). Shrink N/steps or pass --yes.",
            file=sys.stderr,
        )
        return 2

    llm = _build_llm(args)

    async def _run():
        return await run_qdad(
            llm,
            args.prompt,
            params=params,
            log=_print_log if args.verbose else None,
        )

    result = asyncio.run(_run())
    # QDAD final_solution often nests the build prompt
    text = result
    if isinstance(result, dict):
        text = (
            result.get("app_build_prompt")
            or result.get("proposed_solution")
            or result.get("final_solution")
            or result
        )
        if isinstance(text, dict):
            text = (
                text.get("app_build_prompt")
                or text.get("proposed_solution")
                or json.dumps(text, indent=2)
            )
    print(text if isinstance(text, str) else json.dumps(text, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 0


def cmd_rsi(args: argparse.Namespace) -> int:
    from deepthink import run_rsi
    from deepthink.config import get_settings
    from deepthink.cost import estimate_rsi_cost

    cfg = get_settings()
    offline = bool(args.offline or args.debug)
    params: dict = {
        "offline": offline,
        "drive": args.drive,
        "lambda_am": args.lambda_am,
        "objective": args.objective or "",
        "ticks_per_loop": args.ticks,
    }
    if args.iterations:
        params["iterations"] = args.iterations
    if args.mutators is not None:
        params["mutators"] = args.mutators
    if args.mapper_arc_agi2 is not None:
        params["mapper_arc_agi2"] = args.mapper_arc_agi2
    from deepthink.nomosloop import sources

    if args.demo:
        demo = sources.demo_paths()
        args.input = args.input or demo["policies_dir"]
        args.repo = args.repo or demo["repos_dir"]
        args.social = args.social or demo["social_dir"]
        if args.title == "policy":
            args.title = "demo"
        if not offline and args.driver is None:
            # the demo runs on one free OpenRouter model, as driver and mapper
            from deepthink.nomosloop.routing import DEMO_MODEL

            args.driver = "openrouter"
            args.driver_model = args.driver_model or DEMO_MODEL
            args.mapper_model = args.mapper_model or DEMO_MODEL
    args.driver = args.driver or "local"
    if not args.input:
        print("Give --policies DIR (or --demo).", file=sys.stderr)
        return 2
    if args.repo:
        params["repos_dir"] = args.repo
    if args.social:
        params["social_dir"] = args.social
    if args.surface_remote_mapping:
        params["surface_remote_mapping"] = True
    if args.evolve:
        params["evolve"] = {
            "enabled": True,
            "universes": args.universes,
            "generations": args.generations,
            "keep": args.survivors,
            "ticks": args.evolve_ticks,
            "probes": args.probes,
            "trigger": args.evolve_trigger,
            "adopt": args.evolve_adopt,
            "seed": args.evolve_seed,
        }
    if args.lora or args.lora_program:
        params["lora"] = {
            "enabled": bool(args.lora),
            "adapter_id": args.lora_adapter_id,
            "clamp_max": args.lora_clamp_max,
        }
        if args.lora_program:
            ids = [int(x) for x in (args.lora_adapters or "").split(",") if x.strip().isdigit()]
            params["lora"]["program"] = {"enabled": True, "adapter_ids": ids}

    try:
        raw_text, read_meta = sources.load_policies(args.input)
    except (OSError, ValueError) as e:
        print(f"Failed to read --policies {args.input!r}: {e}", file=sys.stderr)
        return 2
    params["sources"] = {"policies": read_meta}
    print(
        f"policies: {len(read_meta['files'])} documents from {read_meta['root']}", file=sys.stderr
    )

    mutators = params.get("mutators")
    est = estimate_rsi_cost(
        iterations=int(params.get("iterations") or 1),
        mutators=8 if mutators is None else int(mutators),
        drive=args.drive,
    )
    print(est.summary_line(), file=sys.stderr)
    if not offline and not args.yes and est.llm_calls > 120:
        print(
            "Refusing large run without --yes "
            f"({est.llm_calls} estimated calls). Shrink iterations or pass --yes.",
            file=sys.stderr,
        )
        return 2

    llm = None
    mapper = None
    editor = None
    if not offline and args.driver == "openrouter":
        from deepthink.nomosloop.routing import FREE_TEST_DRIVERS, RotatingRouterChat

        key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            hint = " (or add --offline to run the demo without models)" if args.demo else ""
            print(
                f"--driver openrouter needs --api-key or OPENROUTER_API_KEY{hint}.", file=sys.stderr
            )
            return 2
        if args.lora or args.lora_program:
            print(
                "--driver openrouter runs LoRA-less: drop --lora/--lora-program.", file=sys.stderr
            )
            return 2
        models = [m for m in (args.driver_model or "").split(",") if m.strip()]
        llm = RotatingRouterChat(models or list(FREE_TEST_DRIVERS), key)
        params["driver_mode"] = "remote-test"
        from langchain_openai import ChatOpenAI

        mapper = ChatOpenAI(
            model=args.mapper_model or cfg.rsi_mapper_model,
            openai_api_key=key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.2,
        )
    elif not offline:
        from deepthink.models import ChatLlamaCpp

        url = (
            (args.driver_url or cfg.normalize_llamacpp_url())
            .rstrip("/")
            .replace("/chat/completions", "")
        )
        llm = ChatLlamaCpp(
            base_url=url,
            api_key="no-key-required",
            model=args.driver_model or cfg.llamacpp_model,
            temperature=0.3,
            max_tokens=1024,
        )
        key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if key:
            from langchain_openai import ChatOpenAI

            mapper = ChatOpenAI(
                model=args.mapper_model or cfg.rsi_mapper_model,
                openai_api_key=key,
                openai_api_base="https://openrouter.ai/api/v1",
                temperature=0.2,
            )
        editor_model = args.editor_model or cfg.rsi_editor_model
        if args.lora_program and key and editor_model:
            from deepthink.nomosloop.routing import RouterChat

            editor = RouterChat(editor_model, key)

    artifact = args.artifact or os.path.join("artifacts", f"rsi_{args.title}.md")

    async def _run():
        return await run_rsi(
            llm,
            raw_text,
            params=params,
            law_title=args.title,
            artifact_path=artifact,
            log=_print_log if args.verbose else None,
            mapper_llm=mapper,
            editor_llm=editor,
        )

    try:
        result = asyncio.run(_run())
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    text = result.get("proposed_solution") or result
    print(text if isinstance(text, str) else json.dumps(text, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 1 if result.get("error") else 0


def _add_provider_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        choices=("openrouter", "llamacpp"),
        default=None,
        help="LLM provider (default: settings / openrouter)",
    )
    p.add_argument("--model", default=None, help="Model id override")
    p.add_argument("--api-key", default=None, help="API key (or OPENROUTER_API_KEY)")
    p.add_argument(
        "--base-url",
        default=None,
        help="Base URL override (llama.cpp or OpenRouter)",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Use mock LLM (no API key / network)",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print pipeline logs to stderr",
    )
    p.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Write full result JSON to PATH",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="Allow runs estimated at more than 80 LLM calls",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deepthink",
        description=(
            "open-deepthink — Theory Synthesis, QNN, QDAD, RSI, and Knowledge Distillation "
            "as a library + optional web UI"
        ),
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start the FastAPI web UI")
    p_serve.set_defaults(func=cmd_serve)

    p_ver = sub.add_parser("version", help="Print package version")
    p_ver.set_defaults(func=cmd_version)

    p_th = sub.add_parser(
        "theory",
        help="Theory Synthesis: a swarm of QNNs solves one problem and builds a body of work",
    )
    p_th.add_argument("--prompt", "-p", default=None, help="The problem statement")
    p_th.add_argument("--input", "-i", default=None, help="Read the problem from a file")
    p_th.add_argument(
        "--domain",
        choices=("auto", "math", "olympiad", "algorithms", "physics"),
        default=None,
        help="Prompt profile (default: auto)",
    )
    p_th.add_argument("--answer-type", default=None, help="auto | proof | number | set | ...")
    p_th.add_argument("--swarm", type=int, default=None, help="Number of QNNs (default 5)")
    p_th.add_argument("--rounds", type=int, default=None, help="Swarm rounds (default 2)")
    p_th.add_argument("--quorum", type=float, default=None, help="Leader support to stop (0.5)")
    p_th.add_argument("--vote", choices=("weighted", "plurality"), default=None)
    p_th.add_argument("--lr", type=float, default=None, help="Mirror-descent step eta (1.0)")
    p_th.add_argument("--layers", type=int, default=None, help="Layers per QNN (manual)")
    p_th.add_argument("--width", type=int, default=None, help="Agents per layer (manual)")
    p_th.add_argument("--depth", type=int, default=None, help="Max decomposition depth (2)")
    p_th.add_argument("--branching", type=int, default=None, help="Max subcells per split (3)")
    p_th.add_argument("--easiness", type=float, default=None, help="Leaf threshold tau (0.75)")
    p_th.add_argument("--max-cells", type=int, default=None, help="Cells per QNN tree (10)")
    p_th.add_argument("--concurrency", type=int, default=None, help="Parallel LLM calls (8)")
    p_th.add_argument("--max-calls", type=int, default=None, help="Hard call budget (0 = none)")
    p_th.add_argument(
        "--arbitrations", type=int, default=None, help="Conflicts settled per round (4)"
    )
    p_th.add_argument("--temperature-min", type=float, default=None)
    p_th.add_argument("--temperature-max", type=float, default=None)
    p_th.add_argument("--seed", type=int, default=None, help="Seed for reproducible sampling")
    p_th.add_argument(
        "--member-models",
        default=None,
        help="Comma-separated models assigned to QNNs round-robin (a mixed-model swarm)",
    )
    p_th.add_argument(
        "--private-ledger",
        action="store_true",
        help="Each QNN reads only its own results (independent votes)",
    )
    p_th.add_argument("--no-verify", action="store_true", help="Skip proposal verification")
    p_th.add_argument("--polish", action="store_true", help="One extra call to write the report")
    _add_provider_args(p_th)
    p_th.set_defaults(func=cmd_theory)

    p_qnn = sub.add_parser("qnn", help="Run Qualitative Neural Network (library)")
    p_qnn.add_argument("--prompt", "-p", required=True, help="Problem / impasse brief")
    p_qnn.add_argument("--layers", type=int, default=None)
    p_qnn.add_argument("--width", type=int, default=None)
    p_qnn.add_argument("--epochs", type=int, default=None)
    _add_provider_args(p_qnn)
    p_qnn.set_defaults(func=cmd_qnn)

    p_qdad = sub.add_parser("qdad", help="Run Qualitative Diffusion App Designer")
    p_qdad.add_argument("--prompt", "-p", required=True, help="App vibe / Midjourney-style prompt")
    p_qdad.add_argument("--n", type=int, default=None, help="Grid size N (N×N features)")
    p_qdad.add_argument("--steps", type=int, default=None, help="Denoising steps")
    p_qdad.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Noise temperature scale",
    )
    _add_provider_args(p_qdad)
    p_qdad.set_defaults(func=cmd_qdad)

    p_rsi = sub.add_parser(
        "rsi",
        help="Run the RSI security loop over a policy (findings + hardened policy)",
    )
    p_rsi.add_argument(
        "--policies",
        "--input",
        "-i",
        dest="input",
        default=None,
        help="Directory of policies, runbooks or standards in any text format (PDF, Word, Markdown, text…), or one file",
    )
    p_rsi.add_argument(
        "--demo",
        action="store_true",
        help="Use the bundled demo (examples/demo) for any input not given",
    )
    p_rsi.add_argument("--title", default="policy", help="Policy title")
    p_rsi.add_argument(
        "--repos",
        "--repo",
        dest="repo",
        default=None,
        help="Directory holding a collection of repositories (one per sub-folder), read against the policy",
    )
    p_rsi.add_argument(
        "--social",
        default=None,
        help="Directory of role-level social-engineering profiles (JSON, text or PDF; needs an authorization line)",
    )
    p_rsi.add_argument(
        "--surface-remote-mapping",
        action="store_true",
        help="Also send code and social facts to the remote mapper (default: offline lexicon)",
    )
    p_rsi.add_argument(
        "--evolve",
        action="store_true",
        help="Active evolution: breed alternate universes in the lattice, each read as a what-if on the policy",
    )
    p_rsi.add_argument("--universes", type=int, default=6, help="Universes per generation (1-16)")
    p_rsi.add_argument("--generations", type=int, default=2, help="Generations per loop (1-4)")
    p_rsi.add_argument(
        "--survivors", type=int, default=3, help="Universes that breed the next generation"
    )
    p_rsi.add_argument(
        "--evolve-ticks", type=int, default=3, help="Ticks each universe runs before it is scored"
    )
    p_rsi.add_argument(
        "--probes", type=int, default=2, help="ω probes per loop: restrictions reversed"
    )
    p_rsi.add_argument(
        "--evolve-trigger",
        choices=("always", "calm"),
        default="always",
        help="calm = branch only when no agent leaks (equilibrium)",
    )
    p_rsi.add_argument(
        "--evolve-adopt",
        choices=("none", "gate"),
        default="none",
        help="gate = apply the best universe to the policy when posture rises with no new contradiction",
    )
    p_rsi.add_argument(
        "--evolve-seed", type=int, default=None, help="Seed for reproducible universes"
    )
    p_rsi.add_argument(
        "--iterations", type=int, default=None, help="Loops (correspond, tick, heal, stock, lora)"
    )
    p_rsi.add_argument(
        "--drive",
        choices=("leak", "stock", "bal"),
        default="bal",
        help="leak = defensive, stock = evolving",
    )
    p_rsi.add_argument(
        "--lambda-am", type=float, default=0.7, help="Sensitivity to Agent Mechanics (0..1)"
    )
    p_rsi.add_argument("--ticks", type=int, default=3, help="Tick-law steps per loop")
    p_rsi.add_argument(
        "--objective", default="", help="Security objective that guides findings and controls"
    )
    p_rsi.add_argument(
        "--mutators", type=int, default=None, help="Cap on control-operation agents (0 = none)"
    )
    p_rsi.add_argument(
        "--artifact", default="", help="Report path (default artifacts/rsi_<title>.md)"
    )
    p_rsi.add_argument(
        "--offline", action="store_true", help="Deterministic offline heuristics (no model calls)"
    )
    p_rsi.add_argument("--debug", action="store_true", help="Alias of --offline")
    p_rsi.add_argument(
        "--driver-url",
        default=None,
        help="Local llama.cpp server for the driver (default: settings)",
    )
    p_rsi.add_argument(
        "--driver",
        choices=("local", "openrouter"),
        default=None,
        help="local = llama.cpp (LoRA); openrouter = test driver on OpenRouter, LoRA-less "
        "(default: local; with --demo, openrouter with ERNIE 5.5 Flash Preview, free)",
    )
    p_rsi.add_argument(
        "--driver-model",
        default=None,
        help="Driver model on the local server; with --driver openrouter, comma-separated models to rotate",
    )
    p_rsi.add_argument(
        "--mapper-model", default=None, help="OpenRouter mapper model (recommended ARC-AGI-2 > 70)"
    )
    p_rsi.add_argument(
        "--mapper-arc-agi2", type=float, default=None, help="Declared ARC-AGI-2 score of the mapper"
    )
    p_rsi.add_argument(
        "--api-key", default=None, help="OpenRouter key for the mapper (or OPENROUTER_API_KEY)"
    )
    p_rsi.add_argument(
        "--lora",
        action="store_true",
        help="Clamp a LoRA adapter on the llama.cpp driver when the loop improves",
    )
    p_rsi.add_argument(
        "--lora-adapter-id", type=int, default=0, help="Adapter id loaded on the llama.cpp server"
    )
    p_rsi.add_argument("--lora-clamp-max", type=float, default=1.0, help="Maximum adapter scale")
    p_rsi.add_argument(
        "--lora-program",
        action="store_true",
        help="Weight-space programming: an editing model programs the LoRA (data, spec, adapter mix)",
    )
    p_rsi.add_argument(
        "--editor-model",
        default=None,
        help="Router id of the editing model, e.g. Claude Fable 5.2 or GPT-6.2 Astra (or RSI_EDITOR_MODEL)",
    )
    p_rsi.add_argument(
        "--lora-adapters", default="", help="Adapter ids loaded on llama.cpp for the mix, e.g. 0,1"
    )
    p_rsi.add_argument("--json-out", default=None, help="Write the full result JSON here")
    p_rsi.add_argument("--yes", action="store_true", help="Allow large runs")
    p_rsi.add_argument("-v", "--verbose", action="store_true", help="Print pipeline logs to stderr")
    p_rsi.set_defaults(func=cmd_rsi)

    p_est = sub.add_parser("estimate", help="Print LLM-call estimate (no network)")
    p_est.add_argument("kind", choices=("theory", "qnn", "qdad", "distill", "rsi"))
    p_est.add_argument("--layers", type=int, default=3)
    p_est.add_argument("--width", type=int, default=3)
    p_est.add_argument("--epochs", type=int, default=2)
    p_est.add_argument("--n", type=int, default=3)
    p_est.add_argument("--steps", type=int, default=2)
    p_est.add_argument("--iterations", type=int, default=1)
    p_est.add_argument("--mutators", type=int, default=6)
    p_est.add_argument("--swarm", type=int, default=5, help="theory: QNNs in the swarm")
    p_est.add_argument("--rounds", type=int, default=2, help="theory: swarm rounds")
    p_est.add_argument("--depth", type=int, default=2, help="theory: decomposition depth")
    p_est.add_argument("--branching", type=int, default=3, help="theory: subcells per split")
    p_est.add_argument("--max-cells", type=int, default=10, help="theory: cells per QNN")
    p_est.set_defaults(func=cmd_estimate)

    p_eval = sub.add_parser("eval", help="Free structural eval (mock LLMs, no API key)")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def cmd_estimate(args: argparse.Namespace) -> int:
    from deepthink.cost import (
        estimate_distillation_cost,
        estimate_qdad_cost,
        estimate_qnn_cost,
        estimate_rsi_cost,
        estimate_theory_cost,
    )

    if args.kind == "theory":
        est = estimate_theory_cost(
            args.swarm,
            args.rounds,
            layers=args.layers,
            width=args.width,
            max_depth=args.depth,
            branching=args.branching,
            max_cells=args.max_cells,
        )
    elif args.kind == "qnn":
        est = estimate_qnn_cost(args.layers, args.width, args.epochs)
    elif args.kind == "qdad":
        est = estimate_qdad_cost(args.n, args.steps)
    elif args.kind == "rsi":
        est = estimate_rsi_cost(args.iterations, args.mutators)
    else:
        est = estimate_distillation_cost(args.epochs)
    print(est.summary_line())
    print(json.dumps(est.to_dict(), indent=2))
    return 0


def cmd_eval(_args: argparse.Namespace) -> int:
    from deepthink.eval_structural import run_structural_eval_sync

    result = run_structural_eval_sync()
    print(json.dumps(result.to_dict(), indent=2))
    print(f"STRUCTURAL EVAL: {result.passed}/{result.total} " + ("OK" if result.ok else "FAIL"))
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> None:
    """``open-deepthink`` / ``deepthink`` console scripts."""
    # Windows consoles default to cp1252; force UTF-8 so unicode output
    # (arrows, lattice glyphs) never crashes a run.
    for _stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(_stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    # Bare invocation → serve web UI (backward compatible with python -m deepthink)
    if not argv:
        cmd_serve(argparse.Namespace())
        return

    parser = build_parser()
    # Allow `deepthink --help` and unknown top-level flags → serve is default only when empty
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        sys.exit(0)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        sys.exit(0)
    code = func(args)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
