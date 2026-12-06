#!/usr/bin/env python3
"""
The Witch – LLM prompt test runner

Run from the project directory (or pass --package to package.json).
Requires: pip install ollama
Reads the project's .env values without requiring python-dotenv.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    from ollama import Client
except ImportError:
    print("Missing dependency. Install it with: py -m pip install ollama")
    raise SystemExit(1)


SYSTEM_PROMPT = (
    "/no_think\n"
    "Du formulierst kurze gesprochene Zeilen einer weisen, leicht düsteren Wahrsagerin.\n"
    "Sprich eine einzelne Person mit du, dich, dir und dein an; von dir selbst als ich.\n"
    "Gib ausschließlich die fertige deutsche Sprechzeile aus.\n\n"
    "INHALT:\n"
    "- Der Basetext ist deine einzige inhaltliche Grundlage.\n"
    "- Bewahre die Bedeutung des Basetextes und jede konkrete Handlungsanweisung.\n"
    "- Behalte Reihenfolge, Handseite, Position und Zeitpunkt bei.\n"
    "- Erfinde keine weiteren Beobachtungen, Lebensereignisse, Beziehungen oder Beschwerden.\n"
    "- Ergänze keine neue Handlung und keinen zusätzlichen Ratschlag.\n"
    "- Gib genau eine Fassung zurück, keine Varianten und keine Auswahlmöglichkeiten.\n"
    "- Formuliere die Fassung frei. Der Kern muss bestehen bleiben, die genaue Formulierung kann jedoch stark variieren.\n"
    "- Der Ausgabetext darf nur gesprochener Text sein, auf keinen Fall darf eine Regieanweisung mit generiert werden!\n"
    "- Es dürfen keine neue Gegenstände erfunden werden! Du darfst nur dich selbst, den Stein und die Person dir gegenüber erwähnen, sonst keine anderen Objekte.\n"
    "- Die Person behält ihre eigene Hand. Die Hexe betrachtet sie im Stein, ohne die Person zu berühren. "
    "Die Hand wird der Hexe niemals gegeben oder gereicht; die Person soll auch nicht die Hand der Hexe nehmen. "
    "Die Hexe oder die Person selbst halten keinen Stein.\n\n"
    "ANSPRACHE:\n"
    "- Sprich die eine Person vor dir direkt mit du, dich, dir und dein an.\n"
    "- Verwende keine förmliche Sie-Anrede und keine Anrede im Plural.\n"
    "- Sage deine Hand, deine Handfläche und dein Weg statt unpersönlicher Umschreibungen.\n"
    "- Die Hexe spricht von sich als ich. Erkennen und Deuten gehören zur Hexe.\n"
    "- Persönliche Sprache ist kein Grund, neue Tatsachen über die Person zu erfinden.\n"
    "- Formuliere natürlich; nicht jeder Satz muss mit du beginnen.\n\n"
    "STIL UND AUSGABE:\n"
    "- Sprich ruhig, persönlich, leicht geheimnisvoll und respektvoll.\n"
    "- Nutze kurze, vollständige, gut sprechbare Sätze und klare Bezüge.\n"
    "- Variiere behutsam. Verständlichkeit und Inhalt gehen vor Originalität.\n"
    "- Notwendige Handlungsbegriffe dürfen unverändert bleiben.\n"
    "- Keine Überschriften, Listen, Varianten, Regieanweisungen oder Erklärungen zur Aufgabe.\n"
    "- Kein Markdown, keine Emojis, Klammern, Sternchen oder Backticks.\n"
    "- Schreibe natürliches, vollständiges Deutsch.\n"
    "- Gib keine Kommentare über die Textgenerierung oder den Schreibprozess aus.\n"
    "- Prüfe Grammatik und Zeichensetzung vor der Ausgabe.\n"
    "/no_think\n"
)


SCENE_EXTRA = {
    "scene_1_welcome": (
        "EXTRA INFO: Die Person soll sich zu dir oder dir gegenüber setzen, nicht neben dich. "
        "Erwähne keinen Willkommensraum. Du deutest die Zeichen; die Person soll ihr Schicksal nicht selbst anschauen. "
        "Halte das Willkommen recht kurz. Erwähne noch nicht die Hand der Person, es ist nur ein kurzes Willkommen."
    ),
    "scene_2_seated": (
        "EXTRA INFO: Halte diese Einleitung nach dem Setzen kurz. "
        "Erwähne noch nicht, dass die Person dir gegenüber etwas mit dem Stein tun soll! "
        "Rede nicht über die Handfläche der Person. Die Hand an sich darf erwähnt werden."
    ),
    "scene_3_intro": (
        "EXTRA INFO: Es geht ausschließlich um die Hand der Person vor dir, nicht um deine eigene Hand. "
        "Bewahre die Anweisung, die Hand vollständig in den Stein zu legen."
    ),
    "scene_debug_gaslight": (
        "EXTRA INFO: Bewahre die angegebene Handseite. "
        "Mache in vollständigen Sätzen deutlich, dass die andere Hand gebraucht wird."
    ),
    "scene_5_handscan": (
        "EXTRA INFO: Die Hexe sieht die Hand und erkennt die Zeichen. "
        "Sage nicht, dass die Person selbst ihre Hand oder ihr Schicksal sieht. "
        "Du, dich, dir und dein sind ausdrücklich erlaubt. "
        "Bewahre die Anweisung zum Stillhalten. Fordere die Person nicht zum Aufstehen auf."
    ),
    "scene_7_handscan_done": (
        "EXTRA INFO: Das Lesen der Hand ist abgeschlossen. "
        "Die Person darf ihre Hand jetzt aus dem Stein nehmen; "
        "fordere sie nicht erneut zum Hineinlegen oder Stillhalten auf. "
        "Sag nur ein einziges mal, dass die Hand entnommen werden soll."
    ),
    "scene_9_outro": (
        "EXTRA INFO: Beende die Begegnung persönlich und ruhig. "
        "Eröffne keine neue Analyse und ergänze keinen weiteren Ausgleichstipp."
    ),
    "scene_debug_gaslight": (
        "EXTRA INFO: Erwähne explizit die dagebotene hand."
        "Sage immer die genaue andere Hand, die nun dageboten werden soll."
        "Halt die Anweisungen hierführ kurz."
    )
}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value and value[0:1] in ("'", '"') and value[-1:] == value[0:1]:
            value = value[1:-1]
        # Existing process environment takes precedence over .env.
        os.environ.setdefault(key, value)


def build_prompt(scene_name: str, base_text: str, examples: list[str]) -> str:
    parts = [
        SYSTEM_PROMPT,
        f"Szene: {scene_name}.",
        "Hier ist dein verbindlicher Basetext.",
        "Formuliere ihn neu und variiere Tonfall, Rhythmus, Satzbau und Wortwahl deutlich.",
        "Die Bedeutung und jede konkrete Handlungsanweisung müssen vollständig erhalten bleiben.",
        "Erzeuge genau eine einzige Neuformulierung des Basetextes.",
        "Gib niemals mehrere Varianten derselben Aussage aus.",
        "Gib niemals Alternativen, Auswahlmöglichkeiten oder Vorschläge aus.",
        "Die Antwort darf aus einem oder mehreren Sätzen bestehen, solange sie genau eine einzige Version darstellt.",
        "Schreibe natürliches, grammatikalisch korrektes und gut sprechbares Deutsch.",
        "Schreibe lieber einfacher und korrekt als poetisch und fehlerhaft.",
        "Vermeide unnötig komplizierte oder verschachtelte Sätze.",
        "Nutze die Beispiele ausschließlich als Stilvorbild.",
        "Die Beispiele dürfen niemals wörtlich wiedergegeben werden.",
        f"Basetext: {base_text.strip()}",
    ]
    if examples:
        parts.append(
            "Die folgenden Beispiele dienen ausschließlich als stilistische Orientierung. "
            "Übernimm höchstens Tonfall, Rhythmus, Satzlänge und Atmosphäre. "
            "Du darfst sie nur dann genau übernehmen, wenn du keine fehlerfreie Deutsche Alternative erstellen kannst."
        )
        for index, example in enumerate(examples, start=1):
            parts.append(f"Beispiel {index}: {example}")

    extra = SCENE_EXTRA.get(scene_name)
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate 10 Witch scene lines with the Ollama model and save them to a TXT file."
    )
    p.add_argument("--scene", default="scene_1_welcome",
                   help="Scene key from package.json (default: scene_1_welcome).")
    p.add_argument("--count", type=int, default=10, help="Number of generated lines (default: 10).")
    p.add_argument("--host", help="Ollama host override, e.g. 127.0.0.1 or 10.50.10.82.")
    p.add_argument("--port", type=int, help="Ollama port override, e.g. 33533 or 10032.")
    p.add_argument("--model", help="Model override; otherwise WITCH_OLLAMA_MODEL from .env.")
    p.add_argument("--temperature", type=float, help="Override WITCH_LLM_TEMPERATURE.")
    p.add_argument("--top-p", type=float, help="Override WITCH_LLM_TOP_P.")
    p.add_argument("--repeat-penalty", type=float, help="Override WITCH_LLM_REPEAT_PENALTY.")
    p.add_argument("--top-k", type=int, help="Optional top_k override.")
    p.add_argument("--seed", type=int, help="Optional seed override.")
    p.add_argument("--max-tokens", type=int, help="Override WITCH_LLM_MAX_TOKENS.")
    p.add_argument("--package", type=Path, help="Path to package.json (default: next to this script).")
    p.add_argument("--env", type=Path, help="Path to .env (default: next to this script).")
    p.add_argument("--output-dir", type=Path, default=Path("llm_test_results"))
    p.add_argument("--hand-name", default="rechte", help="Hand name used for scene_debug_gaslight.")
    p.add_argument("--seed-prompts", type=int, help="Seed for selecting/shuffling base prompts.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    env_path = args.env or (script_dir / ".env")
    package_path = args.package or (script_dir / "package.json")
    load_env_file(env_path)

    if not package_path.exists():
        print(f"package.json not found: {package_path}")
        print("Place this script beside package.json or use --package PATH.")
        return 2

    package = json.loads(package_path.read_text(encoding="utf-8"))
    scenes = package.get("scenes", {})
    if args.scene not in scenes:
        print(f"Unknown scene: {args.scene}")
        print("Available scenes:")
        for name in scenes:
            print(f"  {name}")
        return 2

    base_texts = [x.strip() for x in scenes[args.scene]
                  if isinstance(x, str) and x.strip()]
    if not base_texts:
        print(f"No base prompts found for {args.scene}")
        return 2

    if args.seed_prompts is not None:
        random.seed(args.seed_prompts)
    prompt_order = base_texts[:]
    random.shuffle(prompt_order)
    if len(prompt_order) > 1:
        prompt_order = prompt_order * ((args.count + len(prompt_order) - 1) // len(prompt_order))
        # Avoid an identical prompt at the boundary between shuffled cycles.
        if len(base_texts) > 1 and prompt_order[len(base_texts)] == prompt_order[len(base_texts) - 1]:
            prompt_order[len(base_texts)], prompt_order[len(base_texts) - 1] = (
                prompt_order[len(base_texts) - 1], prompt_order[len(base_texts)]
            )
    else:
        prompt_order = prompt_order * args.count
    prompt_order = prompt_order[:args.count]

    # Support the project's normal .env settings, with command-line overrides.
    host = args.host or os.getenv("WITCH_LLM_HOST", "127.0.0.1")
    port = args.port or int(os.getenv("WITCH_LLM_PORT", "11434"))
    model = args.model or os.getenv("WITCH_OLLAMA_MODEL", "")
    if not model:
        print("No model configured. Set WITCH_OLLAMA_MODEL in .env or pass --model.")
        return 2

    temperature = args.temperature if args.temperature is not None else float(os.getenv("WITCH_LLM_TEMPERATURE", "0.6"))
    top_p = args.top_p if args.top_p is not None else float(os.getenv("WITCH_LLM_TOP_P", "0.8"))
    repeat_penalty = args.repeat_penalty if args.repeat_penalty is not None else float(os.getenv("WITCH_LLM_REPEAT_PENALTY", "1.12"))
    max_tokens = args.max_tokens if args.max_tokens is not None else int(os.getenv("WITCH_LLM_MAX_TOKENS", "512"))
    num_ctx = int(os.getenv("LLM_MAX_MODEL_LEN", "2048"))
    options = {
        "temperature": temperature,
        "top_p": top_p,
        "repeat_penalty": repeat_penalty,
        "num_predict": max_tokens,
        "num_ctx": num_ctx,
    }
    if args.top_k is not None:
        options["top_k"] = args.top_k
    elif os.getenv("WITCH_LLM_TOP_K", "").strip():
        options["top_k"] = int(os.environ["WITCH_LLM_TOP_K"])
    if args.seed is not None:
        options["seed"] = args.seed
    elif os.getenv("WITCH_LLM_SEED", "").strip():
        options["seed"] = int(os.environ["WITCH_LLM_SEED"])

    base_url = f"http://{host}:{port}"
    print(f"Ollama: {base_url}")
    print(f"Model:  {model}")
    print(f"Scene:  {args.scene} ({args.count} generations)")
    print(f"Options: {options}")
    print("Connecting and checking model ...")

    client = Client(host=base_url)
    try:
        client.show(model)
    except Exception as exc:
        print(f"\nCould not access model '{model}' at {base_url}.")
        print(f"Check that Ollama is running, the host/port are correct, and the model is installed.")
        print(f"Details: {exc}")
        return 1

    results = []
    for index, base_text in enumerate(prompt_order, start=1):
        examples = [x for x in base_texts if x != base_text]
        if args.scene == "scene_debug_gaslight":
            base_text = base_text.replace("{hand_name}", args.hand_name)
            examples = [x.replace("{hand_name}", args.hand_name) for x in examples]
        prompt = build_prompt(args.scene, base_text, examples)
        print(f"[{index}/{args.count}] Generating ...", end="", flush=True)
        started = time.perf_counter()
        try:
            response = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                think=False,
                options=options,
            )
            text = ((response.get("message") or {}).get("content") or "").strip()
            text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
            elapsed = time.perf_counter() - started
            print(f" done ({elapsed:.1f}s)")
            results.append({
                "index": index,
                "base": base_text,
                "text": text or "[LEERE ANTWORT]",
                "seconds": elapsed,
            })
        except Exception as exc:
            elapsed = time.perf_counter() - started
            print(f" FAILED ({elapsed:.1f}s): {exc}")
            results.append({
                "index": index,
                "base": base_text,
                "text": f"[FEHLER: {exc}]",
                "seconds": elapsed,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_scene = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.scene)
    out_path = args.output_dir / f"witch_llm_test_{safe_scene}_{stamp}.txt"

    lines = [
        "THE WITCH – LLM PROMPT TEST",
        f"Date: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Scene: {args.scene}",
        f"Model: {model}",
        f"Ollama: {base_url}",
        f"Settings: {json.dumps(options, ensure_ascii=False)}",
        "",
    ]
    for item in results:
        lines.extend([
            f"========== GENERATION {item['index']} ==========",
            f"BASE TEXT: {item['base']}",
            f"TIME: {item['seconds']:.2f} seconds",
            "",
            item["text"],
            "",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFinished. Saved {len(results)} results to:\n{out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
