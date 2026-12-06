from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from ArtificialIntelligence.state_machine.state_machine import (
    StateMachine,
    STATES,
)
from ArtificialIntelligence.clients.llm_client import LLMClient


# ---------------------------------------------------------
# Load .env without requiring an additional package.
# Existing environment variables are not overwritten.
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        os.environ.setdefault(key, value)


# ---------------------------------------------------------
# Logging: shows the actual generation options.
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


# ---------------------------------------------------------
# Select state
# ---------------------------------------------------------

def select_state():
    print("\nAvailable states:\n")

    for index, state in enumerate(STATES, start=1):
        print(
            f"{index:2}. {state.id:35} "
            f"| {state.description:40} "
            f"| Temperature: {state.temperature}"
        )

    while True:
        choice = input(
            "\nEnter the state number or state ID: "
        ).strip()

        for index, state in enumerate(STATES, start=1):
            if choice == str(index) or choice == state.id:
                return state

        print("Invalid selection. Please try again.")


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

def main():
    print("\n========================================")
    print(" WITCH - STATE TEMPERATURE TEST")
    print("========================================")

    # Read the selected state's actual configuration.
    state_machine = StateMachine()
    state_def = select_state()

    scene = state_def.state
    temperature = state_machine.get_temperature(scene)

    print("\nSelected state:")
    print(f"  ID:          {state_def.id}")
    print(f"  Description: {state_def.description}")
    print(f"  Temperature: {temperature}")

    # Read the same connection settings as runtime.py.
    llm_host = os.environ["WITCH_LLM_HOST"]
    llm_port = os.environ["WITCH_LLM_PORT"]
    model = os.environ["WITCH_OLLAMA_MODEL"]

    base_url = f"http://{llm_host}:{llm_port}"

    print("\nLLM connection:")
    print(f"  URL:   {base_url}")
    print(f"  Model: {model}")

    # Use the actual project LLM client.
    llm = LLMClient(
        base_url=base_url,
        model=model,
    )

    # The prompt asks for one sentence per request.
    prompt = f"""
You are the Witch, a mysterious and engaging fortune-teller.

The current scene is: {state_def.description}
The scene ID is: {state_def.id}

Write exactly ONE natural spoken sentence that the Witch
could say to a visitor during this scene.

Requirements:
- Stay appropriate to the scene.
- Sound natural when spoken aloud.
- Be atmospheric, mysterious and engaging.
- Do not use quotation marks.
- Do not add explanations or labels.
- Output exactly one sentence.
"""

    results = []

    print("\n========================================")
    print(" GENERATING 10 SENTENCES")
    print("========================================\n")

    for i in range(1, 11):
        print(f"[{i}/10] Generating...", flush=True)

        try:
            result = llm.generate_text(
                prompt,
                temperature=temperature,
            )

            result = result.strip()

            if not result:
                result = "[EMPTY RESPONSE]"

            results.append(result)

            print(f"  {result}\n", flush=True)

        except Exception as exc:
            error = f"[ERROR: {exc}]"
            results.append(error)
            print(f"  {error}\n", flush=True)

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    output_file = PROJECT_ROOT / (
        f"temperature_test_{state_def.id}_{timestamp}.txt"
    )

    with output_file.open("w", encoding="utf-8") as file:
        file.write("WITCH - STATE TEMPERATURE TEST\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"State:       {state_def.id}\n")
        file.write(f"Description: {state_def.description}\n")
        file.write(f"Temperature: {temperature}\n")
        file.write(f"Model:       {model}\n")
        file.write(f"LLM URL:     {base_url}\n")
        file.write(f"Date:        {datetime.now()}\n")

        file.write("\n" + "=" * 50 + "\n")
        file.write("GENERATED SENTENCES\n")
        file.write("=" * 50 + "\n\n")

        for i, result in enumerate(results, start=1):
            file.write(f"{i:02}. {result}\n\n")

    print("\n========================================")
    print(" TEST FINISHED")
    print("========================================")
    print(f"\nResults saved to:\n{output_file}")

    successful = sum(
        1 for result in results
        if not result.startswith("[ERROR:")
        and result != "[EMPTY RESPONSE]"
    )

    print(f"\nSuccessful generations: {successful}/10")


if __name__ == "__main__":
    main()