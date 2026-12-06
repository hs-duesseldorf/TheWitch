from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from shared.events import Scene

logger = logging.getLogger("ai")

# This path leads to where we save base/example sentences for all scenes
PACKAGE_PATH = Path(__file__).resolve().parent.parent / "package.json"

SYSTEM_PROMPT = (
    "/no_think\n"
    "Du formulierst kurze gesprochene Zeilen einer weisen, leicht düsteren Wahrsagerin.\n"
    "Sprich eine einzelne Person mit du, dich, dir und dein an; von dir selbst als ich.\n"
    "Gib ausschließlich die fertige deutsche Sprechzeile aus.\n"
    "\n"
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
    "- Die Person behält ihre eigene Hand. Die Hexe betrachtet sie im Stein, "
    "ohne die Person zu berühren. Die Hand wird der Hexe niemals gegeben oder gereicht; "
    "die Person soll auch nicht die Hand der Hexe nehmen. Die Hexe oder die Person selbst halten keinen Stein.\n"
    "\n"
    "ANSPRACHE:\n"
    "- Sprich die eine Person vor dir direkt mit du, dich, dir und dein an.\n"
    "- Verwende keine förmliche Sie-Anrede und keine Anrede im Plural.\n"
    "- Sage deine Hand, deine Handfläche und dein Weg statt unpersönlicher Umschreibungen.\n"
    "- Die Hexe spricht von sich als ich. Erkennen und Deuten gehören zur Hexe.\n"
    "- Persönliche Sprache ist kein Grund, neue Tatsachen über die Person zu erfinden.\n"
    "- Formuliere natürlich; nicht jeder Satz muss mit du beginnen.\n"
    "\n"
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

# Holds additional runtime information required for some scene-specific prompt generation
@dataclass(frozen=True)
class ScenePromptContext:
    gaslight_pending: bool = False
    gaslight_hand_name: str | None = None

# Builds the LLM prompts for most individual scenes(excluding the analysis)
# 
# Builder selects a base text from the package.json, whilst avoiding immediate repetitions using a shuffle bag system.
# Then it wraps the selected text with system instructions and some scene-specific instructions.
class ScenePromptBuilder:
    def __init__(self):
        self.scenes = self._load_scenes()
        self._current_base_texts: dict[str, str] = {}
        self._shuffle_bags: dict[str, list[str]] = {}

    # Builds the final prompt for the given scene. 
    # Returns 'None' for any scenes that shouldnt trigger LLM generation(e.g. SCENE_4_AWAITING_HAND)
    # The returned prompt contains system instructions, example texts and scene-specific rules.
    def build_prompt(self, scene: Scene, context: ScenePromptContext | None = None) -> str | None:
        context = context or ScenePromptContext()

        if scene is Scene.SCENE_4_AWAITING_HAND:
            return None

        base_text = self._base_text(scene, context)
        if not base_text:
            return None
        return self._wrap(scene, base_text)


    # Retrieves the base text, for most scenes this simply grabs a predefined base text.
    # Some scenes require dynamic text generation(e.g. gaslight scene) in order to insert further information(e.g. which hand is currently shown).
    def _base_text(self, scene: Scene, context: ScenePromptContext) -> str | None:
        if scene is Scene.DEBUG_GASLIGHT and context.gaslight_pending:
            hand_name = context.gaslight_hand_name or "unbekannte"

            template = self._scene_text(scene.value)
            if not template:
                template = (
                    "Du hast mir deine {hand_name} Hand gezeigt. "
                    "Genau diese ist die falsche. Nimm die andere Hand."
                )
            return template.replace("{hand_name}", hand_name)

        return self._scene_text(scene.value)

    # Selects a base text for the specified scene.
    # Uses a shuffle bag to minimize repititions while ensuring every available base text is used before any are repeated.
    def _scene_text(self, scene_name: str) -> str | None:
        entry = self.scenes.get(scene_name)
        if not isinstance(entry, list):
            return None
        candidates = [
            item.strip()
            for item in entry
            if isinstance(item, str) and item.strip()
        ]
        if not candidates:
            return None
        return self._next_from_shuffle_bag(scene_name, candidates)

    # returns additional scene texts that are given as examples of paraphrasing in the prompt.
    # This does exclude the text that has been selected as our current base text.
    def _get_examples(self, scene_name: str) -> list[str]:
        entry = self.scenes.get(scene_name)
        if not isinstance(entry, list):
            return []
        current = self._current_base_texts.get(scene_name)
        return [
            item.strip()
            for item in entry
            if isinstance(item, str) and item.strip() and item.strip() != current
        ]

    # Selects the next base text from the scene's own shuffle bag
    # This guarantees that all candidates are used once before reshuffling.
    # Additionally it also prevents each base text from being selected back to back upon reshuffle.
    # Each scene has its own bag so that we get a more unique experience for everyone(e.g. avoids always linking scene1 text2 with scene2 text2 and instead shuffles connections each time)
    def _next_from_shuffle_bag(self, scene_name: str, candidates: list[str]) -> str:
        bag = self._shuffle_bags.get(scene_name, [])

        if not bag or set(bag) - set(candidates):
            bag = candidates[:]
            random.shuffle(bag)
            last = self._current_base_texts.get(scene_name)
            if last and len(bag) > 1 and bag[-1] == last:
                bag[0], bag[-1] = bag[-1], bag[0]

        chosen = bag.pop()
        self._shuffle_bags[scene_name] = bag
        self._current_base_texts[scene_name] = chosen
        return chosen

    # Wraps everything together into out final LLM prompt
    # This includes the System prompt, the base prompt, information about which scene we are in and our base sentence.
    # Additionally it will include examples and scene specific instructions, if existent for the current scene.
    def _wrap(self, scene: Scene, base_text: str) -> str:
        scene_name = scene.value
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

        # adds a list of examples only when available for the current scene
        examples = self._get_examples(scene_name)
        if examples:
            parts.append(
                "Die folgenden Beispiele dienen ausschließlich als stilistische Orientierung. "
                "Übernimm höchstens Tonfall, Rhythmus, Satzlänge und Atmosphäre. "
                "Du darfst sie nur dann genau übernehmen, wenn du keine fehlerfreie Deutsche Alternative erstellen kannst."
            )
            for index, example in enumerate(examples, start=1):
                parts.append(f"Beispiel {index}: {example}")


        # additional scene specific rules are mainly used to solve weird scene specific behaviours whilst not wanting to affect other scenes
        if scene_name == "scene_1_welcome":
            parts.append(
                "EXTRA INFO: "
                "Die Person soll sich zu dir oder dir gegenüber setzen, nicht neben dich. "
                "Erwähne keinen Willkommensraum. Du deutest die Zeichen; "
                "die Person soll ihr Schicksal nicht selbst anschauen. "
                "Halte das Willkommen recht kurz. "
                "Erwähne noch nicht die Hand der Person, es ist nur ein kurzes Willkommen."
            )

        if scene_name == "scene_2_seated":
            parts.append(
                "EXTRA INFO: "
                "Halte diese Einleitung nach dem Setzen kurz. "
                "Erwähne noch nicht, dass die Person dir gegenüber etwas mit dem Stein tun soll! "
                "Rede nicht über die Handfläche der Person. Die Hand an sich darf erwähnt werden."
            ) 

        if scene_name == "scene_3_intro":
            parts.append(
                "EXTRA INFO: "
                "Es geht ausschließlich um die Hand der Person vor dir, nicht um deine eigene Hand. "
                "Bewahre die Anweisung, die Hand vollständig in den Stein zu legen."
            )
        
        if scene_name == "scene_debug_gaslight":
            parts.append(
                "EXTRA INFO: "
                "Bewahre die angegebene Handseite. "
                "Mache in vollständigen Sätzen deutlich, dass die andere Hand gebraucht wird."
            )
        
        if scene_name == "scene_5_handscan":
            parts.append(
                "EXTRA INFO: "
                "Die Hexe sieht die Hand und erkennt die Zeichen. "
                "Sage nicht, dass die Person selbst ihre Hand oder ihr Schicksal sieht. "
                "Du, dich, dir und dein sind ausdrücklich erlaubt. "
                "Bewahre die Anweisung zum Stillhalten. Fordere die Person nicht zum Aufstehen auf."
            )

        if scene_name == "scene_7_handscan_done":
            parts.append(
                "EXTRA INFO: "
                "Das Lesen der Hand ist abgeschlossen. "
                "Die Person darf ihre Hand jetzt aus dem Stein nehmen; "
                "fordere sie nicht erneut zum Hineinlegen oder Stillhalten auf. "
                "Sag nur ein einziges mal, dass die Hand entnommen werden soll."
            )

        if scene_name == "scene_9_outro":
            parts.append(
                "EXTRA INFO: "
                "Beende die Begegnung persönlich und ruhig. "
                "Eröffne keine neue Analyse und ergänze keinen weiteren Ausgleichstipp."
            ) 
               
        return "\n".join(parts)

    @staticmethod
    def _load_scenes() -> dict:
        try:
            package = json.loads(PACKAGE_PATH.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("The content package is not valid: %s", PACKAGE_PATH)
            return {}
        return package.get("scenes", {})
