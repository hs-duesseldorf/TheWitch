from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from shared.events import Scene

logger = logging.getLogger("ai")

# package.json liegt eine Ebene oberhalb des analysis-Ordners.
PACKAGE_PATH = Path(__file__).resolve().parent.parent / "package.json"

SYSTEM_PROMPT = (
    "/no_think\n"
    "Du formulierst kurze gesprochene Zeilen einer weisen, leicht düsteren Wahrsagerin.\n"
    "Sprich eine einzelne Person mit du, dich, dir und dein an; von dir selbst als ich.\n"
    "Gib ausschließlich die fertige deutsche Sprechzeile aus.\n"
    "\n"
    "INHALT:\n"
    "- Das unveränderliche Szenenziel bestimmt, WAS inhaltlich gesagt werden muss.\n"
    "- Die Referenzbeispiele dienen ausschließlich als Orientierung für Tonfall, Sprachstil und Atmosphäre.\n"
    "- Übernimm keine zusätzlichen Informationen aus den Beispielen, die nicht zum aktuellen Szenenziel gehören.\n"  
    "- Bewahre alle für die Szene notwendigen konkreten Handlungsanweisungen.\n"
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
    "- Beende die Aussage immer mit einem vollständigen Satz.\n"
    "- Beginne keine neue Aussage, wenn der verfügbare Ausgaberahmen dafür nicht ausreicht.\n"
    "- Priorisiere eine kürzere, vollständige Aussage gegenüber einer längeren, unvollständigen Aussage.\n"
    "/no_think\n"
)

@dataclass(frozen=True)
class ScenePromptContext:
    gaslight_pending: bool = False
    gaslight_hand_name: str | None = None


# Das Ziel beschreibt den unveränderlichen Szeneninhalt.
# Die Beispielsätze liefern zusätzlich Stil, Ton und typische Formulierungen.
SCENE_GOALS: dict[str, str] = {
    "scene_1_welcome": (
        "Begrüße die einzelne Person und bitte sie, sich dir gegenüber zu setzen. "
        "Erwähne noch nicht ihre Hand und beginne keine Handanalyse."
    ),
    "scene_2_seated": (
        "Begrüße die bereits sitzende Person kurz und leite zur folgenden Einführung über. "
        "Fordere sie noch nicht auf, etwas mit dem Stein oder ihrer Hand zu tun."
        "Zu diesem Zeitpunkt sitzt die Person bereits, also fordere sie nicht auf sich zu setzen."
    ),
    "scene_3_intro": (
        "Erkläre der Person, dass sie ihre eigene Hand vollständig in den Stein legen soll. "
        "Die Hand gehört der Person; die Hexe berührt sie nicht."
    ),
    "scene_5_handscan": (
        "Die Person soll ihre Hand ruhig und still im Stein halten, während die Hexe sie betrachtet. "
        "Fordere sie nicht auf aufzustehen oder die Hand herauszunehmen."
    ),
    "scene_7_handscan_done": (
        "Die Handanalyse ist abgeschlossen. Bitte die Person, ihre Hand jetzt aus dem Stein zu nehmen. "
        "Fordere sie nicht erneut zum Hineinlegen oder Stillhalten auf."
    ),
    "scene_8_analysis": (
        "Formuliere die bereitgestellte Deutung als gesprochene Aussage. "
        "Erfinde keine zusätzlichen Beobachtungen oder persönlichen Tatsachen."
    ),
    "scene_9_outro": (
        "Beende die Begegnung persönlich und ruhig. Beginne keine neue Analyse "
        "und füge keinen zusätzlichen Ratschlag hinzu."
    ),
    "scene_debug_gaslight": (
        "Mache deutlich, dass die gezeigte Hand die falsche ist, und fordere die Person auf, "
        "stattdessen die andere Hand zu verwenden. Bewahre die angegebene Handseite."
    ),
    "scene_debug_hand_pulled_away": (
        "Reagiere darauf, dass die Person ihre Hand während des Vorgangs weggezogen hat. "
        "Bitte sie, die Hand wieder korrekt in den Stein zu legen und ruhig zu halten."
    ),
    "scene_debug_hand_tilted": (
        "Erkläre, dass die Hand falsch geneigt ist, und bitte die Person, sie gerade bzw. passend auszurichten."
    ),
    "scene_debug_wrong_side": (
        "Erkläre, dass die falsche Seite der Hand zu sehen ist, und bitte die Person, die Handfläche zu zeigen."
        "Erwähne nur, dass die Hand bewegt oder gedreht werden soll, und NICHT die gesamte Person sich neu ausrichten muss."
    ),
    "scene_debug_not_fully_in_view": (
        "Erkläre, dass die Hand noch nicht vollständig zu sehen ist, und bitte die Person, "
        "sie vollständig in den vorgesehenen Bereich des Steins zu legen."
        "Die gesamte Handfläche muss zu sehen sein, rede also von der Handfläche."
        "Erwähne niemals den Handrücken, sag nur, dass die Handfläche nicht ganz zu sehen ist."
    ),
}


class ScenePromptBuilder:
    def __init__(self):
        self.scenes = self._load_scenes()
        self._current_base_texts: dict[str, str] = {}
        self._shuffle_bags: dict[str, list[str]] = {}
        self._recent_outputs: dict[str, list[str]] = {}

    def build_prompt(
        self,
        scene: Scene,
        context: ScenePromptContext | None = None,
    ) -> str | None:
        context = context or ScenePromptContext()

        if scene is Scene.SCENE_4_AWAITING_HAND:
            return None

        scene_name = scene.value
        references = self._get_all_references(scene_name, context)
        if not references:
            return None

        # Shuffle Bag bleibt erhalten: Der zuerst angezeigte Referenzsatz rotiert.
        # Er ist aber NICHT mehr der inhaltlich privilegierte Basetext.
        selected = self._next_from_shuffle_bag(scene_name, references)
        ordered_references = [selected] + [item for item in references if item != selected]

        return self._wrap(
            scene=scene,
            references=ordered_references,
            recent_outputs=self._recent_outputs.get(scene_name, []),
        )

    def remember_output(self, scene: Scene, text: str, limit: int = 3) -> None:
        """Merkt die letzten tatsächlich erzeugten Zeilen je Szene als Wiederholungsvermeidung."""
        scene_name = scene.value
        clean_text = text.strip()
        if not clean_text or scene_name not in self.scenes:
            return

        recent = self._recent_outputs.setdefault(scene_name, [])
        # Doppelte Einträge vermeiden und den neuesten Text nach vorne setzen.
        recent[:] = [item for item in recent if item.casefold() != clean_text.casefold()]
        recent.insert(0, clean_text)
        del recent[limit:]

    def _get_all_references(
        self,
        scene_name: str,
        context: ScenePromptContext,
    ) -> list[str]:
        entry = self.scenes.get(scene_name)
        if not isinstance(entry, list):
            return []

        references = [
            item.strip()
            for item in entry
            if isinstance(item, str) and item.strip()
        ]

        if scene_name == Scene.DEBUG_GASLIGHT.value and context.gaslight_pending:
            hand_name = context.gaslight_hand_name or "unbekannte"
            references = [
                item.replace("{hand_name}", hand_name)
                for item in references
            ]

        # Fallback, falls die package.json für die dynamische Gaslight-Szene leer ist.
        if scene_name == Scene.DEBUG_GASLIGHT.value and context.gaslight_pending and not references:
            references = [
                f"Du hast mir deine {context.gaslight_hand_name or 'unbekannte'} Hand gezeigt. "
                "Genau diese ist die falsche. Nimm die andere Hand."
            ]

        # Doppelte Referenzen entfernen, Reihenfolge aber beibehalten.
        return list(dict.fromkeys(references))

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

    def _wrap(
        self,
        scene: Scene,
        references: list[str],
        recent_outputs: list[str],
    ) -> str:
        scene_name = scene.value
        goal = SCENE_GOALS.get(
            scene_name,
            "Bewahre ausschließlich den Inhalt und die konkrete Handlungsanweisung der Referenzsätze.",
        )

        debug_scenes = {
            "scene_debug_hand_pulled_away",
            "scene_debug_hand_tilted",
            "scene_debug_wrong_side",
            "scene_debug_not_fully_in_view",
        }

        parts = [
            SYSTEM_PROMPT,
            f"Szene: {scene_name}.",
            "UNVERÄNDERLICHES SZENENZIEL:",
            goal,
            "",
            "AUFGABE:",
            "Erzeuge eine neue, natürliche deutsche Sprechfassung für genau diese Szene.",
            "Nutze ALLE folgenden Referenzsätze gemeinsam, um den gemeinsamen Inhalt "
            "sowie den typischen Stil der Szene zu erfassen.",
            "Die Referenzsätze sind Beispiele und keine Auswahlmöglichkeiten.",
            "Übernimm den gemeinsamen Sinn und alle für diese Szene notwendigen Handlungsdetails.",
            "Kopiere keinen Referenzsatz wörtlich und bilde auch keine nur leicht veränderte Kopie.",
            "Variiere Satzbau und Wortwahl, aber nicht die Handlung oder ihre Bedeutung.",
            "Das unveränderliche Szenenziel hat Vorrang, falls eine Referenz unklar oder widersprüchlich ist.",
            "Schreibe möglichst kurz und gut sprechbar. Gib genau eine Sprechfassung aus.",
            "Erfinde keine zusätzlichen Handlungen, Gegenstände, Beobachtungen oder Ratschläge.",
            "",
            "REFERENZBEISPIELE:",
        ]

        for index, example in enumerate(references, start=1):
            parts.append(f"{index}. {example}")

        if scene_name in debug_scenes:
            parts.extend([
                "",
                "STRIKTE DEBUG-AUSGABEREGEL:",
                "Die gesamte Ausgabe besteht aus genau EINEM kurzen Satz.",
                "Nenne nur den aktuellen Fehler und die unmittelbar notwendige Korrektur.",
                "Die Handlungsanweisung muss sofort am Satzanfang stehen.",
                "Keine mystische Ausschmückung, keine zusätzliche Erklärung, "
                "keine Wiederholung und kein weiterer Satz.",
            ])

        if recent_outputs:
            parts.extend([
                "",
                "KÜRZLICH VERWENDETE FORMULIERUNGEN – BITTE VERMEIDEN:",
                "Wiederhole diese Sätze nicht und erzeuge keine nahezu identische Variante:",
            ])
            for index, previous in enumerate(recent_outputs, start=1):
                parts.append(f"{index}. {previous}")

        # Szene-spezifische Zusatzregeln aus dem bisherigen Builder bleiben erhalten.
        extra_rules = {
            "scene_1_welcome": (
                "Erwähne keinen Willkommensraum. Die Hexe deutet die Zeichen; "
                "die Person soll ihr Schicksal nicht selbst anschauen. "
                "Halte das Willkommen kurz und erwähne noch nicht die Hand."
                "Sprich nicht über ein Spiegel oder, dass etwas gepsiegelt wird."
                "Halte dich kurz, mit maximal 3 Sätzen."
            ),
            "scene_2_seated": (
                "Halte diese Einleitung nach dem Setzen kurz. Maximal 3 Sätze."
                "Erwähne noch nicht, dass die Person etwas mit dem Stein tun soll. "
                "Rede nicht über die Handfläche; die Hand an sich darf erwähnt werden."
                "Animiere die Person zur Ruhe zu kommen."
            ),
            "scene_3_intro": (
                "Es geht ausschließlich um die Hand der Person vor dir, nicht um deine eigene. "
                "Bewahre die Anweisung, die Hand vollständig in den Stein zu legen."
                "Halte dich kurz, maximal 3 Sätze."
            ),
            "scene_debug_gaslight": (
                "Bewahre die angegebene Handseite. Mache in vollständigen Sätzen deutlich, "
                "dass die andere Hand gebraucht wird."
            ),
            "scene_5_handscan": (
                "Die Hexe sieht die Hand und erkennt die Zeichen. "
                "Sage nicht, dass die Person selbst ihre Hand oder ihr Schicksal sieht. "
                "Bewahre die Anweisung zum Stillhalten."
                "Gib dich kurz, maximal 2 Sätze."
            ),
            "scene_7_handscan_done": (
                "Das Lesen der Hand ist abgeschlossen. Die Person darf ihre Hand jetzt aus dem Stein nehmen. "
                "Fordere sie nicht erneut zum Hineinlegen oder Stillhalten auf. "
                "Sage nur einmal, dass die Hand entnommen werden soll."
                "Gib dich kurz, maximal 2 Sätze."
            ),
            "scene_9_outro": (
                "Beende die Begegnung persönlich und ruhig. "
                "Eröffne keine neue Analyse und ergänze keinen weiteren Ausgleichstipp."
            ),
            "scene_debug_hand_pulled_away": (
                "Höchstens EIN kurzer Satz. Sage direkt, dass die Person ihre Hand "
                "wieder vollständig in den Stein legen und ruhig halten soll. "
                "Keine Begrüßung, keine Einleitung und kein Nachsatz."
            ),
            "scene_debug_hand_tilted": (
                "Höchstens EIN kurzer Satz. Fordere die Person direkt auf, ihre Hand "
                "gerade auszurichten. Keine Begrüßung, keine Einleitung und kein Nachsatz."
            ),
            "scene_debug_wrong_side": (
                "Höchstens EIN kurzer Satz. Fordere die Person direkt auf, ihre Handfläche "
                "zu zeigen. Keine Begrüßung, keine Einleitung und kein Nachsatz."
            ),
            "scene_debug_not_fully_in_view": (
                "Höchstens EIN kurzer Satz. Fordere die Person direkt auf, ihre Hand "
                "vollständig in den vorgesehenen Bereich des Steins zu legen. "
                "Keine Begrüßung, keine Einleitung und kein Nachsatz."
            ),
        }.get(scene_name)

        if extra_rules:
            parts.extend(["", "ZUSÄTZLICHE SZENENREGELN:", extra_rules])

        parts.extend([
            "",
            "AUSGABE:",
            "Nur die fertige deutsche Sprechfassung. Keine Überschrift, keine Erklärung, "
            "keine Varianten und keine Regieanweisung.",
        ])
        return "\n".join(parts)

    @staticmethod
    def _load_scenes() -> dict:
        try:
            package = json.loads(PACKAGE_PATH.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("The content package is not valid: %s", PACKAGE_PATH)
            return {}
        return package.get("scenes", {})
