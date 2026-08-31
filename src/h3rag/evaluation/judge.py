"""An LLM judge for answers: faithfulness to the sources, correctness against the reference, version mixing.

Code checks what code can (citations, the refusal marker); the judge reads
meaning: is every claim backed by the sources, does the answer agree with the
expert's reference, does it give one version's rule for another. Its reply is
JSON in a code block, validated here; an invalid reply is asked once more.
"""
import json
import re

VERDICTS = ("correct", "partial", "incorrect")
JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def judge_message(question, context, answer, reference, version=None, other_reference=None):
    parts = [f"Question: {question}"]
    if version:
        parts.append(f"Asked version: {version}")
    parts += ["Sources the assistant saw:", context or "(none)", "Assistant's answer:", answer,
              "Reference answer (expert):", reference]
    if other_reference:
        parts.append(f"The other version's rule (reference): {other_reference}")
    return "\n\n".join(parts)


def parse_verdict(text):
    """The judge's JSON as {"faithful", "unsupported", "correct", "mixes_versions", "declines", "comment"}."""
    m = JSON_RE.search(text or "") or re.search(r"(\{.*\})", text or "", re.DOTALL)
    if not m:
        raise ValueError("no JSON object in the reply")
    data = json.loads(m.group(1))
    if not isinstance(data.get("faithful"), bool) or not isinstance(data.get("declines"), bool):
        raise ValueError("faithful and declines must be true or false")
    if data.get("correct") not in VERDICTS:
        raise ValueError(f"correct must be one of {', '.join(VERDICTS)}")
    if data.get("mixes_versions") not in (True, False, None):
        raise ValueError("mixes_versions must be true, false or null")
    unsupported = data.get("unsupported") or []
    if not isinstance(unsupported, list):
        raise ValueError("unsupported must be a list")
    return {"faithful": data["faithful"], "unsupported": [str(x) for x in unsupported], "correct": data["correct"],
            "mixes_versions": data["mixes_versions"], "declines": data["declines"],
            "comment": str(data.get("comment") or "")}


class Judge:
    def __init__(self, llm, system_prompt):
        self.llm = llm
        self.system_prompt = system_prompt

    def grade(self, question, context, answer, reference, version=None, other_reference=None):
        user = judge_message(question, context, answer, reference, version, other_reference)
        usage, error = [], None
        for attempt in (0, 1):
            res = self.llm.complete(self.system_prompt, user, attempt)
            usage.append({"usage": res["usage"], "cached": res["cached"], "ms": res["ms"]})
            try:
                return {**parse_verdict(res["text"]), "calls": usage}
            except (ValueError, json.JSONDecodeError) as e:
                error = f"{e}: {res['text'][:200]}"
        return {"error": error, "calls": usage}
