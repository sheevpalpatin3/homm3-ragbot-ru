"""Answers from retrieved chunks: numbered sources in, quotes and an answer with [n] citations out.

The model sees the chunks as numbered sources, each headed by its page or HotA
section and its versions, plus the version the question asks about. It
first copies the phrases its answer rests on into <quotes>, each
after its source number, and then answers in <answer>: source numbers after
every fact, or NO_ANSWER on the first line when the sources do not hold the
answer. Quotes, citations and refusals are then read by code (`parse_answer`),
not by asking a model: a quote is found when its words stand in its source in
the same order, a citation is checkable when its number is one of the sources
and that source has a page or a URL. A reply without the tags (an older
prompt) is all answer, without quotes. With `cut_versions`
a source loses the other version's text before the model reads it, when the
question's version is known (h3rag.generate.versions).
"""
import re

from h3rag.generate.versions import cut_version
from h3rag.retrieve.hybrid import query_language

REFUSAL = "NO_ANSWER"
CORPUS_LANGUAGE = "ru"  # FizMiG; the HotA documentation is in both
ANSWER_LANGUAGE = {"ru": "русский", "en": "английский (переводи источники в ответе, но не в цитатах)"}
REFUSAL_RE = re.compile(r"^\W*NO[_ ]ANSWER\b", re.IGNORECASE)
CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
QUOTES_RE = re.compile(r"<quotes>(.*?)(?:</quotes>|(?=<answer>)|\Z)", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)(?:</answer>|\Z)", re.DOTALL | re.IGNORECASE)
QUOTE_LINE_RE = re.compile(r"^\W*?\[(\d+)[^\]]*\]\W*?(\w.*|[«“\"].*)$")
QUOTED_RE = re.compile(r"«((?:[^«»]|«[^«»]*»)*)»|“([^”]*)”|\"([^\"]*)\"")
GAP_RE = re.compile(r"…|\.\.\.")
WORD_RE = re.compile(r"\w+")


def source_label(payload):
    """How a fragment is cited: a FizMiG page, or a section of the HotA documentation."""
    if payload.get("page"):
        return f"стр. {payload['page']}"
    return f"HotA: {payload.get('title', payload['doc_id'])}"


def source_header(number, payload):
    versions = ", ".join(payload.get("versions") or []) or "—"
    return f"[{number}] {source_label(payload)} · версии: {versions}"


def source_texts(hits, cut=None):
    """The texts of the sources as the model reads them: with `cut` (a version), without the other version's."""
    return [cut_version(payload["text"], cut).strip() for _, payload in hits]


def context_text(hits, cut=None, start=1):
    """The numbered sources the model answers from (and the judge checks against); with `cut` (a version),
    each without the text of the other version. Numbered from `start`: the agent's search goes on from the last."""
    return "\n\n".join(f"{source_header(i, payload)}\n{text}"
                       for i, ((_, payload), text) in enumerate(zip(hits, source_texts(hits, cut)), start))


def user_message(question, hits, version=None, cut=False):
    """The sources, the asked version, the answer language and the question.

    A question in another language than the corpus gets its answer language named
    by code: the system prompt says "answer in the language of the question", yet
    with Russian sources an English question got a Russian answer or refusal
    16 times in 157. A Russian question gets no such line.
    With `cut`, the sources lose the other version's text (the version known).
    """
    parts = ["Источники:", context_text(hits, version if cut else None)]
    if version:
        parts.append(f"Версия игры, о которой спрашивают: {version}")
    lang = query_language(question)
    if lang != CORPUS_LANGUAGE:
        parts.append(f"Язык ответа: {ANSWER_LANGUAGE[lang]}")
    parts.append(f"Вопрос: {question}")
    return "\n\n".join(parts)


def _numbers(group):
    """'2, 3' -> [2, 3]; '2-4' -> [2, 3, 4]."""
    out = []
    for part in re.split(r"\s*[,;]\s*", group):
        bounds = re.split(r"\s*[–-]\s*", part)
        if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit() and int(bounds[0]) <= int(bounds[1]):
            out += list(range(int(bounds[0]), int(bounds[1]) + 1))
        elif part.isdigit():
            out.append(int(part))
    return out


def split_reply(text):
    """(the <quotes> block, the answer) of a reply: the answer is the text of <answer>, or without that tag what
    is left after the quotes; a reply without tags is all answer."""
    text = text or ""
    quotes, answer = QUOTES_RE.search(text), ANSWER_RE.search(text)
    if answer:
        return (quotes.group(1) if quotes else ""), answer.group(1).strip()
    if quotes:
        return quotes.group(1), (text[:quotes.start()] + text[quotes.end():]).strip()
    return "", text.strip()


def read_quotes(block):
    """[(n, phrase)] of a <quotes> block: lines "[n] «phrase»"; a line may hold more than one phrase in quotes."""
    out = []
    for line in block.splitlines():
        m = QUOTE_LINE_RE.match(line.strip())
        if not m:
            continue
        phrases = [next(g for g in q.groups() if g is not None) for q in QUOTED_RE.finditer(m.group(2))]
        out += [(int(m.group(1)), p.strip()) for p in phrases or [m.group(2).strip(" «»“”\"")] if p.strip()]
    return out


def words(text):
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def quoted(phrase, source):
    """Whether the phrase stands in the source word for word, case, punctuation and markup aside; "…" in it
    may skip words of the source."""
    text, at = f" {' '.join(words(source))} ", 0
    parts = [" ".join(words(part)) for part in GAP_RE.split(phrase)]
    parts = [part for part in parts if part]
    for part in parts:
        found = text.find(f" {part} ", at)
        if found < 0:
            return False
        at = found + len(part) + 1
    return bool(parts)


def missing(answer):
    """The model's sentence on what the sources lack: the first line with words after the NO_ANSWER marker
    ("NO_ANSWER;" and "**NO_ANSWER**:" too); None without one."""
    rest = REFUSAL_RE.sub("", answer.strip(), count=1)
    lines = [re.sub(r"^\W+", "", line).strip() for line in rest.split("\n")]
    return next((line for line in lines if line), None)


def parse_answer(text, n_sources, sources=None):
    """{"answer", "refusal", "citations" (valid source numbers, sorted), "invalid_citations",
    "quotes": [{"n", "text", "found"}]} of a reply. Citations and the refusal marker are read in the answer, not
    in the quotes; `sources`, the texts the model read, are where a quote is looked up."""
    block, answer = split_reply(text)
    cited = [n for m in CITATION_RE.finditer(answer) for n in _numbers(m.group(1))]
    quotes = [{"n": n, "text": phrase,
               "found": bool(sources) and 1 <= n <= n_sources and quoted(phrase, sources[n - 1])}
              for n, phrase in read_quotes(block)]
    return {"answer": answer, "refusal": bool(REFUSAL_RE.match(answer)),
            "citations": sorted({n for n in cited if 1 <= n <= n_sources}),
            "invalid_citations": sorted({n for n in cited if not 1 <= n <= n_sources}), "quotes": quotes}


def checkable(payload):
    """A source a reader can open: a FizMiG page or a HotA documentation URL."""
    return bool(payload.get("page") or payload.get("url"))


def read_reply(res, hits, cut=None):
    """The call's dict with its reply read by code over the sources it answered from (`cut`: the version they
    were cut to). A reply the model did not finish is never a NO_ANSWER refusal."""
    parsed = parse_answer(res["text"], len(hits), source_texts(hits, cut))
    if res["stop_reason"] in ("max_tokens", "refusal"):
        note = "Ответ модели не полон" if res["stop_reason"] == "max_tokens" else "Модель отказалась отвечать"
        parsed = {**parsed, "answer": f"{note}\n\n{parsed['answer'] or res['text']}", "refusal": False}
    return {**res, **parsed, "checkable": any(checkable(hits[n - 1][1]) for n in parsed["citations"])}


class Generator:
    def __init__(self, llm, system_prompt, cut_versions=False):
        self.llm = llm
        self.system_prompt = system_prompt
        self.cut_versions = cut_versions

    def context(self, hits, version=None):
        """The sources as this generator shows them (the judge reads the same)."""
        return context_text(hits, version if self.cut_versions else None)

    def answer(self, question, hits, version=None):
        res = self.llm.complete(self.system_prompt, user_message(question, hits, version, self.cut_versions))
        return read_reply(res, hits, version if self.cut_versions else None)
