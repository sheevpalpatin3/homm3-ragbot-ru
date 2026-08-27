from h3rag.generate.answer import REFUSAL_RE, source_label
from h3rag.pipeline import make_assistant

import argparse


def print_result_retrieve(retrieve_res):
    for place, (score, payload) in enumerate(retrieve_res, 1):
        snippet = payload['text'][:100].replace('\n', ' ')
        print(f"{place} | {score:.3f} | chunk={payload['chunk_id']} | {source_label(payload)} | text={snippet}")


def print_result_generator(generator_res):
    hits = generator_res["hits"]
    if generator_res["gated"]:
        print("\n\nОтказ без вызова модели: ни один фрагмент не прошёл порог реранкера (refuse_below)\n")
    else:
        usage = generator_res["usage"]
        model = f"Модель: {generator_res['model']}"
        usage_text = (f"Использовано токенов: input={usage['input_tokens']}, output={usage['output_tokens']}, "
                      f"cache_creating={usage['cache_creation_input_tokens']}")
        time_to_answer = f"Время ответа: {generator_res['ms'] / 1000:.2f}с"
        print("\n\n" + model + " | " + usage_text + " | " + time_to_answer + "\n\n")
    second = generator_res["second"]
    if second:
        print(f"Первый ответ — отказ:\n{second['first_answer']}\n\nВторой шанс"
              + (f": поиск «{second['query']}»" if second["query"] else "")
              + f", новые источники {len(hits) - len(second['added']) + 1}–{len(hits)}, "
              f"{(second['retrieve_ms'] + second['gen']['ms']) / 1000:.2f}с\n")
    answer = REFUSAL_RE.sub("Нет ответа в источниках.", generator_res["answer"].strip(), count=1)
    print("Ответ:\n" + answer)
    if generator_res["citations"]:
        print("\nИсточники:")
        for n in generator_res["citations"]:
            payload = hits[n - 1][1]
            print(f"[{n}] {source_label(payload)}" + (f" — {payload['url']}" if payload.get("url") else ""))
    if generator_res["quotes"]:
        print("\nЦитаты:")
        for q in generator_res["quotes"]:
            print(f"[{q['n']}] «{q['text']}»" + ("" if q["found"] else " — в источнике дословно не найдена"))
    if generator_res["invalid_citations"]:
        print(f"Ссылки на несуществующие источники: {generator_res['invalid_citations']}")


def main():
    parser = argparse.ArgumentParser(description="...")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--variant", help="chunking variant (default: active in configs/chunking.yaml)")
    parser.add_argument("--mode", help="dense | sparse | hybrid (default: configs/retrieval.yaml)")
    parser.add_argument("--analyzer", help="BM25 analyzer: snowball | morph | spacy")
    parser.add_argument("--entities", action="store_true", default=None, help="hybrid: lists per named entity")
    parser.add_argument("--reranker", help="none | a reranker of configs/models.yaml")
    parser.add_argument("--rerank-depth", type=int, help="how many candidates the reranker reads")
    parser.add_argument("--rerank-weight", type=float, help="the retriever's vote next to the reranker's (0: none)")
    parser.add_argument("--version", help="SoD | HotA | any (default: the version the question names, if any)")
    args = parser.parse_args()

    question = args.question

    # the same retrieval, gate and generator make eval-answers measures; top_k None = configs/retrieval.yaml
    assistant = make_assistant(args.variant, args.top_k, mode=args.mode, analyzer=args.analyzer,
                               entities=args.entities, reranker=args.reranker, rerank_depth=args.rerank_depth,
                               rerank_weight=args.rerank_weight)
    context = assistant.retrieve(question, version=args.version)

    print(question)
    if context["version"]:
        print(f"версия: {context['version']}")
    print_result_retrieve(context["hits"][:assistant.k])
    if getattr(assistant.retriever, "last_ms", None):
        print("время: " + ", ".join(f"{step} {ms:.0f} мс" for step, ms in assistant.retriever.last_ms.items()))

    if not args.retrieve_only:
        res = assistant.respond(question, context)
        if res["second"]:
            print("\nИсточники второго шанса:")
            print_result_retrieve(res["hits"])
        print_result_generator(res)


if __name__ == "__main__":
    main()
