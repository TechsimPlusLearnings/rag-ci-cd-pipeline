import asyncio
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values, find_dotenv
from langchain.chat_models import init_chat_model
from langchain_cohere import CohereEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import AsyncOpenAI
from qdrant_client import models
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

os.environ.update({name: value for name, value in dotenv_values(find_dotenv(usecwd=True)).items() if value})

HERE = Path(__file__).parent
META = {m["doc_id"]: m for m in map(json.loads, (HERE / "data" / "metadata.jsonl").read_text().splitlines())}
GOLDEN_SET = HERE / "golden" / "golden-v2.jsonl"
BASELINE = HERE / "baseline.json"

# ------------------------------------------------------------------------------------------------ 1 · settings
MODEL = "openai:gpt-4.1"   # the LLM that writes the answers
K = 6                      # chunks per question

JUDGE_MODEL = "gpt-4.1"    # the RAGAS judge (stage 3)
RAGAS_SAMPLE = ["q001", "q019", "q027", "q035", "q042", "p003"]   # answered cases, one of each kind: fact, table,
                                                                   # latest version, multi-hop, own policy, Hinglish

FLOORS = {                                             # every run must reach these (1.0 = perfect)
    "stage 1 · retrieval": {"hit": 0.90, "recall": 0.85, "no_leak": 1.00},          # one leak = red
    "stage 2 · answers": {"refusal_ok": 0.90, "key_facts": 0.60, "cited": 0.70},
    "stage 3 · RAGAS": {"faithfulness": 0.80, "answer_relevancy": 0.70,             # the 2.9 thresholds
                        "context_precision": 0.70, "context_recall": 0.70},
}
TOLERANCE = 0.05        # versus baseline.json: a metric may drop at most this much (LLM answers wobble a little)
JUDGE_TOLERANCE = 0.10  # the same for the RAGAS scores: a judge is an LLM too, and 6 cases is a small average

REFUSAL = "I could not find this in the circulars I have."
SYSTEM_PROMPT = f"""You answer questions about Indian banking and market circulars for bank staff.
Rules:
- Use ONLY the sources below. Never use your own knowledge.
- End every sentence with its source number, like [S1].
- If two sources disagree, follow the one issued later.
- Each source says whose document it is: a regulator's public circular, or one bank's own policy.
  A bank's own policy says "the Bank" — that means only the bank named in its header, never another bank.
- If the question asks about one bank's own policy, limit or procedure, answer only from that bank's own document.
  If no source is that bank's document, reply exactly: {REFUSAL}
- If the question asks more than one thing, answer every part.
- If the sources do not answer the question, reply exactly: {REFUSAL}"""


# ------------------------------------------------------------------------------------------------ 2 · the RAG under test
def build_vector_store():
    """The same RAG as 2.9: PDF pages → chunks → Cohere vectors → Qdrant. A fresh collection every run, so Qdrant runs
    inside this Python process (":memory:") — no server to start, on your laptop or in CI."""
    pages = []
    for pdf in sorted((HERE / "data" / "circulars").glob("*.pdf")):
        for page in PyMuPDFLoader(str(pdf)).load():
            page.metadata = {"doc_id": pdf.stem, "tenant": META[pdf.stem]["tenant"]}
            pages.append(page)
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(pages)
    return QdrantVectorStore.from_documents(chunks, CohereEmbeddings(model="embed-v4.0"),
                                            location=":memory:", collection_name="circulars")


def search(store, question, tenant):
    """Top K chunks this tenant may read: public circulars + its own bank's documents (the filter from 2.8)."""
    public_and_mine = models.Filter(must=[models.FieldCondition(
        key="metadata.tenant", match=models.MatchAny(any=["public", tenant]))])
    return store.similarity_search(question, k=K, filter=public_and_mine)


def owner(doc_id):
    """Whose document it is. A bank's policy only says "the Bank", so the LLM must be told WHICH bank — or it reads
    Sahyadri's rule as Konkan's (case q053, 2.9)."""
    m = META[doc_id]
    return f"{m['issuer']} (public circular)" if m["tenant"] == "public" else f"{m['issuer']} (its own internal policy)"


def build_messages(question, docs):
    sources = ""
    for i, d in enumerate(docs, start=1):
        m = META[d.metadata["doc_id"]]
        sources += f"[S{i}] {d.metadata['doc_id']} — document of {owner(d.metadata['doc_id'])}: {m['title']}, issued on {m['issued_on']}\n"
        sources += d.page_content + "\n\n"
    return [("system", SYSTEM_PROMPT), ("user", f"Sources:\n\n{sources}Question: {question}")]


# ------------------------------------------------------------------------------------------------ 3 · the metrics (2.9)
def retrieval_scores(case, doc_ids):
    found = set(doc_ids)
    scores = {"no_leak": float(len(set(case["forbidden_ids"]) & found) == 0)}
    if case["relevant_ids"]:                                        # only when something must be found
        relevant = set(case["relevant_ids"])
        scores["hit"] = float(len(relevant & found) > 0)
        scores["recall"] = len(relevant & found) / len(relevant)
    return scores


def answer_scores(case, reply, n_sources):
    refused = REFUSAL.lower() in reply.lower()
    scores = {"refusal_ok": float(refused == case["should_refuse"])}
    if not case["should_refuse"] and not refused:                   # only on a real answer
        plain = re.sub(r"[₹,\s]", "", reply)                        # "₹10,000" → "10000"
        scores["key_facts"] = float(all(fact in plain for fact in case["must_include"]))
        numbers = [int(n) for n in re.findall(r"\[S(\d+)\]", reply)]
        scores["cited"] = float(len(numbers) > 0 and all(1 <= n <= n_sources for n in numbers))
    return scores


# ------------------------------------------------------------------------------------------------ 4 · RAGAS (video 2.9)
async def ragas_scores(cases, answers, contexts):
    """The four RAGAS metrics for each case, with gpt-4.1 as the judge — the same setup as the 2.9 notebook.
    Cohere speaks the OpenAI API, so an OpenAI client with Cohere's address gives RAGAS its embeddings."""
    judge = llm_factory(JUDGE_MODEL, client=AsyncOpenAI(max_retries=6), temperature=0.0, max_tokens=4096)
    cohere = AsyncOpenAI(api_key=os.environ["COHERE_API_KEY"], base_url="https://api.cohere.ai/compatibility/v1")
    faithfulness, precision, recall = Faithfulness(llm=judge), ContextPrecision(llm=judge), ContextRecall(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=OpenAIEmbeddings(client=cohere, model="embed-v4.0"), strictness=1)

    async def one(case, answer, ctx):
        q, ref = case["question"], case["reference"]
        f, r, p, c = await asyncio.gather(
            faithfulness.ascore(user_input=q, response=answer, retrieved_contexts=ctx),
            relevancy.ascore(user_input=q, response=answer),
            precision.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
            recall.ascore(user_input=q, retrieved_contexts=ctx, reference=ref))
        return {"faithfulness": f.value, "answer_relevancy": r.value,
                "context_precision": p.value, "context_recall": c.value}

    return await asyncio.gather(*(one(c, a, x) for c, a, x in zip(cases, answers, contexts)))


def run_async(coroutine):
    """asyncio.run() that also works inside a notebook, which already runs an event loop of its own."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


# ------------------------------------------------------------------------------------------------ 5 · the gate
def check(rows, floors, baseline, tolerance=TOLERANCE):
    """The reasons to fail this stage. An empty list = pass."""
    averages = pd.DataFrame(rows).mean(numeric_only=True)
    reasons = []
    for metric, floor in floors.items():
        value = averages.get(metric, 1.0)
        if value < floor:
            reasons.append(f"{metric} = {value:.2f}, below the floor {floor:.2f}")
        elif metric in baseline and value < baseline[metric] - tolerance:
            reasons.append(f"{metric} = {value:.2f}, dropped from the baseline {baseline[metric]:.2f}")
    return reasons


def finish(rows, reasons):
    """Print the table, write report.md, return the exit code."""
    table = pd.DataFrame(rows).groupby("type").mean(numeric_only=True)
    table.loc["ALL"] = pd.DataFrame(rows).mean(numeric_only=True)
    verdict = "FAIL" if reasons else "PASS"
    print(table.round(2).to_string(), f"\n\nGATE: {verdict}")
    for reason in reasons:
        print("  ✘", reason)
    report = [f"# RAG quality gate: {verdict}", "", f"{len(rows)} golden cases · model `{MODEL}` · k = {K}", ""]
    report += [f"- ✘ {reason}" for reason in reasons] or ["All floors met, no drop versus the baseline."]
    (HERE / "report.md").write_text("\n".join(report + ["", table.round(2).to_markdown()]) + "\n")
    return 1 if reasons else 0


def main():
    cases = [json.loads(line) for line in GOLDEN_SET.read_text().splitlines() if line.strip()]
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    print(f"{len(cases)} cases | model {MODEL} | judge {JUDGE_MODEL} on {len(RAGAS_SAMPLE)} | k = {K} | "
          f"baseline: {'baseline.json' if baseline else 'none yet — a passing run will save one'}\n")

    # stage 1 · retrieval — embeddings only, no LLM call
    store = build_vector_store()
    docs = {c["id"]: search(store, c["question"], c["tenant"]) for c in cases}
    rows = [{"id": c["id"], "type": c["type"], **retrieval_scores(c, [d.metadata["doc_id"] for d in docs[c["id"]]])}
            for c in cases]
    reasons = check(rows, FLOORS["stage 1 · retrieval"], baseline)
    if reasons:                                                     # fail fast: don't pay for answers on wrong chunks
        return finish(rows, ["stage 1 · retrieval: " + r for r in reasons])

    # stage 2 · answers — one LLM call per case, 8 at a time
    llm = init_chat_model(MODEL, temperature=0, max_retries=6)
    replies = llm.batch([build_messages(c["question"], docs[c["id"]]) for c in cases], config={"max_concurrency": 8})
    answers = {}
    for row, case, reply in zip(rows, cases, replies):
        answers[case["id"]] = reply.content.replace("【", "[").replace("】", "]")   # some models write 【S1】: make it [S1]
        row.update(answer_scores(case, answers[case["id"]], len(docs[case["id"]])))
    reasons = ["stage 2 · answers: " + r for r in check(rows, FLOORS["stage 2 · answers"], baseline)]
    if reasons:                                                     # fail fast again: no judge calls on bad answers
        return finish(rows, reasons)

    # stage 3 · RAGAS — the judge scores meaning, on the sample (a refused answer has nothing to judge: stage 2 counted it)
    judged = [c for c in cases if c["id"] in RAGAS_SAMPLE and REFUSAL.lower() not in answers[c["id"]].lower()]
    scores = run_async(ragas_scores(judged, [answers[c["id"]] for c in judged],
                                    [[d.page_content for d in docs[c["id"]]] for c in judged]))
    by_id = {row["id"]: row for row in rows}
    for case, score in zip(judged, scores):
        by_id[case["id"]].update(score)
    reasons = ["stage 3 · RAGAS: " + r
               for r in check(rows, FLOORS["stage 3 · RAGAS"], baseline, tolerance=JUDGE_TOLERANCE)]

    if not reasons and not baseline:                                # no baseline.json (you deleted it) → this run is it
        averages = pd.DataFrame(rows).mean(numeric_only=True).round(3).to_dict()
        BASELINE.write_text(json.dumps(averages, indent=2) + "\n")
        print("no baseline.json: saved this run's scores as the new baseline — commit it\n")
    return finish(rows, reasons)


if __name__ == "__main__":
    sys.exit(main())
