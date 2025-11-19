import os
import json
import argparse
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict
import time

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.schema import Document

nltk.download("punkt", quiet=True)

SMOOTHING_FUNC = SmoothingFunction().method1


def load_corpus_texts(directory_path: str) -> Dict[str, str]:
    document_map = {}
    corpus_path = Path(directory_path)
    
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {directory_path}")
    
    for file_path in sorted(corpus_path.glob("*.txt")):
        file_name = file_path.name
        with file_path.open("r", encoding="utf-8") as file_handle:
            document_map[file_name] = file_handle.read()
    
    print(f"Loaded {len(document_map)} documents from corpus.")
    return document_map


def load_test_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        dataset = json.load(file_handle)
    if isinstance(dataset, dict) and "test_questions" in dataset:
        dataset = dataset["test_questions"]
    
    print(f"Loaded {len(dataset)} test QA pairs.")
    return dataset


def chunk_documents(document_map: Dict[str,str], min_length: int, max_length: int, split_token: str = "\n\n") -> List[Dict[str,Any]]:
    chunk_list = []
    
    for file_name, content in document_map.items():
        paragraph_list = [p.strip() for p in content.split(split_token) if p.strip()]
        buffer = ""
        chunk_index = 0
        
        for paragraph in paragraph_list:
            if not buffer:
                buffer = paragraph
            else:
                buffer = buffer + split_token + paragraph
            
            if len(buffer) >= min_length:
                if len(buffer) > max_length:
                    sentence_list = nltk.sent_tokenize(buffer)
                    temp_buffer = ""
                    
                    for sentence in sentence_list:
                        if len(temp_buffer) + len(sentence) < max_length:
                            temp_buffer = (temp_buffer + " " + sentence).strip()
                        else:
                            if len(temp_buffer) >= min_length:
                                chunk_list.append({"doc_id": file_name, "chunk_id": f"{file_name}:{chunk_index}", "text": temp_buffer})
                                chunk_index += 1
                                temp_buffer = sentence
                            else:
                                chunk_list.append({"doc_id": file_name, "chunk_id": f"{file_name}:{chunk_index}", "text": temp_buffer + " " + sentence})
                                chunk_index += 1
                                temp_buffer = ""
                    
                    if temp_buffer:
                        chunk_list.append({"doc_id": file_name, "chunk_id": f"{file_name}:{chunk_index}", "text": temp_buffer})
                        chunk_index += 1
                    buffer = ""
                else:
                    chunk_list.append({"doc_id": file_name, "chunk_id": f"{file_name}:{chunk_index}", "text": buffer})
                    chunk_index += 1
                    buffer = ""
        
        if buffer:
            chunk_list.append({"doc_id": file_name, "chunk_id": f"{file_name}:{chunk_index}", "text": buffer})
    
    print(f"Created {len(chunk_list)} chunks (min={min_length}, max={max_length}).")
    return chunk_list


def build_vectorstore(chunk_list: List[Dict[str,Any]], model_name: str, storage_path: str):
    documents = [
        Document(
            page_content=item["text"],
            metadata={"chunk_id": item["chunk_id"], "doc_id": item["doc_id"]}
        )
        for item in chunk_list
    ]

    embedding_model = HuggingFaceEmbeddings(model_name=model_name)
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=storage_path
    )

    vector_db.persist()

    return vector_db, embedding_model


def retrieve_top_k(vector_db, query: str, k: int = 5) -> List[Dict[str,Any]]:
    retrieval_engine = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    document_list = retrieval_engine.get_relevant_documents(query)
    output_list = []
    
    for doc in document_list:
        meta_info = getattr(doc, "metadata", {}) if hasattr(doc, "metadata") else doc.get("metadata", {})
        output_list.append({
            "chunk_id": meta_info.get("chunk_id"),
            "doc_id": meta_info.get("doc_id"),
            "text": doc.page_content if hasattr(doc, "page_content") else doc.get("page_content", ""),
            "score": getattr(doc, "score", None)
        })
    
    return output_list


def hit_and_rank_metrics(retrieved_list: List[Dict[str,Any]], ground_truth: str, source_doc: str = None) -> Tuple[int,float,float]:
    is_hit = 0
    reciprocal_rank = 0.0
    matching_count = 0
    
    for position, result in enumerate(retrieved_list, start=1):
        is_matched = False
        
        if source_doc and result.get("doc_id") == source_doc:
            is_matched = True
        elif ground_truth and ground_truth.strip() and ground_truth.strip().lower() in result.get("text", "").lower():
            is_matched = True
        
        if is_matched:
            matching_count += 1
            if is_hit == 0:
                is_hit = 1
                reciprocal_rank = 1.0 / position
    
    precision_value = matching_count / max(1, len(retrieved_list))
    return is_hit, reciprocal_rank, precision_value


def compute_cosine_similarity_from_embeddings(embed_model, first_text: str, second_text: str) -> float:
    try:
        vector_a = np.array(embed_model.embed_query(first_text)).reshape(1, -1)
        vector_b = np.array(embed_model.embed_query(second_text)).reshape(1, -1)
    except Exception:
        vector_a = np.array(embed_model.embed_documents([first_text]))[0].reshape(1, -1)
        vector_b = np.array(embed_model.embed_documents([second_text]))[0].reshape(1, -1)
    
    similarity_score = float(cosine_similarity(vector_a, vector_b)[0,0])
    return similarity_score


def rouge_l_score(ground_truth: str, generated: str) -> float:
    scoring_engine = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    result = scoring_engine.score(ground_truth, generated)
    return result["rougeL"].fmeasure


def bleu_score(ground_truth: str, generated: str) -> float:
    reference_tokens = nltk.word_tokenize(ground_truth.lower())
    candidate_tokens = nltk.word_tokenize(generated.lower())
    
    score_value = sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=SMOOTHING_FUNC)

    
    return float(score_value)


def faithfulness_proxy(generated_text: str, context_texts: List[str]) -> float:
    token_list = nltk.word_tokenize(generated_text.lower())
    ngram_size = 3
    
    if len(token_list) < ngram_size:
        token_list = token_list
        ngram_size = 1
    
    ngram_list = [" ".join(token_list[i:i+ngram_size]) for i in range(len(token_list)-ngram_size+1)]
    
    if not ngram_list:
        return 0.0
    
    context_pool = " ".join(context_texts).lower()
    matched_count = sum(1 for gram in ngram_list if gram in context_pool)
    
    return float(matched_count / len(ngram_list))


def evaluate_for_chunk_setting(
    setting_name: str,
    chunk_list: List[Dict[str,Any]],
    model_name: str, 
    test_data: List[Dict[str,Any]],
    output_path: str,
    k: int = 5,
    storage_base: str = "./chroma_runs"
):
    print(f"\n=== Running evaluation for chunk setting: {setting_name} (chunks={len(chunk_list)}) ===")
    
    storage_dir = os.path.join(storage_base, setting_name.replace(" ", "_"))
    os.makedirs(storage_dir, exist_ok=True)
    
    vector_db, embed_model = build_vectorstore(chunk_list, model_name, storage_dir)
    retrieval_engine = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    language_model = Ollama(model="mistral")

    question_count = len(test_data)
    total_hits = 0
    total_mrr = 0.0
    total_precision = 0.0

    detailed_results = []

    for idx, question_obj in enumerate(test_data):
        if isinstance(question_obj, str):
            question_id = idx
            question_text = question_obj
            reference_answer = ""
            reference_source = None
        else:
            question_id = question_obj.get("id", idx)
            question_text = question_obj.get("question", "")
            reference_answer = question_obj.get("answer") or question_obj.get("ground_truth", "")
            reference_source = question_obj.get("source")
            if not reference_source:
                source_docs = question_obj.get("source_documents", [])
                reference_source = source_docs[0] if source_docs else None

        retrieved_results = retrieve_top_k(vector_db, question_text, k=k)
        hit_status, reciprocal_rank, precision = hit_and_rank_metrics(retrieved_results, reference_answer, reference_source)

        total_hits += hit_status
        total_mrr += reciprocal_rank
        total_precision += precision

        context_texts = [r["text"] for r in retrieved_results]
        combined_context = "\n\n".join(context_texts)
        
        query_prompt = (
            f"Context (sources separated by --):\n{combined_context}\n\n"
            f"Question: {question_text}\n\n"
            "Answer succinctly and only using the context above. If the answer is not present, reply with \"I don't know\"."
        )
        
        try:
            model_output = language_model(query_prompt)
            if isinstance(model_output, dict):
                generated_answer = model_output.get("text", str(model_output))
            else:
                generated_answer = str(model_output)
        except Exception as err:
            try:
                generated_answer = language_model.predict(query_prompt)
            except Exception:
                generated_answer = ""

        if reference_answer:
            rouge_score_value = rouge_l_score(reference_answer, generated_answer)
            bleu_score_value = bleu_score(reference_answer, generated_answer)
            
            try:
                similarity = compute_cosine_similarity_from_embeddings(embed_model, reference_answer, generated_answer)
            except Exception:
                similarity = 0.0
            
            faithfulness = faithfulness_proxy(generated_answer, context_texts)
        else:
            rouge_score_value = 0.0
            bleu_score_value = 0.0
            similarity = 0.0
            faithfulness = faithfulness_proxy(generated_answer, context_texts)

        detailed_results.append({
            "id": question_id,
            "question": question_text,
            "reference": reference_answer,
            "reference_doc": reference_source,
            "retrieved_top_k": retrieved_results,
            "retrieval_hit": hit_status,
            "reciprocal_rank": reciprocal_rank,
            "precision_at_k": precision,
            "generated_answer": generated_answer,
            "metrics": {
                "rouge_l": rouge_score_value,
                "bleu": bleu_score_value,
                "cosine_similarity": similarity,
                "faithfulness_proxy": faithfulness
            }
        })

    summary_metrics = {
        "chunk_setting": setting_name,
        "num_chunks": len(chunk_list),
        "questions": question_count,
        "hit_rate": total_hits / question_count,
        "mrr": total_mrr / question_count,
        "precision_at_k": total_precision / question_count,
        "avg_rouge_l": float(np.mean([r["metrics"]["rouge_l"] for r in detailed_results] or [0.0])),
        "avg_bleu": float(np.mean([r["metrics"]["bleu"] for r in detailed_results] or [0.0])),
        "avg_cosine_similarity": float(np.mean([r["metrics"]["cosine_similarity"] for r in detailed_results] or [0.0])),
        "avg_faithfulness_proxy": float(np.mean([r["metrics"]["faithfulness_proxy"] for r in detailed_results] or [0.0])),
    }

    return {"aggregated": summary_metrics, "per_question": detailed_results}


def main(arguments):
    corpus_path = arguments.corpus_dir
    test_path = arguments.test_dataset
    output_path = arguments.out_dir
    os.makedirs(output_path, exist_ok=True)

    document_map = load_corpus_texts(corpus_path)
    test_data = load_test_dataset(test_path)

    chunking_strategies = {
        "small_200_300": (200, 300),
        "medium_500_600": (500, 600),
        "large_800_1000": (800, 1000),
    }

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    evaluation_results = {}

    for strategy_name, (min_size, max_size) in chunking_strategies.items():
        chunk_list = chunk_documents(document_map, min_length=min_size, max_length=max_size)
        run_identifier = f"{strategy_name}_chunks_{len(chunk_list)}"
        
        result = evaluate_for_chunk_setting(run_identifier, chunk_list, model_name, test_data, output_path, k=arguments.k)
        evaluation_results[strategy_name] = result
        
        with open(os.path.join(output_path, f"test_results_{strategy_name}.json"), "w", encoding="utf-8") as file_handle:
            json.dump(result, file_handle, ensure_ascii=False, indent=2)

    combined_results_path = os.path.join(output_path, "test_results.json")
    with open(combined_results_path, "w", encoding="utf-8") as file_handle:
        json.dump(evaluation_results, file_handle, ensure_ascii=False, indent=2)
    
    print(f"\nSaved combined results to {combined_results_path}")

    report_lines = []
    report_lines.append("# Evaluation Analysis\n")
    
    for strategy_name, result in evaluation_results.items():
        summary = result["aggregated"]
        report_lines.append(f"## Chunk setting: {strategy_name}")
        report_lines.append(f"- Num chunks: {summary['num_chunks']}")
        report_lines.append(f"- Hit Rate: {summary['hit_rate']:.3f}")
        report_lines.append(f"- MRR: {summary['mrr']:.3f}")
        report_lines.append(f"- Precision@{arguments.k}: {summary['precision_at_k']:.3f}")
        report_lines.append(f"- Avg ROUGE-L: {summary['avg_rouge_l']:.3f}")
        report_lines.append(f"- Avg BLEU: {summary['avg_bleu']:.3f}")
        report_lines.append(f"- Avg CosineSim: {summary['avg_cosine_similarity']:.3f}")
        report_lines.append(f"- Avg Faithfulness proxy: {summary['avg_faithfulness_proxy']:.3f}")
        report_lines.append("\n")

    best_mrr_strategy = max(evaluation_results.items(), key=lambda x: x[1]["aggregated"]["mrr"])[0]
    best_rouge_strategy = max(evaluation_results.items(), key=lambda x: x[1]["aggregated"]["avg_rouge_l"])[0]
    
    report_lines.append(f"### Recommendation\n- Best by MRR: **{best_mrr_strategy}**\n- Best by ROUGE-L: **{best_rouge_strategy}**\n")
    report_lines.append("\n### Notes and common failure modes\n- Short chunks sometimes lose wider context -> lower factual accuracy for multi-sentence answers.\n- Very large chunks increase retrieval noise (irrelevant sentences) and slow retrieval/embedding.\n- Hallucination proxy: when faithfulness_proxy is low but BLEU/ROUGE are non-zero, model may be paraphrasing or adding unsupported info.\n")
    
    analysis_file_path = os.path.join(output_path, "results_analysis.md")
    with open(analysis_file_path, "w", encoding="utf-8") as file_handle:
        file_handle.write("\n".join(report_lines))
    
    print(f"Saved analysis to {analysis_file_path}")


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Evaluate RAG system across chunking strategies.")
    arg_parser.add_argument("--corpus_dir", type=str, default="./corpus", help="Directory with .txt corpus files")
    arg_parser.add_argument("--test_dataset", type=str, default="./test_dataset.json", help="JSON file with test QA pairs")
    arg_parser.add_argument("--out_dir", type=str, default="./eval_outputs", help="Output directory for results")
    arg_parser.add_argument("--k", type=int, default=5, help="Top-k retrieval for metrics")
    
    arguments = arg_parser.parse_args()
    main(arguments)