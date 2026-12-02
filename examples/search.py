"""Search a local file or folder and print citable evidence."""
import argparse
import sys
from pathlib import Path

from ragkit import SUPPORTED_FORMATS, SemanticPolicy, chunk_file
from ragkit.context import build_context
from ragkit.search import BM25, CrossEncoderReranker, reciprocal_rank_fusion


def load_chunks(path: Path, max_chars: int, semantic: SemanticPolicy | None = None, *, legacy=False):
    split_prose = None if legacy else "auto"
    if path.is_file():
        return list(chunk_file(path, source=path.name, max_chars=max_chars,
                               semantic=semantic, split_prose=split_prose))
    if not path.is_dir():
        raise ValueError(f"Путь не найден: {path}")
    chunks = []
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS and not file.name.startswith("~$"):
            chunks.extend(chunk_file(file, source=file.relative_to(path).as_posix(), max_chars=max_chars,
                                     semantic=semantic, split_prose=split_prose))
    return chunks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Один файл или каталог документов")
    parser.add_argument("query", help="Поисковый запрос")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--e5", type=Path, help="Локальный каталог multilingual-e5-small")
    parser.add_argument("--reranker", type=Path, help="Локальный каталог модели CrossEncoder")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--chunking", choices=["structural", "semantic", "legacy"], default="structural")
    parser.add_argument("--threshold", type=float, default=0.78, help="Порог сходства соседних предложений")
    parser.add_argument("--min-chars", type=int, default=160)
    args = parser.parse_args()
    if not 1 <= args.k <= args.candidate_k or args.max_chars < 1:
        parser.error("Нужны 1 <= k <= candidate-k и положительный max-chars")
    needs_encoder = args.mode != "bm25" or args.chunking == "semantic"
    if needs_encoder and not args.e5:
        parser.error("Укажите --e5 для семантического чанкинга или поиска по эмбеддингам")
    if args.min_chars < 0 or not -1 <= args.threshold <= 1:
        parser.error("Нужны min-chars >= 0 и threshold в диапазоне [-1, 1]")

    try:
        encoder = None
        policy = None
        if needs_encoder:
            from ragkit.langchain import E5Embeddings
            encoder = E5Embeddings(args.e5)
        if args.chunking == "semantic":
            policy = SemanticPolicy(encoder.embed_documents, args.min_chars, args.threshold)
        chunks = load_chunks(args.path, args.max_chars, policy, legacy=args.chunking == "legacy")
        if not chunks:
            parser.error("Нет текста для индексации. Проверьте путь, формат и текстовый слой.")
        rankings = []
        if args.mode != "dense":
            rankings.append(BM25(chunks).search(args.query, args.candidate_k))
        if args.mode != "bm25":
            from ragkit.langchain import build_vector_store, from_document

            store = build_vector_store(chunks, encoder)
            docs = store.similarity_search(args.query, k=args.candidate_k)
            rankings.append([from_document(doc) for doc in docs])
        candidates = (rankings[0] if len(rankings) == 1
                      else reciprocal_rank_fusion(rankings, limit=args.candidate_k))
        if args.reranker:
            candidates = CrossEncoderReranker(args.reranker).rerank(args.query, candidates)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    evidence = build_context(candidates[:args.k])
    if not evidence.sources:
        print("Нет фрагментов в контексте.", file=sys.stderr)
    else:
        print(evidence.text)


if __name__ == "__main__":
    main()
