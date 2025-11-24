import argparse
import hashlib
import json
import logging
import math
import os
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch import helpers as es_helpers
from elasticsearch.exceptions import NotFoundError
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
import gradio as gr


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".json"}
DEFAULT_DATA_DIR = Path("data") / "documents"
CACHE_DIR = Path(".cache")
MANIFEST_FILE = CACHE_DIR / "doc_manifest.json"


@dataclass
class Settings:
    es_url: str
    es_user: str | None
    es_password: str | None
    es_index: str
    verify_certs: bool
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    ollama_url: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            es_url=os.getenv("ES_URL", "http://localhost:9200"),
            es_user=os.getenv("ES_USER"),
            es_password=os.getenv("ES_PASSWORD"),
            es_index=os.getenv("ES_INDEX", "vector-demo"),
            verify_certs=os.getenv("ES_SKIP_TLS", "false").lower() not in {"1", "true", "yes"},
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3:latest"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "400")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        )


@dataclass(frozen=True)
class SourceFile:
    path: Path
    rel_path: str
    checksum: str


def build_es_client(settings: Settings) -> Elasticsearch:
    LOGGER.info("Connecting to Elasticsearch at %s", settings.es_url)
    basic_auth = None
    if settings.es_user and settings.es_password:
        basic_auth = (settings.es_user, settings.es_password)
    return Elasticsearch(settings.es_url, basic_auth=basic_auth, verify_certs=settings.verify_certs)


def build_embedder(settings: Settings) -> OllamaEmbeddings:
    LOGGER.info("Using Ollama embeddings model=%s via %s", settings.embedding_model, settings.ollama_url)
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_url)


def normalize_vector(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return list(vector)
    return [value / norm for value in vector]


def infer_embedding_dims(embedder: OllamaEmbeddings) -> int:
    probe = embedder.embed_query("dimension probe")
    return len(probe)


def compute_checksum(path: Path) -> str:
    hasher = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_source_files(data_dir: Path) -> List[SourceFile]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    files: List[SourceFile] = []
    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        checksum = compute_checksum(file_path)
        rel_path = file_path.relative_to(data_dir).as_posix()
        files.append(SourceFile(path=file_path, rel_path=rel_path, checksum=checksum))
    return files


def load_manifest(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        LOGGER.warning("Manifest file %s is invalid, rebuilding.", path)
        return {}


def save_manifest(path: Path, manifest: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def select_files_to_process(
    source_files: List[SourceFile],
    manifest: Dict[str, str],
    *,
    force: bool,
) -> Tuple[List[SourceFile], List[str]]:
    current_paths = {item.rel_path for item in source_files}
    removed_paths = sorted(set(manifest.keys()) - current_paths)

    if force:
        return source_files, removed_paths

    delta = [item for item in source_files if manifest.get(item.rel_path) != item.checksum]
    return delta, removed_paths


def delete_documents_for_paths(es: Elasticsearch, index_name: str, rel_paths: Sequence[str]) -> None:
    for rel_path in rel_paths:
        try:
            es.delete_by_query(
                index=index_name,
                body={"query": {"term": {"path": rel_path}}},
                refresh=True,
                conflicts="proceed",
            )
            LOGGER.info("Deleted existing chunks for %s", rel_path)
        except NotFoundError:
            LOGGER.debug("Index %s not found while deleting %s", index_name, rel_path)


def prepare_chunks(
    files_to_process: List[SourceFile],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> List[Dict[str, str]]:
    if not files_to_process:
        return []

    base_docs: List[Document] = []
    for source in files_to_process:
        try:
            text = source.path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            LOGGER.warning("Skipping %s due to decode error", source.path)
            continue
        base_docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": source.rel_path,
                    "checksum": source.checksum,
                    "title": source.path.stem,
                },
            )
        )

    if not base_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = splitter.split_documents(base_docs)
    chunk_counters: Dict[str, int] = defaultdict(int)
    chunks: List[Dict[str, str]] = []

    for doc in split_docs:
        rel_path = doc.metadata["source"]
        idx = chunk_counters[rel_path]
        chunk_counters[rel_path] += 1
        content = doc.page_content.strip()
        if not content:
            continue
        chunk_id = f"{rel_path}:{doc.metadata['checksum']}:{idx}"
        chunks.append(
            {
                "id": chunk_id,
                "title": doc.metadata.get("title") or Path(rel_path).stem,
                "path": rel_path,
                "content": content,
            }
        )

    LOGGER.info("Prepared %d chunks from %d updated files", len(chunks), len(files_to_process))
    return chunks


def batched(iterable: Sequence[Dict[str, str]], batch_size: int) -> Iterable[Sequence[Dict[str, str]]]:
    for idx in range(0, len(iterable), batch_size):
        yield iterable[idx : idx + batch_size]


def index_documents(
    es: Elasticsearch,
    index_name: str,
    documents: List[Dict[str, str]],
    embedder: OllamaEmbeddings,
    *,
    batch_size: int,
) -> None:
    if not documents:
        LOGGER.info("No documents changed, skipping indexing")
        return

    LOGGER.info("Indexing %d chunks into %s", len(documents), index_name)
    actions = []
    for batch_no, doc_batch in enumerate(batched(documents, batch_size), start=1):
        texts = [doc["content"] for doc in doc_batch]
        embeddings = [normalize_vector(vec) for vec in embedder.embed_documents(texts)]
        for doc, vector in zip(doc_batch, embeddings):
            actions.append(
                {
                    "_op_type": "index",
                    "_index": index_name,
                    "_id": doc["id"],
                    "_source": {
                        "title": doc["title"],
                        "path": doc["path"],
                        "content": doc["content"],
                        "vector": vector,
                    },
                }
            )
        LOGGER.info("Encoded %d/%d chunks", min(batch_no * batch_size, len(documents)), len(documents))

    es_helpers.bulk(es, actions, refresh="wait_for")
    LOGGER.info("Finished indexing updated chunks")


def ensure_index(es: Elasticsearch, index_name: str, dims: int, *, recreate: bool) -> None:
    exists = es.indices.exists(index=index_name)
    if exists and recreate:
        LOGGER.info("Deleting existing index %s", index_name)
        es.indices.delete(index=index_name)
        exists = False
    if not exists:
        LOGGER.info("Creating index %s (dims=%d)", index_name, dims)
        body = {
            "settings": {
                "index": {"number_of_shards": 1, "number_of_replicas": 0}
            },
            "mappings": {
                "properties": {
                    "title": {"type": "keyword"},
                    "path": {"type": "keyword"},
                    "content": {"type": "text"},
                    "vector": {
                        "type": "dense_vector",
                        "dims": dims,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        }
        es.indices.create(index=index_name, mappings=body["mappings"], settings=body["settings"])
    else:
        LOGGER.info("Index %s already exists", index_name)


def hybrid_search(
    es: Elasticsearch,
    embedder: OllamaEmbeddings,
    index_name: str,
    query_text: str,
    *,
    alpha: float,
    top_k: int,
    num_candidates: int,
) -> List[Dict[str, str]]:
    vector = normalize_vector(embedder.embed_query(query_text))

    knn_response = es.search(
        index=index_name,
        knn={
            "field": "vector",
            "query_vector": vector,
            "k": top_k,
            "num_candidates": max(num_candidates, top_k),
        },
        size=top_k,
    )

    bm25_response = es.search(
        index=index_name,
        query={"match": {"content": {"query": query_text}}},
        size=top_k,
    )

    combined_scores: Dict[str, float] = defaultdict(float)
    sources: Dict[str, Dict[str, str]] = {}

    for hit in knn_response["hits"]["hits"]:
        doc_id = hit["_id"]
        combined_scores[doc_id] += alpha * hit["_score"]
        sources[doc_id] = hit["_source"]

    for hit in bm25_response["hits"]["hits"]:
        doc_id = hit["_id"]
        combined_scores[doc_id] += (1 - alpha) * hit["_score"]
        sources.setdefault(doc_id, hit["_source"])

    ranked = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    results = []
    for rank, (doc_id, score) in enumerate(ranked, start=1):
        source = sources[doc_id]
        snippet = textwrap.shorten(source["content"], width=400, placeholder="...")
        results.append(
            {
                "rank": rank,
                "score": score,
                "title": source["title"],
                "path": source["path"],
                "snippet": snippet,
            }
        )
    return results


def format_results(results: List[Dict[str, str]]) -> str:
    if not results:
        return "未找到匹配内容，请尝试其他描述。"
    lines = []
    for item in results:
        lines.append(
            f"**{item['rank']}. {item['title']}** (score={item['score']:.3f}, path={item['path']})\n> {item['snippet']}"
        )
    return "\n\n".join(lines)


def launch_gradio(app_fn, *, host: str, port: int, share: bool) -> None:
    demo = gr.Interface(
        fn=app_fn,
        inputs=[
            gr.Textbox(label="查询", placeholder="请输入要检索的问题或描述", lines=2),
            gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="融合系数 α (越大越偏向向量)"),
            gr.Slider(1, 10, value=5, step=1, label="返回条目数"),
        ],
        outputs=gr.Markdown(label="检索结果"),
        title="Elasticsearch 混合检索演示",
        description="LangChain + Ollama + ES 的混合检索示例",
        flagging_mode="never",
    )
    demo.queue()
    demo.launch(server_name=host, server_port=port, share=share)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Elasticsearch 向量+混合检索 Demo")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="原始文本所在目录 (默认 data/documents)")
    parser.add_argument("--index-name", default=None, help="Elasticsearch 索引名 (覆盖环境变量)")
    parser.add_argument("--recreate-index", action="store_true", help="重新创建索引")
    parser.add_argument("--skip-indexing", action="store_true", help="跳过向量化流程")
    parser.add_argument("--force-reprocess", action="store_true", help="忽略缓存强制重新向量化")
    parser.add_argument("--manifest-path", default=str(MANIFEST_FILE), help="缓存记录文件路径")
    parser.add_argument("--batch-size", type=int, default=16, help="向量编码批大小")
    parser.add_argument("--num-candidates", type=int, default=50, help="KNN 候选数量")
    parser.add_argument("--host", default=os.getenv("GRADIO_HOST", "0.0.0.0"), help="Gradio 服务监听地址")
    parser.add_argument("--port", type=int, default=int(os.getenv("GRADIO_PORT", "7860")), help="Gradio 服务端口")
    parser.add_argument("--share", action="store_true", help="是否开启 Gradio share")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.index_name:
        settings.es_index = args.index_name

    data_dir = Path(args.data_dir)
    manifest_path = Path(args.manifest_path)

    es_client = build_es_client(settings)
    embedder = build_embedder(settings)
    dims = infer_embedding_dims(embedder)
    ensure_index(es_client, settings.es_index, dims, recreate=args.recreate_index)

    if args.recreate_index and manifest_path.exists():
        manifest_path.unlink()

    manifest = load_manifest(manifest_path)

    if not args.skip_indexing:
        try:
            source_files = scan_source_files(data_dir)
        except FileNotFoundError as exc:
            LOGGER.error(str(exc))
            source_files = []

        files_to_process, removed_paths = select_files_to_process(
            source_files,
            manifest,
            force=args.force_reprocess,
        )

        paths_needing_delete = sorted({*(file.rel_path for file in files_to_process), *removed_paths})
        if paths_needing_delete:
            delete_documents_for_paths(es_client, settings.es_index, paths_needing_delete)

        chunks = prepare_chunks(
            files_to_process,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        index_documents(
            es_client,
            settings.es_index,
            chunks,
            embedder,
            batch_size=args.batch_size,
        )

        manifest_changed = False
        for source in files_to_process:
            manifest[source.rel_path] = source.checksum
            manifest_changed = True
        for rel_path in removed_paths:
            if rel_path in manifest:
                manifest.pop(rel_path)
                manifest_changed = True
        if manifest_changed:
            save_manifest(manifest_path, manifest)
            LOGGER.info("Updated manifest with %d entries", len(manifest))
    else:
        LOGGER.info("skip-indexing flag detected, reusing existing vectors")

    def query_fn(query: str, alpha: float, top_k: int) -> str:
        query = query.strip()
        if not query:
            return "请输入查询内容"
        try:
            results = hybrid_search(
                es_client,
                embedder,
                settings.es_index,
                query,
                alpha=alpha,
                top_k=int(top_k),
                num_candidates=args.num_candidates,
            )
        except NotFoundError:
            return "索引不存在，请先运行建立索引的步骤。"
        return format_results(results)

    launch_gradio(query_fn, host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
