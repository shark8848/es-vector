# Elasticsearch 向量混合检索 Demo

本项目演示如何使用 Elasticsearch (ES) 作为向量存储，借助 LangChain 管线和本地 Ollama(`bge-m3:latest`) 进行向量生成，并与 BM25 混合检索，通过 Gradio 提供简单的交互界面。

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

如果需要持久化环境变量，请新建 `.env` 文件：

```env
ES_URL=http://localhost:9200
ES_USER=elastic
ES_PASSWORD=changeme
ES_INDEX=vector-demo
ES_SKIP_TLS=false
EMBEDDING_MODEL=bge-m3:latest
OLLAMA_URL=http://localhost:11434
CHUNK_SIZE=400
CHUNK_OVERLAP=80
GRADIO_HOST=0.0.0.0
GRADIO_PORT=7860
```

> **提示**：首次使用请确保本地已安装 [Ollama](https://ollama.com/download) 并执行 `ollama pull bge-m3:latest`，再运行 `ollama serve` 保持模型可用。

## 数据准备

将原始文本文件（`.txt` / `.md` / `.json`）放到 `data/documents/` 目录，脚本会通过 LangChain `RecursiveCharacterTextSplitter` 自动切块并生成句向量。软件会在 `.cache/doc_manifest.json` 中缓存文件校验和，用于增量处理。

## 运行方式

- 初始化并重建索引：
  ```bash
  python app.py --recreate-index
  ```
- 仅启动 Gradio 界面（跳过索引）：
  ```bash
  python app.py --skip-indexing
  ```

- 强制重跑全部文档（忽略缓存）：
  ```bash
  python app.py --force-reprocess
  ```

可选参数：
- `--data-dir`: 指定数据目录，默认 `data/documents`。
- `--index-name`: 覆盖默认索引名。
- `--batch-size`: 向量编码批大小，默认 16。
- `--num-candidates`: KNN 候选量，默认 50。
- `--manifest-path`: 指定增量缓存文件位置。
- `--share`: 让 Gradio 提供公网分享链接。

运行脚本后，程序会：
- 自动扫描 `data/documents`，使用 LangChain + Ollama 进行切片和向量化（增量方式，仅处理新增/更新文档）。
- 将向量写入 Elasticsearch `dense_vector` 字段，并与 BM25 分数按 α 权重融合。

Gradio 界面提供查询输入、融合系数 α 调节和返回条数调节，并输出混合检索的排名、分数和文本片段。