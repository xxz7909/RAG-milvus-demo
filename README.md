# RAG-Milvus 项目

一个基于 Milvus 向量数据库和 Ollama 大语言模型的检索增强生成（RAG）系统，提供 OpenAI 兼容的 API 接口。

## 📋 项目简介

本项目实现了一个完整的 RAG 解决方案，能够：
- 导入多种格式的文档（PDF、DOCX、TXT、MD）并构建向量知识库
- 使用 BGE-M3 模型进行文档嵌入和语义检索
- 通过 Ollama 集成本地大语言模型生成回答
- 提供 OpenAI 格式的聊天完成 API，支持流式和非流式响应
- 支持图片 OCR 识别作为额外上下文

## 🚀 主要特性

- ✅ **向量数据库管理**：基于 Milvus Lite 的本地向量存储
- ✅ **多格式文档支持**：PDF、DOCX、TXT、Markdown
- ✅ **智能文档分割**：使用 LangChain TextSplitter 进行文本切分
- ✅ **高性能检索**：支持 HNSW 和 IVF_FLAT 索引
- ✅ **OpenAI 兼容 API**：可无缝集成现有 OpenAI 客户端
- ✅ **流式响应**：支持 Server-Sent Events (SSE) 流式输出
- ✅ **图片识别**：集成 EasyOCR 支持图片文字提取

## 📦 安装依赖

### 环境要求
- Python 3.9+
- Ollama（需安装 `bge-m3:latest` 和 `gpt-oss:20b` 模型）
- Milvus（自动使用 milvus-lite）

### 安装步骤

```bash
# 克隆项目
git clone <repository-url>
cd RAG-milvus-test

# 安装 Python 依赖
pip install -r requirements.txt

# 安装 Ollama 模型
ollama pull bge-m3:latest
ollama pull gpt-oss:20b
```

## 🔧 使用方法

### 1. 构建向量知识库

将文档放入 `docs/` 目录，然后运行：

```bash
python build_vectorstore.py
```

这会自动：
- 扫描 `docs/` 目录下的所有支持格式文档
- 使用 RecursiveCharacterTextSplitter 分割文本（chunk_size=1000，overlap=200）
- 通过 BGE-M3 模型生成向量嵌入
- 存储到 Milvus 的 `rag_collection` 集合中

### 2. 创建索引（可选，提升检索性能）

```bash
python create_index.py
```

创建 HNSW 索引以加速向量检索：
- 索引类型：HNSW
- 度量方式：内积（IP）
- 参数：M=48, efConstruction=500

### 3. 启动 API 服务

```bash
# 使用 uvicorn 直接启动
uvicorn main:app --host 0.0.0.0 --port 8000

# 或使用启动脚本（多进程模式）
bash start.sh
```

### 4. 调用 API

#### 聊天完成 API

```bash
# 非流式请求
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer 123456" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-oss:20b",
    "messages": [
      {"role": "user", "content": "什么是人工智能？"}
    ],
    "stream": false
  }'

# 流式请求
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer 123456" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-oss:20b",
    "messages": [
      {"role": "user", "content": "解释机器学习的基本概念"}
    ],
    "stream": true
  }'
```

#### 图片上传（Base64 格式）

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer 123456" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-oss:20b",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "这张图片说了什么？"},
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<BASE64_STRING>"}}
        ]
      }
    ]
  }'
```

#### 列出模型

```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer 123456"
```

## 📂 项目结构

```
RAG-milvus-test/
├── main.py                 # FastAPI 主服务，提供 OpenAI 兼容 API
├── rag.py                  # RAG 检索模块，实现向量搜索
├── build_vectorstore.py    # 文档导入和向量构建脚本
├── create_index.py         # 创建 HNSW 索引
├── delete_index.py         # 删除索引工具
├── test.py                 # 测试脚本
├── start.sh                # 服务启动脚本
├── requirements.txt        # Python 依赖列表
└── docs/                   # 文档目录（需手动创建）
```

## 🔑 核心模块说明

### main.py
提供 OpenAI 格式的聊天完成 API：
- **端点**：`POST /v1/chat/completions`
- **认证**：Bearer Token（默认：`123456`）
- **功能**：
  - 提取用户问题
  - 从 Milvus 检索相关文档（Top-K=5）
  - 构建包含上下文的 Prompt
  - 调用 Ollama 生成回答
  - 支持图片 OCR（EasyOCR）

### rag.py
实现向量检索逻辑：
- 使用 Ollama BGE-M3 模型生成查询向量
- 在 Milvus 中进行相似度搜索（内积度量）
- 返回 Top-K 相关文本片段

### build_vectorstore.py
文档处理和向量化：
- 支持递归目录扫描
- 文本提取（PyMuPDF、python-docx）
- LangChain 文本分割
- 批量向量化并插入 Milvus

## ⚙️ 配置说明

### API 配置
在 [main.py](main.py) 中修改：
```python
API_KEY = "123456"      # API 密钥
TOP_K = 5               # 检索返回结果数量
```

### 模型配置
- **嵌入模型**：`bge-m3:latest`（BGE-M3）
- **生成模型**：`gpt-oss:20b`（可在请求中指定）

### Milvus 连接
默认连接配置：
```python
host="localhost"
port="19530"
```

## 🛠️ 维护工具

### 删除索引
```bash
python delete_index.py
```

### 重建索引
```bash
python delete_index.py  # 先删除旧索引
python create_index.py  # 创建新索引
```

### 测试连接
```bash
python test.py
```

## 📊 系统提示词

系统使用以下提示词策略：
```
你是一个严格遵循事实的中文 AI 助手。
当提供了 <context> 时，优先基于其中内容回答；
若上下文没有相关信息，给出不依赖于context的回答。
回答尽量简洁、结构化，并在结尾附上【来源】编号。
```

## 📝 依赖清单

主要依赖项：
- **Web 框架**：FastAPI, Uvicorn
- **向量数据库**：pymilvus, milvus-lite
- **大语言模型**：ollama
- **文本处理**：langchain-text-splitter
- **文档解析**：PyMuPDF(fitz), python-docx
- **OCR 识别**：easyocr
- **数据处理**：numpy, pandas

完整依赖见 [requirements.txt](requirements.txt)

## 🔒 安全建议

1. **修改默认 API Key**：
   ```python
   API_KEY = "your-secure-key"
   ```

2. **生产环境部署**：
   - 使用环境变量管理密钥
   - 配置 HTTPS
   - 限制 API 访问速率
   - 启用日志审计

3. **网络隔离**：
   - Milvus 不应暴露在公网
   - 使用防火墙限制端口访问

## 🐛 故障排查

### 问题：连接 Milvus 失败
```bash
# 检查 Milvus 是否运行
# milvus-lite 会自动启动，确保端口 19530 未被占用
```

### 问题：Ollama 模型未找到
```bash
# 检查模型是否安装
ollama list

# 下载缺失模型
ollama pull bge-m3:latest
ollama pull gpt-oss:20b
```

### 问题：EasyOCR 初始化慢
首次运行需下载模型文件，请耐心等待或配置模型缓存路径。

## 📄 许可证

本项目采用 MIT 许可证 - 详见 LICENSE 文件

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题或建议，请通过 GitHub Issues 联系。

---

**最后更新**：2026-02-10
