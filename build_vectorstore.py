import os
import ollama
import logging
from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
)
import pymilvus
from FlagEmbedding import BGEM3FlagModel
import fitz  # PyMuPDF 用于 PDF 读取
import docx  # python-docx 用于 .docx 读取
from tqdm import tqdm

def connect_milvus():
    connections.connect(alias="default", host="localhost", port="19530")


def create_collection(collection_name: str):
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=16384),
        FieldSchema(name="embeddings", dtype=DataType.FLOAT_VECTOR, dim=1024),
    ]
    schema = CollectionSchema(fields, description="RAG 文档及其嵌入向量")
    if not utility.has_collection(collection_name):
        collection = Collection(name=collection_name, schema=schema)
        print(f"已创建 Milvus 集合 `{collection_name}`")
    else:
        collection = Collection(name=collection_name)
        print(f"已连接到现有集合 `{collection_name}`")
    print("collection create sussessfully.")
    return collection

def get_files(directory,extensions):
    files_list = []
    for root,_, files in os.walk(directory):
        for name in files:
            if name.lower().endswith(tuple(extensions)):
                files_list.append(os.path.join(root,name))
    return files_list

def get_text_from_file(file):
    ext = os.path.splitext(file)[1].lower()
    text = ""
    try:
        if ext == ".pdf":
            doc = fitz.open(file)
            for page in doc:
                text += page.get_text()
            doc.close()
        elif ext == ".docx":
            doc = docx.Document(file)
            text = "\n".join([para.text for para in doc.paragraphs])
        elif ext in (".txt", ".md"):
            with open(file, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            logging.warning(f"不支持的文件类型: {ext}")
    except Exception as e:
        logging.error(f"提取 {file} 文本失败: {e}")
    return text

def emb_text(text):
    response = ollama.embeddings(model="bge-m3:latest",prompt=text)
    return response["embedding"]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
   # model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    #logging.info("已加载 BGE-M3 嵌入模型")
    connect_milvus()
    collection = create_collection("rag_collection")
    docs_dir= "docs"
    exts = [".pdf", ".txt", ".doc", ".docx", ".md"]
    files = get_files(docs_dir,exts)
    #print(files)
    #print(f"在 `{docs_dir}` 目录下找到 {len(files)} 个文件")
    for file in files:
        text = get_text_from_file(file)
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000,
            chunk_overlap = 200
        )
        chunks = text_splitter.split_text(text=text)
        chunks = [c for c in chunks if c.strip() != ""]
        embedding_list = [emb_text(chunk) for chunk in chunks]
        #print(len(embedding_list[0]))
        data = []
        for i,embedding in enumerate(tqdm(embedding_list,desc="embeddings")):
            data.append({"text":chunks[i],"embeddings":embedding_list[i]})
            collection.insert(data)
        