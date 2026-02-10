import pymilvus
from pymilvus import (
    connections,Collection,FieldSchema,CollectionSchema,DataType,utility
)
connections.connect(alias="default", host="localhost", port="19530")
from pymilvus import Collection
collection_name = "rag_collection"
collection = Collection(name=collection_name)
collection.create_index(
    field_name="embeddings",
    index_params={
        "index_type":"HNSW",
        "metric_type":"IP",
        "params": {"M":48,"efConstruction":500}
    },
)
print("索引创建成功！")

