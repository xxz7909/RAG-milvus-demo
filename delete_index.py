import pymilvus
from pymilvus import (
    connections,Collection,FieldSchema,CollectionSchema,DataType,utility
)

import rag
connections.connect(alias="default", host="localhost", port="19530")
from pymilvus import Collection
collection_name = "rag_collection"
collection = Collection(name=collection_name)
# 假设 collection 已经连接好
if collection.has_index():
    print("检测到已有索引，正在删除...")
    collection.release()
    collection.drop_index()
    print("索引已删除。")
else:
    print("没有检测到索引，无需删除。")


