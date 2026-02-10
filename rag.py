import ollama
from pymilvus import connections,Collection,utility
def search(question,top_k,collection):
    response = ollama.embeddings(model="bge-m3:latest",prompt=question)
    qvec = response["embedding"]

    # if not collection.has_index():
    #     print("未检测到索引，正在创建 IVF_FLAT 索引...")
    #     collection.create_index(
    #         field_name="embeddings",
    #         index_params={"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 1024}}
    #     )
    # collection.load()
    
    res = collection.search(
        data=[qvec],
        anns_field="embeddings",
        param={"metric_type":"IP","parms":{"ef":256}},
        limit=top_k,
        output_fields=["text"]
    )
    hits = []
    for hit in res[0]:
        hits.append({
            "text": hit.entity.get("text",""),
            "score":hit.distance
        })
    return hits

# if __name__=="__main__":
#     global collection
#     connections.connect(alias="default",host="localhost",port="19530")
#     collection = Collection("rag_collection")
#     collection.load()
#     print(search("土地建房违法吗",10,collection=collection))
