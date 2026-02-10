import pymilvus

pymilvus.connections.connect(alias="default",host="localhost",port="19530")
pymilvus.connections.close()
