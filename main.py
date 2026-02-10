from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import time, uuid, base64, re, json
from datetime import datetime
from pymilvus import connections,Collection
import ollama 
import rag
import base64
import re

API_KEY = "123456" 
app = FastAPI()
TOP_K = 5
# ======= 数据模型 =======
class ChatMessage(BaseModel):
    role: str
    content: object  # 可以是 str 或富文本结构（列表）


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False

# 提取用户消息内容，兼容字符串和富文本数组
def extract_content(msg_content):
    if isinstance(msg_content, str):
        return msg_content
    elif isinstance(msg_content, list):
        return "\n".join(item.get("text", "") for item in msg_content if isinstance(item, dict))
    else:
        return str(msg_content)


def extract_base64_image(content):
    if isinstance(content, list):
        for item in content:
            if item.get("type") == "image_url":
                url = item["image_url"]["url"]
                match = re.match(r"data:image/\w+;base64,(.+)", url)
                if match:
                    return base64.b64decode(match.group(1))
    return None

def save_image(image_bytes, path="pictures/temp"+datetime.now().strftime("%Y%m%d_%H%M%S")+".jpg"):
    with open(path, "wb") as f:
        f.write(image_bytes)
    return path


@app.on_event("startup")
def init_milvus():
    global collection
    connections.connect(alias="default",host="localhost",port="19530")
    collection = Collection("rag_collection")
    collection.load()

# ======= API 路由 =======
@app.post("/v1/chat/completions")
async def completions(request: Request, body: ChatRequest):
    # 1) 校验 API key
    auth = request.headers.get("Authorization")
    if not auth or not auth.startswith("Bearer ") or auth.split(" ")[1] != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    # 2) 构造 OpenAI 风格消息
    messages = [{"role": msg.role, "content": extract_content(msg.content)} for msg in body.messages]
    #model = body.model or DEFAULT_CHAT_MODEL
    model =  "gpt-oss:20b"
    # 3) 取最后一条 user 消息作为问题；做 RAG 检索并拼接上下文
    # 取用户最后一条消息内容并提取纯文本
    #print(body.messages)
    last_msg = body.messages[-1]
    user_message = extract_content(last_msg.content)
    image_bytes = extract_base64_image(last_msg.content)
    picture_content = ""
    if image_bytes:
        image_path = save_image(image_bytes)
    #print(image_path)
        import easyocr
        reader = easyocr.Reader(['ch_sim', 'en'])
        picture_result = reader.readtext(image_path)
        picture_text = "\n".join([item[1] for item in picture_result])
        picture_content = "这是图片提供的上下文内容：\n" + picture_text

    # 调用 RAG 系统生成回答
    #answer = query_rag(picture_content+user_message)
    question = picture_content+user_message
    hits = rag.search(question, top_k=TOP_K,collection=collection)
    context = "\n\n".join([f"[{i+1}] {h['text']}" for i, h in enumerate(hits)]) if hits else "无"
    sources = "\n".join([f"[{i+1}] {h['source']}" for i, h in enumerate(hits) if h.get("source")]) or "N/A"

    SYSTEM_PROMPT = (
        "你是一个严格遵循事实的中文 AI 助手。"
        "当提供了 <context> 时，优先基于其中内容回答；若上下文没有相关信息，给出不依赖于context的回答"
        "回答尽量简洁、结构化，并在结尾附上【来源】编号。"
    )
    USER_PROMPT = (
        f"<context>\n{context}\n</context>\n\n"
        f"<question>\n{question}\n</question>\n\n"
        f"请只依据 <context> 作答；若不足以作答请给出不依赖于<context>的回答。\n"
        f"【来源】:\n{sources}"
        f"若用户输入你好之类的礼貌用语，输出简短的寒暄回答"
    )

    if body.stream:
        def event_generator():
            stream = ollama.chat(model=model, messages=messages, stream=True)
            for chunk in stream:
                delta = chunk.get("message", {}).get("content", "")
                if delta:
                    data = {
                        "id": f"chatcmpl-{uuid.uuid4()}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": delta},
                            "finish_reason": None
                        }]
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

            # 结束信号
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")
    # 非流式：一次性返回
    response = ollama.chat(model=model, messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ])
    answer = response.get("message", {}).get("content", "")

    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    })


@app.get("/v1/models")
def list_models():
    models = ollama.list().get("models", [])
    return JSONResponse({
        "object": "list",
        "data": [
            {
                "id": m.get("model") or m.get("name"),
                "object": "model",
                "created": 0,
                "owned_by": "ollama"
            }
            for m in models
        ]
    })