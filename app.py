import logging, httpx
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import rag

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="Mini RAG")

class Doc(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    title: str = Field(default="Pasted text", max_length=120)
    source: str = Field(min_length=8, max_length=80)

class Query(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    source: str = Field(min_length=8, max_length=80)

def run(fn, *args):
    try:
        return fn(*args)
    except KeyError as e:
        logging.exception("config or response error")
        raise HTTPException(500, f"Server is missing {e}.")
    except httpx.HTTPStatusError as e:
        logging.exception("provider error")
        raise HTTPException(502, f"{e.request.url.host} returned {e.response.status_code}. Try again shortly.")
    except Exception:
        logging.exception("unhandled error")
        raise HTTPException(500, "Request failed. Check server logs.")

@app.post("/api/ingest")
def ingest(d: Doc):
    return run(rag.ingest, d.text, d.title, d.source)

@app.post("/api/ask")
def ask(q: Query):
    return run(rag.ask, q.query, q.source)

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)
