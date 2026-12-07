"""Optional authenticated single-user local API. Never expose directly to the Internet."""
import base64
import binascii
import hmac
import os
from functools import lru_cache
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from src.service import AgenticRAG
from src.config import AppError
from src.documents import MAX_FILE

app=FastAPI(title='ResearchMind AI',version='1.0.0')
bearer=HTTPBearer(auto_error=False)

def authorized(credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
    expected=os.getenv('RAG_API_TOKEN','')
    if len(expected)<24:
        raise HTTPException(503,'Configure RAG_API_TOKEN with at least 24 characters in .env.')
    if credentials is None or not hmac.compare_digest(credentials.credentials.encode(),expected.encode()):
        raise HTTPException(401,'Unauthorized')

@lru_cache(maxsize=1)
def service():
    return AgenticRAG()

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=4000)
    thread_id:str=Field(min_length=1,max_length=128)
    allow_external:bool=False

class Upload(BaseModel):
    filename:str=Field(min_length=1,max_length=240)
    content_base64:str=Field(max_length=(MAX_FILE*4//3)+4)
    visual:bool=False

@app.get('/health')
def health():
    return {'status':'ok','model_ready':'not checked'}

@app.post('/ask',dependencies=[Depends(authorized)])
def ask(q:Question):
    try:
        return service().query(q.question,q.thread_id,q.allow_external)
    except AppError as exc:
        raise HTTPException(400,str(exc)) from None
    except Exception:
        raise HTTPException(503,'Question processing failed.') from None

@app.post('/upload',dependencies=[Depends(authorized)])
def upload(q:Upload):
    try:
        data=base64.b64decode(q.content_base64,validate=True)
        s=service(); warnings=s.upload(q.filename,data,q.visual)
        return {'chunks':s.chunk_count,'warnings':warnings,'uploads':[{'id':k,'filename':v[0]} for k,v in s.uploads.items()]}
    except (AppError,binascii.Error) as exc:
        raise HTTPException(400,str(exc)) from None
    except Exception:
        raise HTTPException(503,'Upload processing failed.') from None

@app.delete('/upload/{upload_id}',dependencies=[Depends(authorized)])
def remove(upload_id:str):
    try:
        s=service(); s.remove_upload(upload_id); return {'chunks':s.chunk_count}
    except Exception:
        raise HTTPException(503,'Removal failed.') from None

@app.delete('/conversation/{thread_id}',dependencies=[Depends(authorized)])
def clear(thread_id:str):
    try:
        service().graph_builder.clear(thread_id); return {'cleared':True}
    except Exception:
        raise HTTPException(503,'Clear failed.') from None
