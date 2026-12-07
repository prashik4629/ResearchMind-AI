"""Local chat UI. All uploaded content and conversations are session-isolated."""
import logging
import re
import time
from uuid import uuid4
from urllib.parse import quote
import streamlit as st
from src.config import AppError
from src.documents import safe_url
from src.service import AgenticRAG

logging.basicConfig(level=logging.INFO,format='%(message)s')
st.set_page_config(page_title='ResearchMind AI',page_icon='🔍',layout='wide')
st.title('ResearchMind AI')
st.caption('Adaptive research assistant · hybrid retrieval · evidence verification')


def render_result(result):
    st.markdown(re.sub(r'!\[([^\]]*)\]\([^\n]*?\)', r'[Image omitted: \1]', result['answer']))
    if result['status']=='verified':
        st.success('Passed automated evidence verification. Review the source passages below.')
    elif result['status']=='insufficient_evidence':
        st.warning('No sufficiently supported answer was established.')
    else:
        st.caption('Conversational reply; factual evidence verification not performed.')
    for i,c in enumerate(result.get('citation_sources',[])):
        page=f" · PDF page {c['page_number']}" if c.get('page_number') else ''
        with st.expander(f"[{c['citation_id']}] {c.get('title','Source')}{page}"):
            if c.get('modality')=='vision-derived':
                st.warning('This passage is an AI-generated description/transcription of an image, not verified original text.')
            if c.get('url') and safe_url(c['url']):
                st.markdown('[Open original source](' + quote(c['url'], safe=':/?&=%#@+;,-._~') + ')')
            st.text(c['content'])
            st.caption(f"Chunk: {c.get('chunk_id','')[:16]} · offset: {c.get('start_index','–')}")
            if c.get('rrf_score') is not None:
                st.caption(f"RRF: {c['rrf_score']:.5f} · Rerank: {c['rerank_score'] if c.get('rerank_score') is not None else 'N/A'}")
    with st.expander('Workflow details'):
        st.write('Standalone question:',result.get('standalone_question',''))
        st.write('Search query:',result.get('search_query',''))
        st.write('Route:',result.get('route',''))
        st.write('Retrieval attempts:',result.get('attempts',0),' · Answer attempts:',result.get('answer_attempts',0))
        st.write('Logical LLM calls:',result.get('llm_calls',0),' · Seconds:',round(result.get('elapsed',0),2))


def reset_chats():
    thread=str(uuid4())
    st.session_state.chats={thread:[]}
    st.session_state.active=thread
    st.session_state.chat_picker=thread

if 'rag' not in st.session_state:
    try:
        with st.spinner('Preparing local models and knowledge base…'):
            st.session_state.rag=AgenticRAG()
        reset_chats()
    except AppError as exc:
        st.error(str(exc)); st.stop()
    except Exception as exc:
        st.error(f'Initialization failed ({type(exc).__name__}). Check the terminal, network and installed dependencies.')
        logging.error('Initialization failed: %s',type(exc).__name__)
        st.stop()
rag=st.session_state.rag

with st.sidebar:
    st.header('Workspace')
    st.metric('Indexed chunks',rag.chunk_count)
    external=st.toggle('Allow Wikipedia / arXiv search',value=False,help='Sends the search query to public reference services. Off by default.')
    with st.expander('Data and privacy'):
        st.write('Embedding and reranking are local. Relevant text, recent conversation context and questions are sent to Groq. Uploaded documents stay in this session except for passages sent for answering. Visual processing sends page images to Groq if enabled. Do not upload secrets.')
        for warning in rag.warnings:
            st.warning(warning)
    st.subheader('Add documents')
    visual=st.checkbox('Analyze scans, diagrams and images via Groq',help='Optional, up to 8 visual PDF pages per upload; consumes vision quota.')
    file=st.file_uploader('PDF, TXT, Markdown, PNG, JPEG, WebP',type=['pdf','txt','md','png','jpg','jpeg','webp'])
    if st.button('Index selected file',disabled=file is None):
        try:
            with st.spinner('Extracting and indexing…'):
                notes=rag.upload(file.name,file.getvalue(),visual)
            if notes==['Identical file is already indexed.']:
                st.info(notes[0])
            else:
                reset_chats()
                st.session_state.upload_notes=notes
                st.rerun()
        except AppError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f'Indexing failed ({type(exc).__name__}); previous corpus retained.')
    for note in st.session_state.pop('upload_notes',[]):
        st.info(note)
    for key,(name,docs) in list(rag.uploads.items()):
        st.caption(f'{name} · {len(docs)} chunks')
        if st.button('Remove',key='remove_'+key):
            try:
                rag.remove_upload(key); reset_chats(); st.rerun()
            except Exception as exc:
                st.error(f'Removal failed ({type(exc).__name__}).')
    st.caption('Changing the indexed corpus clears chats to prevent stale evidence.')
    st.divider()
    st.subheader('Conversations')
    if st.button('New conversation'):
        thread=str(uuid4())
        if len(st.session_state.chats)>=20:
            oldest=next(iter(st.session_state.chats))
            rag.graph_builder.clear(oldest); del st.session_state.chats[oldest]
        st.session_state.chats[thread]=[]
        st.session_state.active=thread
        st.session_state.chat_picker=thread
        st.rerun()
    def label(thread):
        messages=st.session_state.chats[thread]
        return (messages[0]['content'][:40] if messages else 'New conversation')+' · '+thread[:6]
    active=st.selectbox('Conversation',list(st.session_state.chats),format_func=label,key='chat_picker')
    st.session_state.active=active
    if st.button('Clear this conversation'):
        rag.graph_builder.clear(active); st.session_state.chats[active]=[]; st.rerun()
    def clear_all_chats():
        rag.graph_builder.clear()
        reset_chats()
    st.button('Clear all conversations',on_click=clear_all_chats)
    st.caption('Model context: last 3 turns, up to 12,000 characters. Chat history is bounded and stored in RAM.')

chat=st.session_state.chats[st.session_state.active]
if not chat:
    st.info('Try: “Explain multi-head attention from the research paper.” Then ask “What are its advantages?”')
for msg in chat:
    with st.chat_message(msg['role']):
        if msg['role']=='user':
            st.markdown(msg['content'])
        elif 'result' in msg:
            render_result(msg['result'])
        else:
            st.error(msg['content'])
question=st.chat_input('Ask a question…',max_chars=4000)
if question:
    chat.append({'role':'user','content':question})
    with st.chat_message('user'):
        st.markdown(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Retrieving and checking evidence…'):
                started=time.perf_counter()
                result=rag.query(question,st.session_state.active,external)
                result['elapsed']=time.perf_counter()-started
            render_result(result)
            # Do not retain duplicate model history with the display transcript.
            result.pop('conversation_history',None)
            chat.append({'role':'assistant','result':result})
        except AppError as exc:
            st.error(str(exc)); chat.append({'role':'assistant','content':str(exc)})
        except Exception as exc:
            message=f'Question failed ({type(exc).__name__}). Retry or check the terminal.'
            st.error(message); chat.append({'role':'assistant','content':message})
    del chat[:-40]
