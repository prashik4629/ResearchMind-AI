"""Interactive CLI. Streamlit and FastAPI share the same service."""
import logging
from src.service import AgenticRAG
from src.config import AppError


def main():
    logging.basicConfig(level=logging.INFO,format='%(message)s')
    try:
        rag=AgenticRAG()
        for warning in rag.warnings:
            print('Warning:',warning)
        print(f'ResearchMind AI: {rag.chunk_count} indexed chunks. Type /new or /quit.')
        while True:
            try:
                q=input('\nYou: ').strip()
            except EOFError:
                break
            if q in ('/quit','quit','exit'):
                break
            if q=='/new':
                rag.graph_builder.clear(rag.thread_id)
                print('Conversation cleared.'); continue
            if not q:
                continue
            try:
                r=rag.query(q)
                print(r['answer'])
                for c in r['citation_sources']:
                    print(f"[{c['citation_id']}] {c.get('title')} | Page {c.get('page_number','–')} | {c.get('url','')}")
            except AppError as exc:
                print(exc)
            except Exception as exc:
                print(f'Question failed ({type(exc).__name__}).')
    except (AppError,KeyboardInterrupt) as exc:
        print(exc)

if __name__=='__main__':
    main()
