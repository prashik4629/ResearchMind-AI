"""Small reproducible smoke evaluation; not a full scientific benchmark."""
import argparse
import json
import time
from src.service import AgenticRAG

CASES=[
    {'question':'How many attention heads are used in the Transformer base model according to the research paper?','expect':'verified','keywords':['8','eight'],'source':'attention.pdf'},
    {'question':'Explain multi-head attention according to the research paper.','expect':'verified','keywords':['attention'],'source':'attention.pdf'},
    {'question':'According to the Attention Is All You Need paper, what is the population of Mars in 2050?','expect':'insufficient_evidence','keywords':[]},
]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='evaluation_results.json'); args=p.parse_args()
    rag=AgenticRAG(); results=[]
    for i,case in enumerate(CASES):
        t=time.perf_counter()
        try:
            r=rag.graph_builder.run(case['question'],allow_external=False)
            source_ok=not case.get('source') or any(c.get('file_name')==case['source'] for c in r['citation_sources'])
            keyword_ok=not case['keywords'] or any(w in r['answer'].lower() for w in case['keywords'])
            passed=r['status']==case['expect'] and source_ok and keyword_ok
            row=dict(question=case['question'],passed=passed,status=r['status'],source_match=source_ok,keyword_match=keyword_ok,citations=len(r['citation_sources']),logical_llm_calls=r['llm_calls'],answer=r['answer'])
        except Exception as exc:
            row=dict(question=case['question'],passed=False,error=type(exc).__name__)
        row['seconds']=round(time.perf_counter()-t,3); results.append(row); print(f"Case {i+1}: {'PASS' if row['passed'] else 'FAIL'}")
    summary={'passed':sum(x['passed'] for x in results),'total':len(results),'cases':results,'limitation':'Heuristic smoke tests, not measured faithfulness or retrieval recall. Human review recommended.'}
    with open(args.output,'w',encoding='utf-8') as f: json.dump(summary,f,ensure_ascii=False,indent=2)
    print(f"{summary['passed']}/{summary['total']} cases passed. Results: {args.output}")
if __name__=='__main__': main()
