"""Bounded public reference tools. No arbitrary URL fetching or shell execution."""
import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote
import requests
from src.documents import Document, chunk_documents, digest

log = logging.getLogger(__name__)
HEADERS = {'User-Agent': 'ResearchMindAI/1.0 (local research assistant)'}


def _get(url, params):
    with requests.get(url, params=params, headers=HEADERS, timeout=(6, 15), stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise RuntimeError(f'External HTTP {response.status_code}')
        body = bytearray()
        for part in response.iter_content(32768):
            body.extend(part)
            if len(body) > 1_000_000:
                raise RuntimeError('External response too large')
        return bytes(body)


def wikipedia(query):
    import json
    payload = json.loads(_get('https://en.wikipedia.org/w/api.php', {
        'action':'query','generator':'search','gsrsearch':query[:250],'gsrlimit':3,
        'prop':'extracts|info','exintro':1,'explaintext':1,'inprop':'url','format':'json'}))
    docs = []
    for page in sorted(payload.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('index',999)):
        url = page.get('fullurl') or 'https://en.wikipedia.org/wiki/' + quote(page.get('title','').replace(' ','_'))
        text = page.get('extract','')[:3000]
        if text:
            docs.extend(chunk_documents([Document(text, {'source':url,'url':url,'title':page.get('title','Wikipedia'),'source_type':'wikipedia','source_id':digest(url)})]))
    return docs[:6]


def arxiv(query):
    # Treat the search as words, not a user-provided arXiv query language program.
    words = re.findall(r'\w+',query[:250])[:15]
    if not words:
        return []
    raw = _get('https://export.arxiv.org/api/query',{'search_query':' AND '.join('all:'+w for w in words),'start':0,'max_results':3})
    root = ET.fromstring(raw)
    ns = {'a':'http://www.w3.org/2005/Atom'}
    docs = []
    for e in root.findall('a:entry',ns):
        url = (e.findtext('a:id',default='',namespaces=ns) or '').replace('http://','https://',1)
        title = ' '.join(e.findtext('a:title',default='',namespaces=ns).split())
        body = ' '.join(e.findtext('a:summary',default='',namespaces=ns).split())
        if body:
            docs.extend(chunk_documents([Document(body[:3000],{'source':url,'url':url,'title':title,'source_type':'arxiv','source_id':digest(url)})]))
    return docs[:6]


def search_external(tool, query):
    funcs = {'wikipedia':wikipedia,'arxiv':arxiv}
    if tool not in funcs:
        return []
    try:
        return funcs[tool](query)
    except Exception as exc:
        log.warning('External tool %s unavailable (%s)', tool,type(exc).__name__)
        return []
