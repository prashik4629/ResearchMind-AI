"""Bounded, page-aware ingestion. Files are processed in memory."""
import hashlib
import io
import json
import os
import re
from pathlib import Path
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from src.config import ROOT, Config, AppError, flag

MAX_FILE = 20 * 1024 * 1024
MAX_PAGES = 200
MAX_VISUAL_PAGES = 8
MAX_TEXT_CHARS = 2_000_000
EXTENSIONS = {'.pdf', '.txt', '.md', '.png', '.jpg', '.jpeg', '.webp'}

@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode('utf-8')).hexdigest()


def safe_url(url):
    try:
        p = urlsplit(url)
        return p.scheme == 'https' and bool(p.hostname) and not p.username and not p.password
    except ValueError:
        return False


def chunk_documents(documents, size=1000, overlap=150):
    if not 0 <= overlap < size or size < 200:
        raise ValueError('Invalid chunk settings')
    out, seen = [], set()
    for doc in documents:
        text = re.sub(r'\r\n?', '\n', doc.page_content).strip()
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                low = start + size // 2
                candidates = [text.rfind(s, low, end) for s in ('\n\n', '\n', '. ', ' ')]
                for pos in candidates:
                    if pos >= low:
                        end = pos + 1
                        break
            body = text[start:end].strip()
            meta = dict(doc.metadata)
            identity = digest(json.dumps([meta.get('source_id'), meta.get('source'), meta.get('page_number'), meta.get('modality'), start, body], ensure_ascii=False))
            if body and identity not in seen:
                seen.add(identity)
                meta.update(chunk_id=identity, start_index=start, chunk_index=len(out))
                out.append(Document(body, meta))
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
    return out


def _image_png(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 20_000_000:
            raise AppError('Image exceeds the 20 megapixel limit.')
        im = im.convert('RGB')
        im.thumbnail((1400, 1400))
        buffer = io.BytesIO()
        im.save(buffer, 'PNG')
        return buffer.getvalue()


def load_bytes(name, data, vision=None):
    name = Path(name.replace('\\', '/')).name
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS or not data or len(data) > MAX_FILE:
        raise AppError('Unsupported, empty or oversized file (20 MB limit).')
    base = {'source': name, 'title': name, 'file_name': name, 'source_id': digest(data), 'source_type': ext[1:]}
    docs, warnings = [], []
    if ext in {'.txt', '.md'}:
        try:
            text = data.decode('utf-8-sig')
        except UnicodeError:
            raise AppError('Text files must use UTF-8 encoding.') from None
        docs.append(Document(text[:MAX_TEXT_CHARS], dict(base)))
        if len(text) > MAX_TEXT_CHARS:
            warnings.append(f'{name}: text truncated at {MAX_TEXT_CHARS} characters.')
    elif ext == '.pdf':
        from pypdf import PdfReader
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise AppError('Encrypted PDFs are not supported.')
            if len(reader.pages) > MAX_PAGES:
                raise AppError(f'PDF exceeds {MAX_PAGES} pages.')
            visual = None
            if vision is not None:
                import pymupdf
                visual = pymupdf.open(stream=data, filetype='pdf')
            visual_count = 0
            remaining = MAX_TEXT_CHARS
            try:
                for i, page in enumerate(reader.pages):
                    text = (page.extract_text() or '').strip()
                    meta = dict(base, page_number=i+1)
                    if text and remaining:
                        body = text[:remaining]
                        remaining -= len(body)
                        docs.append(Document(body, dict(meta, modality='text')))
                    if not text and vision is None:
                        warnings.append(f'{name} page {i+1}: no extractable text; enable visual processing for scans.')
                    if visual is not None and visual_count < MAX_VISUAL_PAGES:
                        # Explicit vision opt-in: inspect scans and illustrated pages.
                        vp = visual[i]
                        if len(text) < 80 or vp.get_images(full=True) or vp.get_drawings():
                            visual_count += 1
                            scale = min(1.5, 1400 / max(vp.rect.width, vp.rect.height, 1))
                            pix = vp.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                            caption = vision.vision(pix.tobytes('png'))
                            if caption.strip():
                                docs.append(Document(caption[:6000], dict(meta, modality='vision-derived')))
                if remaining == 0:
                    warnings.append(f'{name}: text extraction reached its character limit.')
                if visual_count == MAX_VISUAL_PAGES:
                    warnings.append(f'{name}: visual processing capped at {MAX_VISUAL_PAGES} pages.')
            finally:
                if visual is not None:
                    visual.close()
        except AppError:
            raise
        except Exception as exc:
            raise AppError(f'Could not read PDF ({type(exc).__name__}).') from None
    else:
        if vision is None:
            raise AppError('Enable visual processing to ingest images.')
        try:
            caption = vision.vision(_image_png(data))
        except AppError:
            raise
        except Exception:
            raise AppError('Invalid image file.') from None
        docs.append(Document(caption[:6000], dict(base, modality='vision-derived')))
    chunks = chunk_documents(docs)
    if not chunks:
        raise AppError('No usable text extracted. For scans, enable visual processing.')
    return chunks, warnings


def load_website(url):
    """Only called on trusted local URL configuration; no arbitrary user URL fetch."""
    import requests
    from bs4 import BeautifulSoup
    if not safe_url(url):
        raise AppError('Only HTTPS URLs are supported in local URL configuration.')
    with requests.get(url, headers={'User-Agent': 'ResearchMindAI/1.0'}, timeout=(8, 20), stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise AppError(f'Website returned HTTP {response.status_code}.')
        data = bytearray()
        for part in response.iter_content(65536):
            data.extend(part)
            if len(data) > 4_000_000:
                raise AppError('Website response too large.')
    soup = BeautifulSoup(bytes(data), 'html.parser')
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'noscript']):
        tag.decompose()
    section = soup.find('article') or soup.find('main') or soup
    title = soup.title.get_text(' ', strip=True) if soup.title else url
    text = section.get_text('\n', strip=True)[:MAX_TEXT_CHARS]
    return chunk_documents([Document(text, {'source': url, 'url': url, 'source_id': digest(url), 'title': title, 'source_type': 'web'})])


def load_base(urls=None, root=ROOT):
    docs, warnings = [], []
    for path in sorted((root / 'data').glob('*')):
        if path.suffix.lower() not in {'.pdf', '.txt', '.md'} or path.name in {'url.txt', 'urls.txt'}:
            continue
        try:
            if path.stat().st_size > MAX_FILE:
                raise AppError('File too large.')
            chunks, notes = load_bytes(path.name, path.read_bytes())
            docs.extend(chunks); warnings.extend(notes)
        except AppError as exc:
            warnings.append(f'{path.name}: {exc}')
    if urls is None:
        path = root / 'data' / 'url.txt'
        if not path.exists():
            path = root / 'data' / 'urls.txt'
        urls = [x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.lstrip().startswith('#')] if path.exists() else Config.DEFAULT_URLS
    if flag('RAG_LOAD_WEB'):
        for url in dict.fromkeys(urls):
            try:
                docs.extend(load_website(url))
            except Exception as exc:
                warnings.append(f'Configured website unavailable ({type(exc).__name__}): {url}')
    unique = {doc.metadata['chunk_id']: doc for doc in docs}
    return list(unique.values()), warnings
