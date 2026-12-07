"""One canonical citation parser used for generation, verification and display."""
import re
import unicodedata

# Support single and grouped IDs, including full-width and CJK brackets.
PATTERN = re.compile(r'\[\s*([0-9０-９]+(?:\s*[,，、]\s*[0-9０-９]+)*)\s*\]|【\s*([0-9０-９]+(?:\s*[,，、]\s*[0-9０-９]+)*)\s*】|［\s*([0-9０-９]+(?:\s*[,，、]\s*[0-9０-９]+)*)\s*］')


def normalize_citations(answer):
    def replace(match):
        value = next(group for group in match.groups() if group is not None)
        value = unicodedata.normalize('NFKC', value).replace('、', ',')
        # Retain invalid ID 0 or very large IDs for rejection, never clamp/remap.
        return ' '.join('[' + x.strip() + ']' for x in value.split(','))
    return PATTERN.sub(replace, answer or '')


def extract_citations(answer):
    return list(dict.fromkeys(int(x) for x in re.findall(r'\[([0-9]+)\]', normalize_citations(answer))))


def validate_citations(answer, count):
    try:
        ids = extract_citations(answer)
    except ValueError:
        return False, 'Invalid citation number.'
    if not ids:
        return False, 'No citations found.'
    bad = [i for i in ids if not 1 <= i <= count]
    return (False, f'Invalid IDs {bad}; available IDs are 1 to {count}.') if bad else (True, 'Citation IDs valid.')


def evidence_records(answer, docs):
    ok, feedback = validate_citations(answer, len(docs))
    if not ok:
        raise ValueError(feedback)
    return [dict(docs[i-1].metadata, citation_id=i, content=docs[i-1].page_content) for i in extract_citations(answer)]


class CitationManager:
    normalize_citations = staticmethod(normalize_citations)
    extract_citations = staticmethod(extract_citations)
    build_citations = staticmethod(evidence_records)
