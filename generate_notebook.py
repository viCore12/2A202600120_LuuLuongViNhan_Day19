"""Generates graphrag_lab.ipynb for Lab Day 19 (Neo4j edition)."""
import json

def code_cell(source):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": source}

def md_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}

# ─── Cell content ────────────────────────────────────────────────────────────

TITLE = """\
# Lab Day 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

**Sinh viên:** Luu Luong Vi Nhan &nbsp;|&nbsp; **MSSV:** 2A202600120

**Stack:**
- **Graph DB:** Neo4j (Cypher queries, 2-hop BFS)
- **LLM Extraction:** gpt-4o-mini
- **LLM Answering:** gpt-4o
- **Flat RAG baseline:** ChromaDB + sentence-transformers (offline)
- **Visualization:** Neo4j Browser + Matplotlib

**Pipeline:**
1. Entity & Relation Extraction → Triples (gpt-4o-mini)
2. Graph Construction → Neo4j (MERGE nodes & relationships)
3. GraphRAG: Cypher 2-hop traversal → context → gpt-4o
4. Flat RAG: vector search → context → gpt-4o
5. Benchmark 20 câu hỏi multi-hop
6. Phân tích chi phí (token, time, USD)
"""

INSTALL = """\
%pip install -q openai neo4j networkx matplotlib chromadb sentence-transformers pandas\
"""

IMPORTS = """\
import os, json, time, re
import networkx as nx          # dùng cho layout visualization only
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from openai import OpenAI
from neo4j import GraphDatabase

client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
print(f'OpenAI key present: {bool(os.environ.get(\"OPENAI_API_KEY\"))}')

# Token counters (indexing phase)
indexing_tokens = {'input': 0, 'output': 0}
total_indexing_time = 0.0\
"""

NEO4J_SETUP_MD = """\
---
## Thiết lập Neo4j

**Yêu cầu:** Neo4j phải đang chạy trước khi chạy cell này.

```bash
# Docker (khuyên dùng):
docker run -d --name neo4j \\
  -p 7474:7474 -p 7687:7687 \\
  -e NEO4J_AUTH=neo4j/password \\
  neo4j:5
```
Hoặc dùng **Neo4j Desktop** → tạo project → Start database.

- **Browser UI:** http://localhost:7474
- **Bolt URI:** bolt://localhost:7687\
"""

NEO4J_SETUP = """\
import re

NEO4J_URI      = os.environ.get('NEO4J_URI',      'bolt://localhost:7687')
NEO4J_USER     = os.environ.get('NEO4J_USER',     'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password')

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
try:
    driver.verify_connectivity()
    print(f'Neo4j connected: {NEO4J_URI}')
except Exception as e:
    print(f'ERROR: {e}')
    print('Start Neo4j first: docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5')
    raise\
"""

PART1_MD = """\
---
## Phần 1: Tech Company Corpus

10 đoạn văn về các công ty công nghệ lớn (OpenAI, Google, Microsoft, Apple, Meta,
Amazon, NVIDIA, Tesla, Samsung, Intel). Mỗi đoạn ~120 từ, tổng ~1 200 từ.\
"""

CORPUS = """\
corpus_texts = {
    'openai': (
        'OpenAI is an artificial intelligence research company founded in December 2015. '
        'It was co-founded by Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, '
        'Wojciech Zaremba, and John Schulman. Sam Altman serves as the CEO of OpenAI. '
        'Microsoft has invested over 13 billion dollars in OpenAI, making Microsoft the '
        'largest investor in OpenAI. OpenAI developed GPT-4, one of the most powerful '
        'large language models ever created. ChatGPT, a product developed by OpenAI, '
        'became the fastest-growing consumer application in history. OpenAI also created '
        'DALL-E for image generation and Whisper for speech recognition. OpenAI trains '
        'its models using NVIDIA H100 and A100 GPUs.'
    ),
    'google': (
        'Google was founded in September 1998 by Larry Page and Sergey Brin while they '
        'were PhD students at Stanford University. Sundar Pichai is the current CEO of '
        'Google and also serves as CEO of its parent company Alphabet. Google acquired '
        'YouTube in 2006 for 1.65 billion dollars, making YouTube a subsidiary of Google. '
        'Google acquired DeepMind, an AI research laboratory, in 2014. DeepMind is known '
        'for developing AlphaGo and AlphaFold. Gemini is Google flagship large language '
        'model developed by Google. Google operates Google Search, the world most popular '
        'search engine. Samsung has partnered with Google to integrate Google Assistant '
        'into Samsung Galaxy devices.'
    ),
    'microsoft': (
        'Microsoft was founded by Bill Gates and Paul Allen in April 1975. Satya Nadella '
        'became CEO of Microsoft in 2014, succeeding Steve Ballmer. Microsoft acquired '
        'GitHub in 2018 for 7.5 billion dollars, making GitHub a subsidiary of Microsoft. '
        'Microsoft invested 13 billion dollars in OpenAI and integrated OpenAI technology '
        'into its products. Microsoft Azure is the company cloud computing platform and '
        'one of the largest cloud platforms in the world. Microsoft Copilot is an AI '
        'assistant developed by Microsoft using OpenAI GPT technology. Microsoft also '
        'owns LinkedIn, the professional networking platform acquired in 2016.'
    ),
    'apple': (
        'Apple was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in April 1976. '
        'Tim Cook became CEO of Apple in 2011 after Steve Jobs passed away. Apple '
        'developed the iPhone in 2007, which revolutionized the smartphone industry. '
        'Apple created the App Store in 2008 as a marketplace for iOS applications. '
        'Apple designed the M1 chip in 2020 to replace Intel processors in Mac computers. '
        'The M1 chip uses ARM architecture and delivers superior performance and energy '
        'efficiency. Apple also produces the iPad, MacBook, Apple Watch, and AirPods. '
        'Apple silicon includes the M1, M2, and M3 chip families.'
    ),
    'meta': (
        'Meta Platforms, formerly known as Facebook, was founded by Mark Zuckerberg in '
        '2004. Mark Zuckerberg serves as CEO and Chairman of Meta. Meta acquired Instagram '
        'in 2012 for approximately 1 billion dollars. Meta acquired WhatsApp in 2014 for '
        'approximately 19 billion dollars. Meta developed LLaMA, an open-source large '
        'language model family released to researchers. Meta is heavily investing in the '
        'Metaverse, a virtual reality and augmented reality platform. Meta also owns '
        'Oculus, the virtual reality headset manufacturer acquired in 2014.'
    ),
    'amazon': (
        'Amazon was founded by Jeff Bezos in July 1994 in Seattle, Washington. Andy Jassy '
        'became CEO of Amazon in 2021, succeeding Jeff Bezos who became Executive Chairman. '
        'Amazon Web Services, known as AWS, is Amazon cloud computing subsidiary and the '
        'market leader in cloud services worldwide. Alexa is Amazon voice assistant, '
        'integrated into Amazon Echo smart speaker devices. Amazon acquired Whole Foods '
        'Market in 2017 for 13.7 billion dollars, expanding into physical retail. Amazon '
        'Prime is a subscription service offering free shipping, video streaming, and music. '
        'Amazon also owns Twitch, the live streaming platform acquired in 2014.'
    ),
    'nvidia': (
        'NVIDIA was founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. '
        'Jensen Huang serves as CEO and President of NVIDIA. NVIDIA developed CUDA, a '
        'parallel computing platform and programming model that enables GPU-accelerated '
        'computing. NVIDIA A100 and H100 GPUs are the primary hardware used by AI '
        'companies to train large language models. OpenAI, Microsoft, and Google all use '
        'NVIDIA GPUs extensively for AI model training. NVIDIA market capitalization '
        'surpassed 3 trillion dollars in 2024, making it one of the most valuable '
        'companies in the world. NVIDIA also produces GeForce gaming GPUs and the '
        'DGX AI supercomputer systems.'
    ),
    'tesla': (
        'Tesla was originally founded by Martin Eberhard and Marc Tarpenning in 2003. '
        'Elon Musk joined Tesla as chairman and largest shareholder, providing early '
        'funding and later becoming CEO. Tesla is the leading manufacturer of electric '
        'vehicles including the Model S, Model 3, Model X, Model Y, and Cybertruck. '
        'Tesla developed Autopilot, an advanced driver assistance and semi-autonomous '
        'driving system powered by neural networks. Tesla built the Dojo supercomputer '
        'specifically for training autonomous driving AI models at scale. Elon Musk also '
        'founded SpaceX, a private aerospace company, and co-founded OpenAI in 2015.'
    ),
    'samsung': (
        'Samsung Electronics is a South Korean multinational technology company and a '
        'subsidiary of the Samsung Group conglomerate. Lee Jae-yong, also known as Jay Y. '
        'Lee, is the Executive Chairman of Samsung Electronics. Samsung is one of the '
        'world largest manufacturers of semiconductors, memory chips, and NAND flash '
        'storage. Samsung produces the Galaxy series of smartphones, which compete '
        'directly with Apple iPhone. Samsung has partnered with Google to integrate '
        'Google services and Google Assistant into Galaxy devices. Samsung manufactures '
        'OLED displays used in both iPhones and Galaxy smartphones. Samsung Foundry '
        'produces chips for companies including NVIDIA, Qualcomm, and IBM.'
    ),
    'intel': (
        'Intel was founded by Gordon Moore and Robert Noyce in 1968 in Mountain View, '
        'California. Pat Gelsinger became CEO of Intel in February 2021. Intel is '
        'historically known for its Core processor series widely used in laptops and '
        'desktop computers. Intel has faced significant competitive pressure from AMD, '
        'Apple M1 chips, and NVIDIA in recent years. Intel is investing heavily in new '
        'fabrication facilities through Intel Foundry Services to compete with TSMC. '
        'TSMC, Samsung Foundry, and Intel are the three leading semiconductor '
        'manufacturers globally. Intel data center GPU business has been severely '
        'impacted by NVIDIA dominance in the AI accelerator market.'
    ),
}

print(f'Corpus: {len(corpus_texts)} documents')
for name, text in corpus_texts.items():
    print(f'  {name}: {len(text.split())} words')\
"""

PART2_MD = """\
---
## Phần 2: Entity & Relation Extraction (Indexing)

Dùng `gpt-4o-mini` để trích xuất triples `(Subject, Predicate, Object)` từ mỗi đoạn.
Output: `{"triples": [{"subject": ..., "predicate": "RELATION_TYPE", "object": ...}]}`\
"""

EXTRACT_FN = """\
EXTRACT_SYSTEM = (
    'You are a knowledge graph expert. Extract named entities and their '
    'relationships from text as structured triples.'
)

EXTRACT_USER_TMPL = (
    'Extract ALL entities and relationships from the text below.\\n'
    'Return a JSON object: {{"triples": [{{"subject":"...","predicate":"...","object":"..."}},...]}}.\\n'
    'Use UPPERCASE_WITH_UNDERSCORES predicates: FOUNDED_BY, CEO_OF, ACQUIRED_BY, '
    'INVESTED_IN, DEVELOPED_BY, SUBSIDIARY_OF, PARTNERED_WITH, MANUFACTURES, OWNS, '
    'USES, COMPETES_WITH, TRAINS_ON.\\n'
    'Only extract named entities (companies, people, products, technologies).\\n\\n'
    'Text: {text}'
)


def extract_triples(text, model='gpt-4o-mini'):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': EXTRACT_SYSTEM},
            {'role': 'user',   'content': EXTRACT_USER_TMPL.format(text=text)},
        ],
        response_format={'type': 'json_object'},
        temperature=0,
    )
    content = response.choices[0].message.content
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            triples = parsed
        elif 'triples' in parsed:
            triples = parsed['triples']
        else:
            triples = list(parsed.values())[0] if parsed else []
    except Exception:
        triples = []
    return triples, response.usage\
"""

RUN_EXTRACT = """\
all_triples = []
t0 = time.time()

for company, text in corpus_texts.items():
    print(f'Extracting: {company}...', end=' ', flush=True)
    triples, usage = extract_triples(text)
    all_triples.extend(triples)
    indexing_tokens['input']  += usage.prompt_tokens
    indexing_tokens['output'] += usage.completion_tokens
    print(f'{len(triples)} triples')

total_indexing_time = time.time() - t0
print(f'\\nTotal triples : {len(all_triples)}')
print(f'Input tokens  : {indexing_tokens[\"input\"]:,}')
print(f'Output tokens : {indexing_tokens[\"output\"]:,}')
print(f'Indexing time : {total_indexing_time:.1f}s')

print('\\nSample triples:')
for t in all_triples[:6]:
    print(f'  ({t.get(\"subject\",\"?\")}) --[{t.get(\"predicate\",\"?\")}]--> ({t.get(\"object\",\"?\")})')\
"""

PART3_MD = """\
---
## Phần 3: Graph Construction (Neo4j)

Đưa toàn bộ triples vào **Neo4j** qua Cypher `MERGE`.
- `MERGE (a:Entity {name: $s})` – deduplication tự động
- `MERGE (a)-[:RELATION_TYPE]->(b)` – cạnh có hướng

**Visualization:** Xem đồ thị trong Neo4j Browser http://localhost:7474
```cypher
MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 150
```\
"""

BUILD_GRAPH = """\
def sanitize_rel(rel_type):
    '''Ensure relationship type only contains valid Cypher identifier chars.'''
    clean = re.sub(r'[^A-Z0-9_]', '_', rel_type.upper().replace(' ', '_'))
    return clean or 'RELATED_TO'


def build_neo4j_graph(triples, driver):
    inserted = skipped = 0

    with driver.session() as session:
        session.run('MATCH (n) DETACH DELETE n')
        print('Cleared existing graph.')

        for t in triples:
            s = str(t.get('subject', '')).strip()
            p = sanitize_rel(str(t.get('predicate', 'RELATED_TO')))
            o = str(t.get('object',  '')).strip()

            if not s or not o or len(s) > 80 or len(o) > 80:
                skipped += 1
                continue

            # Relationship type cannot be parameterised in Cypher – build dynamically
            cypher = (
                f'MERGE (a:Entity {{name: $s}}) '
                f'MERGE (b:Entity {{name: $o}}) '
                f'MERGE (a)-[:{p}]->(b)'
            )
            session.run(cypher, s=s, o=o)
            inserted += 1

    with driver.session() as session:
        n_count = session.run('MATCH (n) RETURN count(n) AS c').single()['c']
        e_count = session.run('MATCH ()-[r]->() RETURN count(r) AS c').single()['c']

    print(f'Neo4j graph ready: {n_count} nodes, {e_count} edges')
    print(f'({inserted} triples inserted, {skipped} skipped)')
    return n_count, e_count

build_neo4j_graph(all_triples, driver)\
"""

VISUALIZE = """\
# Pull all edges from Neo4j for matplotlib visualization
with driver.session() as session:
    rows = session.run(
        'MATCH (n:Entity)-[r]->(m:Entity) RETURN n.name AS s, type(r) AS p, m.name AS o'
    )
    edges_data = [(r['s'], r['p'], r['o']) for r in rows]

print(f'Pulled {len(edges_data)} edges from Neo4j')

# Build a local NetworkX graph for spring_layout only (not for querying)
G_viz = nx.DiGraph()
for s, p, o in edges_data:
    G_viz.add_edge(s, o, relation=p)

COMPANY_NODES = {
    'OpenAI','Google','Microsoft','Apple','Meta','Amazon','NVIDIA','Tesla',
    'Samsung','Intel','Alphabet','Facebook','AWS','DeepMind','GitHub',
    'YouTube','Instagram','WhatsApp','LinkedIn','Oculus','Twitch',
    'Amazon Web Services','Samsung Electronics','Samsung Foundry',
    'Meta Platforms','Samsung Group',
}
PERSON_PREFIXES = (
    'Sam ','Elon ','Satya ','Bill ','Sundar ','Tim ','Mark ','Jeff ',
    'Andy ','Jensen ','Larry ','Sergey ','Steve ','Pat ','Lee ','Greg ',
    'Ilya ','Paul ','Martin ','Marc ','Gordon ','Robert ',
)

node_colors = []
for node in G_viz.nodes:
    if node in COMPANY_NODES:
        node_colors.append('#AED6F1')
    elif any(node.startswith(px) for px in PERSON_PREFIXES):
        node_colors.append('#A9DFBF')
    else:
        node_colors.append('#FAD7A0')

plt.figure(figsize=(26, 18))
pos = nx.spring_layout(G_viz, k=2.5, seed=42, iterations=60)

nx.draw_networkx_nodes(G_viz, pos, node_color=node_colors, node_size=1800, alpha=0.85)
nx.draw_networkx_labels(G_viz, pos, font_size=7, font_weight='bold')
nx.draw_networkx_edges(G_viz, pos, edge_color='#888', arrows=True,
                       arrowsize=14, connectionstyle='arc3,rad=0.08', alpha=0.55)
edge_labels = {(u, v): d['relation'] for u, v, d in G_viz.edges(data=True)}
nx.draw_networkx_edge_labels(G_viz, pos, edge_labels=edge_labels, font_size=5.5, alpha=0.8)

patches = [
    mpatches.Patch(color='#AED6F1', label='Company / Product'),
    mpatches.Patch(color='#A9DFBF', label='Person'),
    mpatches.Patch(color='#FAD7A0', label='Other Entity'),
]
plt.legend(handles=patches, loc='upper left', fontsize=11)
plt.title('Tech Company Knowledge Graph (Neo4j)', fontsize=18, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()
plt.savefig('knowledge_graph.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: knowledge_graph.png')
print()
print('Neo4j Browser full visualization:')
print('  URL    : http://localhost:7474')
print('  Cypher : MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 150')\
"""

PART4_MD = """\
---
## Phần 4: GraphRAG Querying (Cypher 2-hop)

**Thay thế `nx.ego_graph` bằng Cypher:**

```cypher
MATCH (start:Entity {name: $name})
OPTIONAL MATCH (start)-[*1..2]-(neighbor:Entity)
WITH [start] + collect(DISTINCT neighbor) AS all_nodes
UNWIND all_nodes AS n
MATCH (n)-[r]->(m) WHERE m IN all_nodes
RETURN DISTINCT n.name AS subject, type(r) AS predicate, m.name AS object
LIMIT 120
```

Fuzzy entity matching cũng dùng Cypher: `toLower(n.name) CONTAINS toLower($e)`\
"""

GRAPHRAG_FNS = """\
# ── Cypher helpers ───────────────────────────────────────────────────────────

def find_nodes_neo4j(entity, driver, limit=2):
    '''Fuzzy-match entity name in Neo4j (case-insensitive substring).'''
    with driver.session() as session:
        result = session.run(
            'MATCH (n:Entity) '
            'WHERE toLower(n.name) CONTAINS toLower($e) '
            '   OR toLower($e) CONTAINS toLower(n.name) '
            'RETURN n.name AS name '
            'ORDER BY CASE WHEN toLower(n.name)=toLower($e) THEN 0 ELSE 1 END, '
            '         size(n.name) '
            'LIMIT $lim',
            e=entity, lim=limit
        )
        return [r['name'] for r in result]


def get_2hop_context(node_name, driver):
    '''2-hop Cypher BFS: returns textualized subgraph edges.'''
    cypher = (
        'MATCH (start:Entity {name: $name}) '
        'OPTIONAL MATCH (start)-[*1..2]-(neighbor:Entity) '
        'WITH [start] + collect(DISTINCT neighbor) AS all_nodes '
        'UNWIND all_nodes AS n '
        'MATCH (n)-[r]->(m) '
        'WHERE m IN all_nodes '
        'RETURN DISTINCT n.name AS subject, type(r) AS predicate, m.name AS object '
        'LIMIT 120'
    )
    with driver.session() as session:
        result = session.run(cypher, name=node_name)
        lines = [
            f'{r[\"subject\"]} --[{r[\"predicate\"]}]--> {r[\"object\"]}'
            for r in result
        ]
    return '\\n'.join(lines)


# ── Entity extraction from question ──────────────────────────────────────────

def extract_query_entities(question, model='gpt-4o-mini'):
    response = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': (
            'Extract the main named entities (company names, person names, product names) '
            'from this question. Return ONLY a JSON object: {"entities": ["...", ...]}\\n'
            f'Question: {question}'
        )}],
        response_format={'type': 'json_object'},
        temperature=0,
    )
    parsed = json.loads(response.choices[0].message.content)
    return parsed.get('entities', []), response.usage


# ── GraphRAG query ────────────────────────────────────────────────────────────

def graphrag_query(question, driver, model='gpt-4o'):
    t0  = time.time()
    tok = {'input': 0, 'output': 0}

    # Step 1: Extract entities from question
    entities, u1 = extract_query_entities(question)
    tok['input']  += u1.prompt_tokens
    tok['output'] += u1.completion_tokens

    # Steps 2-3: Find nodes + Cypher 2-hop BFS
    context_parts = []
    found_nodes   = []
    for entity in entities:
        matched = find_nodes_neo4j(entity, driver)
        found_nodes.extend(matched)
        for node_name in matched:
            ctx = get_2hop_context(node_name, driver)
            if ctx:
                context_parts.append(ctx)

    context = '\\n'.join(context_parts) if context_parts else 'No relevant info in graph.'

    # Steps 4-5: LLM answers from graph context
    prompt = (
        'Answer the question based ONLY on the knowledge graph context below.\\n'
        'Format: Entity1 --[RELATION]--> Entity2\\n\\n'
        f'Context:\\n{context}\\n\\n'
        f'Question: {question}\\n\\n'
        'Give a concise factual answer. '
        'If not in context, say "Insufficient information in knowledge graph."'
    )
    r = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0,
    )
    tok['input']  += r.usage.prompt_tokens
    tok['output'] += r.usage.completion_tokens

    return r.choices[0].message.content.strip(), {
        'tokens': tok, 'time': time.time() - t0, 'nodes': found_nodes,
    }


# ── Quick smoke test ──────────────────────────────────────────────────────────
_q   = 'Who is the CEO of the company that acquired GitHub?'
_ans, _meta = graphrag_query(_q, driver)
print(f'TEST Q: {_q}')
print(f'TEST A: {_ans}')
print(f'Nodes : {_meta[\"nodes\"]}')
print(f'Time  : {_meta[\"time\"]:.2f}s  |  Tokens: {_meta[\"tokens\"]}')\
"""

PART5_MD = """\
---
## Phần 5: Flat RAG (ChromaDB + sentence-transformers)

Embedding offline với `all-MiniLM-L6-v2` – không cần API key.
Top-5 chunks similarity search → gpt-4o trả lời.\
"""

FLAT_RAG = """\
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

print('Loading embedding model (first run downloads ~90 MB)...')
emb_fn    = SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')
chroma    = chromadb.Client()
collection = chroma.create_collection('tech_corpus', embedding_function=emb_fn)

chunks, ids = [], []
for company, text in corpus_texts.items():
    sentences = [s.strip() for s in text.replace('\\n', ' ').split('. ') if s.strip()]
    for i, sent in enumerate(sentences):
        chunks.append(sent)
        ids.append(f'{company}_s{i}')

collection.add(documents=chunks, ids=ids)
print(f'ChromaDB ready: {len(chunks)} chunks indexed')


def flat_rag_query(question, collection, model='gpt-4o', n=5):
    t0  = time.time()
    res = collection.query(query_texts=[question], n_results=n)
    context = '\\n'.join(res['documents'][0])

    prompt = (
        'Answer the question based ONLY on the context below.\\n\\n'
        f'Context:\\n{context}\\n\\n'
        f'Question: {question}\\n\\n'
        'Give a concise factual answer. '
        'If not in context, say "Insufficient information in context."'
    )
    r = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0,
    )
    tok = {'input': r.usage.prompt_tokens, 'output': r.usage.completion_tokens}
    return r.choices[0].message.content.strip(), {'tokens': tok, 'time': time.time() - t0}


# Quick test
_q2 = 'Who is the CEO of the company that acquired GitHub?'
_ans2, _meta2 = flat_rag_query(_q2, collection)
print(f'TEST A (Flat): {_ans2}')\
"""

PART6_MD = """\
---
## Phần 6: Benchmark – 20 câu hỏi phức tạp (Multi-hop)

Các câu hỏi yêu cầu ≥ 2 bước suy luận.
**GraphRAG** dùng Cypher 2-hop qua Neo4j.
**Flat RAG** chỉ tìm kiếm vector similarity.\
"""

BENCHMARK_QS = """\
benchmark_questions = [
    {'q': 'Who is the CEO of the company that acquired GitHub?',
     'expected': 'Satya Nadella (Microsoft acquired GitHub)', 'hops': 2},

    {'q': 'Which company invested in OpenAI and what AI assistant product did they release?',
     'expected': 'Microsoft invested; released Microsoft Copilot', 'hops': 2},

    {'q': 'Elon Musk is CEO of Tesla. What AI company did he co-found?',
     'expected': 'OpenAI', 'hops': 2},

    {'q': 'Which company owns DeepMind and who is the CEO of that parent company?',
     'expected': 'Google owns DeepMind; Sundar Pichai is CEO', 'hops': 2},

    {'q': 'Whose GPU hardware is primarily used to train OpenAI models?',
     'expected': 'NVIDIA (H100 and A100 GPUs)', 'hops': 2},

    {'q': 'What messaging app was acquired by the company that also owns Instagram?',
     'expected': 'WhatsApp (both owned by Meta)', 'hops': 2},

    {'q': 'Who founded Google and what is the name of their current CEO?',
     'expected': 'Larry Page and Sergey Brin; Sundar Pichai is CEO', 'hops': 2},

    {'q': 'What cloud platform does the company that invested in OpenAI operate?',
     'expected': 'Microsoft Azure', 'hops': 2},

    {'q': 'What supercomputer did the company led by Elon Musk build for AI training?',
     'expected': 'Tesla built the Dojo supercomputer', 'hops': 2},

    {'q': 'Which company developed the M1 chip and who is their current CEO?',
     'expected': 'Apple developed M1; Tim Cook is CEO', 'hops': 2},

    {'q': 'What video platform is owned by the same company that owns DeepMind?',
     'expected': 'YouTube (both owned by Google)', 'hops': 2},

    {'q': 'Which AI company released the open-source LLaMA language model?',
     'expected': 'Meta', 'hops': 1},

    {'q': 'What parallel computing framework was created by the company whose GPUs train GPT-4?',
     'expected': 'NVIDIA created CUDA', 'hops': 2},

    {'q': 'Who is the CEO of Amazon and what cloud service does Amazon operate?',
     'expected': 'Andy Jassy; Amazon operates AWS', 'hops': 1},

    {'q': 'What ARM-based chip did the company founded by Steve Jobs create to replace Intel?',
     'expected': 'Apple created the M1 chip', 'hops': 2},

    {'q': 'What professional networking platform is owned by the company that acquired GitHub?',
     'expected': 'LinkedIn (both owned by Microsoft)', 'hops': 2},

    {'q': 'Which phone manufacturer partnered with Google to integrate Google Assistant?',
     'expected': 'Samsung', 'hops': 1},

    {'q': 'What is the name of the voice assistant created by the company that founded AWS?',
     'expected': 'Alexa (Amazon owns AWS and created Alexa)', 'hops': 2},

    {'q': 'Who leads the company that manufactures Galaxy smartphones and supplies chips to NVIDIA?',
     'expected': 'Lee Jae-yong leads Samsung', 'hops': 2},

    {'q': 'What OLED display manufacturer also produces chips for NVIDIA through its foundry?',
     'expected': 'Samsung', 'hops': 2},
]

print(f'Benchmark: {len(benchmark_questions)} questions ready')\
"""

RUN_BENCHMARK = """\
results             = []
graphrag_tok        = {'input': 0, 'output': 0}
flat_tok            = {'input': 0, 'output': 0}
graphrag_time_total = 0.0
flat_time_total     = 0.0

for i, item in enumerate(benchmark_questions, 1):
    q = item['q']
    print(f'[{i:02d}/20] {q[:65]}...')

    g_ans, g_meta = graphrag_query(q, driver)
    graphrag_tok['input']  += g_meta['tokens']['input']
    graphrag_tok['output'] += g_meta['tokens']['output']
    graphrag_time_total    += g_meta['time']

    f_ans, f_meta = flat_rag_query(q, collection)
    flat_tok['input']  += f_meta['tokens']['input']
    flat_tok['output'] += f_meta['tokens']['output']
    flat_time_total    += f_meta['time']

    results.append({
        'No': i,
        'Question': q,
        'Expected': item['expected'],
        'Hops': item['hops'],
        'Flat RAG': f_ans,
        'GraphRAG (Neo4j)': g_ans,
    })

print(f'\\nDone: {len(results)} questions answered')\
"""

SHOW_RESULTS = """\
df = pd.DataFrame(results).set_index('No')
pd.set_option('display.max_colwidth', 90)
pd.set_option('display.max_rows', 25)
print('\\n=== BENCHMARK RESULTS ===')
display(df[['Question', 'Expected', 'Flat RAG', 'GraphRAG (Neo4j)']])\
"""

PART7_MD = """\
---
## Phần 7: Phân tích Chi phí & Hiệu Suất

| Model | Input | Output |
|---|---|---|
| gpt-4o-mini | $0.15 / 1M | $0.60 / 1M |
| gpt-4o | $5.00 / 1M | $15.00 / 1M |\
"""

ANALYSIS = """\
MINI_IN  = 0.15  / 1_000_000
MINI_OUT = 0.60  / 1_000_000
GPT4_IN  = 5.00  / 1_000_000
GPT4_OUT = 15.00 / 1_000_000

idx_cost      = indexing_tokens['input'] * MINI_IN + indexing_tokens['output'] * MINI_OUT
graphrag_cost = graphrag_tok['input'] * GPT4_IN + graphrag_tok['output'] * GPT4_OUT
flat_cost     = flat_tok['input']     * GPT4_IN + flat_tok['output']     * GPT4_OUT
total_cost    = idx_cost + graphrag_cost + flat_cost

print('=' * 64)
print('  PHÂN TÍCH CHI PHÍ & HIỆU SUẤT – LAB DAY 19 (NEO4J EDITION)')
print('=' * 64)
print(f'\\n[INDEXING] gpt-4o-mini – {len(corpus_texts)} documents')
print(f'  Input tokens : {indexing_tokens[\"input\"]:>8,}')
print(f'  Output tokens: {indexing_tokens[\"output\"]:>8,}')
print(f'  Cost         : ${idx_cost:.4f}')
print(f'  Time         : {total_indexing_time:.1f}s')

print(f'\\n[FLAT RAG] gpt-4o – 20 queries (ChromaDB vector search)')
print(f'  Input tokens : {flat_tok[\"input\"]:>8,}')
print(f'  Output tokens: {flat_tok[\"output\"]:>8,}')
print(f'  Cost         : ${flat_cost:.4f}')
print(f'  Avg time/q   : {flat_time_total/20:.2f}s')

print(f'\\n[GRAPHRAG] gpt-4o – 20 queries (Neo4j Cypher 2-hop BFS)')
print(f'  Input tokens : {graphrag_tok[\"input\"]:>8,}')
print(f'  Output tokens: {graphrag_tok[\"output\"]:>8,}')
print(f'  Cost         : ${graphrag_cost:.4f}')
print(f'  Avg time/q   : {graphrag_time_total/20:.2f}s')

print(f'\\n[TOTAL COST]: ${total_cost:.4f}')
print('=' * 64)

# ── Charts ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].bar(
    ['Flat RAG', 'GraphRAG\\n(Neo4j)'],
    [flat_tok['input'] + flat_tok['output'],
     graphrag_tok['input'] + graphrag_tok['output']],
    color=['#E74C3C', '#2E86C1'], edgecolor='white', width=0.5,
)
axes[0].set_title('Total Query Tokens\\n(20 questions)', fontweight='bold')
axes[0].set_ylabel('Tokens')

axes[1].bar(
    ['Flat RAG', 'GraphRAG\\n(Neo4j)'],
    [flat_time_total, graphrag_time_total],
    color=['#E74C3C', '#2E86C1'], edgecolor='white', width=0.5,
)
axes[1].set_title('Total Query Time\\n(seconds)', fontweight='bold')
axes[1].set_ylabel('Seconds')

axes[2].bar(
    ['Indexing\\n(mini)', 'Flat RAG\\n(gpt-4o)', 'GraphRAG\\n(gpt-4o)'],
    [idx_cost, flat_cost, graphrag_cost],
    color=['#F39C12', '#E74C3C', '#2E86C1'], edgecolor='white', width=0.5,
)
axes[2].set_title('Cost Breakdown\\n(USD)', fontweight='bold')
axes[2].set_ylabel('USD ($)')

plt.suptitle('GraphRAG (Neo4j) vs Flat RAG – Performance & Cost',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('cost_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: cost_analysis.png')\
"""

# ─── Build notebook ──────────────────────────────────────────────────────────

cells = [
    md_cell(TITLE),
    code_cell(INSTALL),
    code_cell(IMPORTS),
    md_cell(NEO4J_SETUP_MD),
    code_cell(NEO4J_SETUP),
    md_cell(PART1_MD),
    code_cell(CORPUS),
    md_cell(PART2_MD),
    code_cell(EXTRACT_FN),
    code_cell(RUN_EXTRACT),
    md_cell(PART3_MD),
    code_cell(BUILD_GRAPH),
    code_cell(VISUALIZE),
    md_cell(PART4_MD),
    code_cell(GRAPHRAG_FNS),
    md_cell(PART5_MD),
    code_cell(FLAT_RAG),
    md_cell(PART6_MD),
    code_cell(BENCHMARK_QS),
    code_cell(RUN_BENCHMARK),
    code_cell(SHOW_RESULTS),
    md_cell(PART7_MD),
    code_cell(ANALYSIS),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.3",
        },
    },
    "cells": cells,
}

out = "graphrag_lab.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"Created: {out}  ({len(cells)} cells)")
