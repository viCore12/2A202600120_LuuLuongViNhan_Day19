"""Run full GraphRAG pipeline and print benchmark results."""
import os, json, time, re, sys
from openai import OpenAI
from neo4j import GraphDatabase
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
NEO4J_URI      = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER     = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password')

client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
driver.verify_connectivity()
print("✓ Neo4j connected")

# ── Corpus ────────────────────────────────────────────────────────────────────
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
        'model. Google operates Google Search, the world most popular search engine. '
        'Samsung has partnered with Google to integrate Google Assistant into Galaxy devices.'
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
        'efficiency. Apple also produces the iPad, MacBook, Apple Watch, and AirPods.'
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
        'Market in 2017 for 13.7 billion dollars. Amazon Prime is a subscription service '
        'offering free shipping and video streaming. Amazon also owns Twitch, the live '
        'streaming platform acquired in 2014.'
    ),
    'nvidia': (
        'NVIDIA was founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. '
        'Jensen Huang serves as CEO and President of NVIDIA. NVIDIA developed CUDA, a '
        'parallel computing platform and programming model that enables GPU-accelerated '
        'computing. NVIDIA A100 and H100 GPUs are the primary hardware used by AI '
        'companies to train large language models. OpenAI, Microsoft, and Google all use '
        'NVIDIA GPUs extensively for AI model training. NVIDIA market capitalization '
        'surpassed 3 trillion dollars in 2024. NVIDIA also produces GeForce gaming GPUs.'
    ),
    'tesla': (
        'Tesla was originally founded by Martin Eberhard and Marc Tarpenning in 2003. '
        'Elon Musk joined Tesla as chairman and largest shareholder, providing early '
        'funding and later becoming CEO. Tesla is the leading manufacturer of electric '
        'vehicles including the Model S, Model 3, and Cybertruck. Tesla developed '
        'Autopilot, an advanced driver assistance system powered by neural networks. '
        'Tesla built the Dojo supercomputer specifically for training autonomous driving '
        'AI models at scale. Elon Musk also founded SpaceX and co-founded OpenAI in 2015.'
    ),
    'samsung': (
        'Samsung Electronics is a South Korean multinational technology company. '
        'Lee Jae-yong, also known as Jay Y. Lee, is the Executive Chairman of Samsung '
        'Electronics. Samsung is one of the world largest manufacturers of semiconductors '
        'and memory chips. Samsung produces the Galaxy series of smartphones, competing '
        'with Apple iPhone. Samsung has partnered with Google to integrate Google services '
        'and Google Assistant into Galaxy devices. Samsung manufactures OLED displays used '
        'in iPhones and Galaxy phones. Samsung Foundry produces chips for NVIDIA, '
        'Qualcomm, and IBM.'
    ),
    'intel': (
        'Intel was founded by Gordon Moore and Robert Noyce in 1968. Pat Gelsinger became '
        'CEO of Intel in February 2021. Intel is known for its Core processor series used '
        'in laptops and desktop computers. Intel has faced competition from AMD, Apple M1 '
        'chips, and NVIDIA. Intel is investing in new fabrication facilities through Intel '
        'Foundry Services to compete with TSMC. TSMC, Samsung Foundry, and Intel are the '
        'three leading semiconductor manufacturers globally. Intel data center GPU '
        'business has been impacted by NVIDIA dominance in the AI accelerator market.'
    ),
}

# ── Extraction ────────────────────────────────────────────────────────────────
EXTRACT_TMPL = (
    'Extract ALL entities and relationships from the text below.\n'
    'Return JSON: {{"triples": [{{"subject":"...","predicate":"RELATION","object":"..."}},...]}}\n'
    'Use UPPERCASE predicates: FOUNDED_BY, CEO_OF, ACQUIRED_BY, INVESTED_IN, DEVELOPED_BY, '
    'SUBSIDIARY_OF, PARTNERED_WITH, MANUFACTURES, OWNS, USES, TRAINS_ON.\n\nText: {text}'
)

def extract_triples(text):
    r = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': EXTRACT_TMPL.format(text=text)}],
        response_format={'type': 'json_object'}, temperature=0,
    )
    parsed = json.loads(r.choices[0].message.content)
    triples = parsed.get('triples', parsed.get('triple', list(parsed.values())[0] if parsed else []))
    if isinstance(triples, dict): triples = [triples]
    return triples, r.usage

print("\n── Phase 1: Entity Extraction ──────────────────────────────")
all_triples = []
idx_tok = {'in': 0, 'out': 0}
t0 = time.time()
for company, text in corpus_texts.items():
    triples, u = extract_triples(text)
    all_triples.extend(triples)
    idx_tok['in'] += u.prompt_tokens
    idx_tok['out'] += u.completion_tokens
    print(f"  {company}: {len(triples)} triples")
idx_time = time.time() - t0
print(f"Total: {len(all_triples)} triples | tokens in={idx_tok['in']} out={idx_tok['out']} | {idx_time:.1f}s")

# ── Build Neo4j graph ─────────────────────────────────────────────────────────
def sanitize(rel):
    return re.sub(r'[^A-Z0-9_]', '_', rel.upper().replace(' ', '_')) or 'RELATED_TO'

print("\n── Phase 2: Build Neo4j Graph ──────────────────────────────")
inserted = skipped = 0
with driver.session() as s:
    s.run('MATCH (n) DETACH DELETE n')
    for t in all_triples:
        subj = str(t.get('subject', '')).strip()
        pred = sanitize(str(t.get('predicate', 'RELATED_TO')))
        obj  = str(t.get('object', '')).strip()
        if not subj or not obj or len(subj) > 80 or len(obj) > 80:
            skipped += 1; continue
        s.run(f'MERGE (a:Entity {{name:$s}}) MERGE (b:Entity {{name:$o}}) MERGE (a)-[:{pred}]->(b)', s=subj, o=obj)
        inserted += 1

with driver.session() as s:
    nc = s.run('MATCH (n) RETURN count(n) AS c').single()['c']
    ec = s.run('MATCH ()-[r]->() RETURN count(r) AS c').single()['c']
print(f"Neo4j: {nc} nodes, {ec} edges ({inserted} inserted, {skipped} skipped)")

# ── Setup Flat RAG ────────────────────────────────────────────────────────────
print("\n── Phase 3: Setup Flat RAG (ChromaDB) ──────────────────────")
emb_fn     = SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')
chroma     = chromadb.Client()
collection = chroma.create_collection('tech_corpus', embedding_function=emb_fn)
chunks, ids = [], []
for company, text in corpus_texts.items():
    sents = [s.strip() for s in text.replace('\n', ' ').split('. ') if s.strip()]
    for i, sent in enumerate(sents):
        chunks.append(sent); ids.append(f'{company}_s{i}')
collection.add(documents=chunks, ids=ids)
print(f"ChromaDB: {len(chunks)} chunks indexed")

# ── GraphRAG helpers ──────────────────────────────────────────────────────────
def find_nodes(entity):
    with driver.session() as s:
        rows = s.run(
            'MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($e) '
            'OR toLower($e) CONTAINS toLower(n.name) '
            'RETURN n.name AS name ORDER BY '
            'CASE WHEN toLower(n.name)=toLower($e) THEN 0 ELSE 1 END, size(n.name) LIMIT 2',
            e=entity
        )
        return [r['name'] for r in rows]

def get_2hop(node_name):
    cypher = (
        'MATCH (start:Entity {name:$name}) '
        'OPTIONAL MATCH (start)-[*1..2]-(nb:Entity) '
        'WITH start, collect(DISTINCT nb) AS neighbors '
        'WITH [start] + neighbors AS all_nodes '
        'UNWIND all_nodes AS n '
        'MATCH (n)-[r]->(m) WHERE m IN all_nodes '
        'RETURN DISTINCT n.name AS s, type(r) AS p, m.name AS o LIMIT 120'
    )
    with driver.session() as sess:
        rows = sess.run(cypher, name=node_name)
        return '\n'.join(f'{r["s"]} --[{r["p"]}]--> {r["o"]}' for r in rows)

def graphrag_query(question):
    t0 = time.time(); tok = {'in': 0, 'out': 0}
    r1 = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content':
            f'Extract named entities from this question as JSON {{"entities":["..."]}}\nQ: {question}'}],
        response_format={'type': 'json_object'}, temperature=0,
    )
    tok['in'] += r1.usage.prompt_tokens; tok['out'] += r1.usage.completion_tokens
    entities = json.loads(r1.choices[0].message.content).get('entities', [])

    ctx_parts = []
    for e in entities:
        for node in find_nodes(e):
            ctx = get_2hop(node)
            if ctx: ctx_parts.append(ctx)
    context = '\n'.join(ctx_parts) or 'No relevant info in graph.'

    r2 = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content':
            f'Answer based ONLY on this knowledge graph context:\n{context}\n\nQuestion: {question}\n'
            'Concise factual answer. If not in context: "Insufficient information."'}],
        temperature=0,
    )
    tok['in'] += r2.usage.prompt_tokens; tok['out'] += r2.usage.completion_tokens
    return r2.choices[0].message.content.strip(), tok, time.time() - t0

def flat_rag_query(question):
    t0 = time.time()
    res     = collection.query(query_texts=[question], n_results=5)
    context = '\n'.join(res['documents'][0])
    r = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content':
            f'Answer based ONLY on this context:\n{context}\n\nQuestion: {question}\n'
            'Concise factual answer. If not in context: "Insufficient information."'}],
        temperature=0,
    )
    tok = {'in': r.usage.prompt_tokens, 'out': r.usage.completion_tokens}
    return r.choices[0].message.content.strip(), tok, time.time() - t0

# ── Benchmark ─────────────────────────────────────────────────────────────────
benchmark_questions = [
    {'q': 'Who is the CEO of the company that acquired GitHub?',                             'expected': 'Satya Nadella (Microsoft acquired GitHub)'},
    {'q': 'Which company invested in OpenAI and what AI assistant did they release?',        'expected': 'Microsoft / Copilot'},
    {'q': 'Elon Musk is CEO of Tesla. What AI company did he co-found?',                     'expected': 'OpenAI'},
    {'q': 'Which company owns DeepMind and who is CEO of that company?',                     'expected': 'Google / Sundar Pichai'},
    {'q': 'Whose GPU hardware is primarily used to train OpenAI models?',                    'expected': 'NVIDIA (H100 and A100)'},
    {'q': 'What messaging app was acquired by the company that also owns Instagram?',        'expected': 'WhatsApp (Meta)'},
    {'q': 'Who founded Google and what is the name of their current CEO?',                   'expected': 'Larry Page & Sergey Brin / Sundar Pichai'},
    {'q': 'What cloud platform does the company that invested in OpenAI operate?',           'expected': 'Microsoft Azure'},
    {'q': 'What supercomputer did the company led by Elon Musk build for AI training?',     'expected': 'Tesla – Dojo'},
    {'q': 'Which company developed the M1 chip and who is their current CEO?',              'expected': 'Apple / Tim Cook'},
    {'q': 'What video platform is owned by the same company that owns DeepMind?',           'expected': 'YouTube (Google)'},
    {'q': 'Which AI company released the open-source LLaMA language model?',               'expected': 'Meta'},
    {'q': 'What parallel computing framework was created by the company whose GPUs train GPT-4?', 'expected': 'CUDA (NVIDIA)'},
    {'q': 'Who is the CEO of Amazon and what cloud service does Amazon operate?',           'expected': 'Andy Jassy / AWS'},
    {'q': 'What ARM-based chip did the company founded by Steve Jobs create to replace Intel?', 'expected': 'Apple M1'},
    {'q': 'What professional networking platform is owned by the company that acquired GitHub?', 'expected': 'LinkedIn (Microsoft)'},
    {'q': 'Which phone manufacturer partnered with Google to integrate Google Assistant?',  'expected': 'Samsung'},
    {'q': 'What voice assistant was created by the company that founded AWS?',              'expected': 'Alexa (Amazon)'},
    {'q': 'Who leads the company that makes Galaxy phones and supplies chips to NVIDIA?',   'expected': 'Lee Jae-yong (Samsung)'},
    {'q': 'What OLED display manufacturer also produces chips for NVIDIA via its foundry?', 'expected': 'Samsung'},
]

print("\n── Phase 4: Benchmark (20 questions) ───────────────────────")
results = []
g_tok_total = {'in': 0, 'out': 0}; f_tok_total = {'in': 0, 'out': 0}
g_time_total = 0.0;                 f_time_total = 0.0

for i, item in enumerate(benchmark_questions, 1):
    q = item['q']
    print(f"[{i:02d}/20] {q[:60]}...", flush=True)
    g_ans, g_tok, g_t = graphrag_query(q)
    f_ans, f_tok, f_t = flat_rag_query(q)
    g_tok_total['in']  += g_tok['in'];  g_tok_total['out'] += g_tok['out']
    f_tok_total['in']  += f_tok['in'];  f_tok_total['out'] += f_tok['out']
    g_time_total += g_t; f_time_total += f_t
    results.append({'no': i, 'q': q, 'expected': item['expected'],
                    'flat': f_ans, 'graph': g_ans})
    print(f"  Flat  : {f_ans[:80]}")
    print(f"  Graph : {g_ans[:80]}")

# ── Cost calculation ──────────────────────────────────────────────────────────
MINI_IN=0.15/1e6; MINI_OUT=0.60/1e6; G4_IN=5.0/1e6; G4_OUT=15.0/1e6
idx_cost  = idx_tok['in']*MINI_IN  + idx_tok['out']*MINI_OUT
g_cost    = g_tok_total['in']*G4_IN + g_tok_total['out']*G4_OUT
f_cost    = f_tok_total['in']*G4_IN + f_tok_total['out']*G4_OUT

print("\n── RESULTS (copy to report) ─────────────────────────────────")
print(json.dumps({
    'results': results,
    'indexing': {'input': idx_tok['in'], 'output': idx_tok['out'],
                 'cost': round(idx_cost,4), 'time': round(idx_time,1)},
    'graphrag': {'input': g_tok_total['in'], 'output': g_tok_total['out'],
                 'cost': round(g_cost,4), 'time': round(g_time_total,1),
                 'avg_time': round(g_time_total/20,2)},
    'flatrag':  {'input': f_tok_total['in'], 'output': f_tok_total['out'],
                 'cost': round(f_cost,4), 'time': round(f_time_total,1),
                 'avg_time': round(f_time_total/20,2)},
    'total_cost': round(idx_cost+g_cost+f_cost,4),
}, ensure_ascii=False, indent=2))
