"""Run benchmark only (graph already built). Fixed Cypher for Neo4j 5."""
import os, json, time
from openai import OpenAI
from neo4j import GraphDatabase
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'password')

client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', NEO4J_PASSWORD))
driver.verify_connectivity()

# Check graph still exists
with driver.session() as s:
    nc = s.run('MATCH (n) RETURN count(n) AS c').single()['c']
    ec = s.run('MATCH ()-[r]->() RETURN count(r) AS c').single()['c']
print(f"✓ Neo4j graph: {nc} nodes, {ec} edges")

# Corpus (for ChromaDB)
corpus_texts = {
    'openai': 'OpenAI is an artificial intelligence research company founded in December 2015. It was co-founded by Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, Wojciech Zaremba, and John Schulman. Sam Altman serves as the CEO of OpenAI. Microsoft has invested over 13 billion dollars in OpenAI. OpenAI developed GPT-4 and ChatGPT. OpenAI trains its models using NVIDIA H100 and A100 GPUs.',
    'google': 'Google was founded in September 1998 by Larry Page and Sergey Brin. Sundar Pichai is the current CEO of Google and Alphabet. Google acquired YouTube in 2006. Google acquired DeepMind in 2014. Gemini is Google flagship large language model. Google operates Google Search. Samsung has partnered with Google to integrate Google Assistant into Galaxy devices.',
    'microsoft': 'Microsoft was founded by Bill Gates and Paul Allen in April 1975. Satya Nadella became CEO of Microsoft in 2014. Microsoft acquired GitHub in 2018 for 7.5 billion dollars. Microsoft invested 13 billion dollars in OpenAI. Microsoft Azure is the company cloud computing platform. Microsoft Copilot is an AI assistant using OpenAI technology. Microsoft owns LinkedIn.',
    'apple': 'Apple was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in April 1976. Tim Cook became CEO of Apple in 2011. Apple developed the iPhone in 2007. Apple created the App Store in 2008. Apple designed the M1 chip in 2020 to replace Intel processors. The M1 chip uses ARM architecture.',
    'meta': 'Meta Platforms, formerly Facebook, was founded by Mark Zuckerberg in 2004. Mark Zuckerberg is CEO of Meta. Meta acquired Instagram in 2012. Meta acquired WhatsApp in 2014. Meta developed LLaMA, an open-source large language model. Meta owns Oculus.',
    'amazon': 'Amazon was founded by Jeff Bezos in July 1994. Andy Jassy became CEO of Amazon in 2021. Amazon Web Services known as AWS is Amazon cloud computing subsidiary. Alexa is Amazon voice assistant integrated into Amazon Echo devices. Amazon acquired Whole Foods Market in 2017. Amazon owns Twitch.',
    'nvidia': 'NVIDIA was founded by Jensen Huang, Chris Malachowsky, and Curtis Priem in 1993. Jensen Huang is CEO of NVIDIA. NVIDIA developed CUDA, a parallel computing platform. NVIDIA A100 and H100 GPUs are used to train large language models. OpenAI, Microsoft, and Google use NVIDIA GPUs for AI training.',
    'tesla': 'Tesla was originally founded by Martin Eberhard and Marc Tarpenning in 2003. Elon Musk joined Tesla as chairman and became CEO. Tesla makes electric vehicles including Model S, Model 3, and Cybertruck. Tesla developed Autopilot. Tesla built the Dojo supercomputer for AI training. Elon Musk also co-founded OpenAI and founded SpaceX.',
    'samsung': 'Samsung Electronics is a South Korean company. Lee Jae-yong is Executive Chairman of Samsung Electronics. Samsung manufactures semiconductors and memory chips. Samsung makes Galaxy smartphones competing with Apple. Samsung partnered with Google for Google Assistant. Samsung makes OLED displays. Samsung Foundry produces chips for NVIDIA.',
    'intel': 'Intel was founded by Gordon Moore and Robert Noyce in 1968. Pat Gelsinger became CEO of Intel in 2021. Intel makes Core processor series. Intel faces competition from AMD, Apple M1, and NVIDIA. Intel operates Intel Foundry Services. TSMC, Samsung Foundry, and Intel are leading semiconductor manufacturers.',
}

# Setup ChromaDB
print("Setting up ChromaDB...")
emb_fn = SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')
chroma = chromadb.Client()
collection = chroma.create_collection('tech-corpus', embedding_function=emb_fn)
chunks, ids = [], []
for co, text in corpus_texts.items():
    sents = [s.strip() for s in text.split('. ') if s.strip()]
    for i, sent in enumerate(sents):
        chunks.append(sent); ids.append(f'{co}_s{i}')
collection.add(documents=chunks, ids=ids)
print(f"✓ ChromaDB: {len(chunks)} chunks")

# ── Helpers ───────────────────────────────────────────────────────────────────
def find_nodes(entity):
    with driver.session() as s:
        rows = s.run(
            'MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($e) '
            'OR toLower($e) CONTAINS toLower(n.name) '
            'RETURN n.name AS name '
            'ORDER BY CASE WHEN toLower(n.name)=toLower($e) THEN 0 ELSE 1 END, size(n.name) '
            'LIMIT 2', e=entity)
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
        lines = [f'{r["s"]} --[{r["p"]}]--> {r["o"]}' for r in rows]
    return '\n'.join(lines)

def graphrag_query(question):
    t0 = time.time(); tok = {'in': 0, 'out': 0}
    r1 = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content':
            f'Extract named entities as JSON {{"entities":["..."]}}\nQ: {question}'}],
        response_format={'type': 'json_object'}, temperature=0)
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
            f'Answer based ONLY on this knowledge graph:\n{context}\n\nQ: {question}\n'
            'Concise answer. If not in context: "Insufficient information."'}],
        temperature=0)
    tok['in'] += r2.usage.prompt_tokens; tok['out'] += r2.usage.completion_tokens
    return r2.choices[0].message.content.strip(), tok, time.time() - t0

def flat_rag_query(question):
    t0 = time.time()
    res = collection.query(query_texts=[question], n_results=5)
    context = '\n'.join(res['documents'][0])
    r = client.chat.completions.create(
        model='gpt-4o',
        messages=[{'role': 'user', 'content':
            f'Answer based ONLY on this context:\n{context}\n\nQ: {question}\n'
            'Concise answer. If not in context: "Insufficient information."'}],
        temperature=0)
    tok = {'in': r.usage.prompt_tokens, 'out': r.usage.completion_tokens}
    return r.choices[0].message.content.strip(), tok, time.time() - t0

# ── Benchmark ─────────────────────────────────────────────────────────────────
questions = [
    ('Who is the CEO of the company that acquired GitHub?',                              'Satya Nadella (Microsoft)'),
    ('Which company invested in OpenAI and what AI assistant did they release?',         'Microsoft / Copilot'),
    ('Elon Musk is CEO of Tesla. What AI company did he co-found?',                      'OpenAI'),
    ('Which company owns DeepMind and who is CEO of that company?',                      'Google / Sundar Pichai'),
    ('Whose GPU hardware is primarily used to train OpenAI models?',                     'NVIDIA H100/A100'),
    ('What messaging app was acquired by the company that also owns Instagram?',         'WhatsApp (Meta)'),
    ('Who founded Google and what is the name of their current CEO?',                    'Larry Page & Sergey Brin / Sundar Pichai'),
    ('What cloud platform does the company that invested in OpenAI operate?',            'Microsoft Azure'),
    ('What supercomputer did the company led by Elon Musk build for AI training?',      'Tesla – Dojo'),
    ('Which company developed the M1 chip and who is their current CEO?',               'Apple / Tim Cook'),
    ('What video platform is owned by the same company that owns DeepMind?',            'YouTube (Google)'),
    ('Which AI company released the open-source LLaMA language model?',                'Meta'),
    ('What parallel computing framework was created by the company whose GPUs train GPT-4?', 'CUDA (NVIDIA)'),
    ('Who is the CEO of Amazon and what cloud service does Amazon operate?',            'Andy Jassy / AWS'),
    ('What ARM-based chip did the company founded by Steve Jobs create to replace Intel?', 'Apple M1'),
    ('What professional networking platform is owned by the company that acquired GitHub?', 'LinkedIn (Microsoft)'),
    ('Which phone manufacturer partnered with Google to integrate Google Assistant?',   'Samsung'),
    ('What voice assistant was created by the company that founded AWS?',               'Alexa (Amazon)'),
    ('Who leads the company that makes Galaxy phones and supplies chips to NVIDIA?',    'Lee Jae-yong (Samsung)'),
    ('What OLED display manufacturer also produces chips for NVIDIA via its foundry?',  'Samsung'),
]

results = []
g_tok = {'in': 0, 'out': 0}; f_tok = {'in': 0, 'out': 0}
g_time = 0.0; f_time = 0.0

print("\n── Benchmark 20 questions ──────────────────────────────────")
for i, (q, expected) in enumerate(questions, 1):
    print(f"[{i:02d}/20] {q[:58]}...", flush=True)
    g_ans, gt, gts = graphrag_query(q)
    f_ans, ft, fts = flat_rag_query(q)
    g_tok['in'] += gt['in']; g_tok['out'] += gt['out']
    f_tok['in'] += ft['in']; f_tok['out'] += ft['out']
    g_time += gts; f_time += fts
    results.append({'no': i, 'q': q, 'expected': expected,
                    'flat': f_ans, 'graph': g_ans,
                    'g_time': round(gts,2), 'f_time': round(fts,2)})
    print(f"  Flat : {f_ans[:90]}")
    print(f"  Graph: {g_ans[:90]}")

# Costs (indexing from previous run: in=2116 out=3689 t=68.4s)
MINI_IN=0.15/1e6; MINI_OUT=0.60/1e6; G4_IN=5.0/1e6; G4_OUT=15.0/1e6
idx_in=2116; idx_out=3689; idx_t=68.4
idx_cost = idx_in*MINI_IN + idx_out*MINI_OUT
g_cost   = g_tok['in']*G4_IN + g_tok['out']*G4_OUT
f_cost   = f_tok['in']*G4_IN + f_tok['out']*G4_OUT

print("\n════ FINAL RESULTS ════════════════════════════════════════")
out = {
    'results': results,
    'indexing': {'input': idx_in, 'output': idx_out, 'cost': round(idx_cost,4), 'time': idx_t},
    'graphrag': {'input': g_tok['in'], 'output': g_tok['out'], 'cost': round(g_cost,4),
                 'time': round(g_time,1), 'avg': round(g_time/20,2)},
    'flatrag':  {'input': f_tok['in'], 'output': f_tok['out'], 'cost': round(f_cost,4),
                 'time': round(f_time,1), 'avg': round(f_time/20,2)},
    'total_cost': round(idx_cost+g_cost+f_cost, 4),
}
print(json.dumps(out, ensure_ascii=False, indent=2))
