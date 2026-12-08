"""Verifica se o ambiente do projeto está pronto."""
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # lê as variáveis do arquivo .env


def ok(msg):
    print(f"[OK]   {msg}")


def falha(msg):
    print(f"[FALHA] {msg}")


# 1) Versão do Python
v = sys.version_info
if v.major == 3 and v.minor >= 11:
    ok(f"Python {v.major}.{v.minor}.{v.micro}")
else:
    falha(f"Python {v.major}.{v.minor} (use 3.11 ou 3.12)")

# 2) Bibliotecas principais
for nome in ["langchain", "sentence_transformers", "pypdf", "opensearchpy", "neo4j"]:
    try:
        __import__(nome)
        ok(f"Biblioteca {nome}")
    except ImportError:
        falha(f"Biblioteca {nome} não instalada")

# 3) OpenSearch
try:
    import requests

    resp = requests.get(os.getenv("OPENSEARCH_URL", "http://localhost:9200"), timeout=5)
    ok(f"OpenSearch respondeu (versão {resp.json()['version']['number']})")
except Exception as e:
    falha(f"OpenSearch não respondeu: {e}")

# 4) Neo4j
try:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD")),
    )
    driver.verify_connectivity()
    ok("Neo4j conectado")
    driver.close()
except Exception as e:
    falha(f"Neo4j não conectou: {e}")