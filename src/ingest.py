"""Etapa 2.2 - Ingestão: lê os PDFs, limpa, divide em chunks e salva em JSON."""
import json
import random
import re
import unicodedata
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------- Configurações (vamos mudar estes valores nos experimentos) ----------
PASTA_PDFS = Path("data/raw/aws_docs")
ARQUIVO_SAIDA = Path("data/processed/chunks.json")
TAMANHO_CHUNK = 800      # caracteres por chunk
SOBREPOSICAO = 100       # caracteres repetidos entre chunks vizinhos
TAMANHO_MINIMO = 50      # chunks menores que isso são descartados
MAX_PAGINAS = None       # ex.: 300 para testar mais rápido; None = todas
FILTRAR_TABELAS = True  # descarta chunks que parecem tabela quebrada (uma palavra por linha)
SIMBOLOS_CODIGO = set('{}[]()":=;<>')


def limpar_texto(texto: str) -> str:
    """Normaliza o texto extraído do PDF."""
    texto = unicodedata.normalize("NFKC", texto)  # "ﬁ" vira "fi", "ﬃ" vira "ffi"
    texto = texto.replace("\x00", "")
    texto = re.sub(r"[ \t]+", " ", texto)         # vários espaços viram um
    texto = re.sub(r" ?\n ?", "\n", texto)        # tira espaço sobrando nas pontas das linhas
    texto = re.sub(r"\n{3,}", "\n\n", texto)      # 3+ quebras de linha viram 2
    return texto.strip()


def parece_indice(texto: str) -> bool:
    """Páginas de sumário têm vários '.......' (pontilhado até o número da página)."""
    return len(re.findall(r"\.{5,}", texto)) >= 3


def remover_cabecalho_rodape(texto: str) -> str:
    """Tira a primeira linha se for cabeçalho do guia e a última se for rodapé com nº de página."""
    linhas = texto.split("\n")
    if linhas and len(linhas[0]) < 90 and re.search(r"(Developer|User) Guide", linhas[0]):
        linhas = linhas[1:]
    if linhas and len(linhas[-1]) < 100 and (
        re.search(r"\s\d{1,5}$", linhas[-1]) or re.match(r"^\d{1,5}\s+\D", linhas[-1])
    ):
        linhas = linhas[:-1]
    return "\n".join(linhas).strip()


def parece_tabela_quebrada(pedaco: str) -> bool:
    """Tabelas de PDF viram uma palavra por linha: muitas linhas curtas, sem símbolos de código.
    Código (JSON, Python) também tem linhas curtas, mas cheias de símbolos, então é mantido."""
    linhas = [linha for linha in pedaco.split("\n") if linha.strip()]
    if len(linhas) < 12:
        return False
    media = sum(len(linha) for linha in linhas) / len(linhas)
    com_simbolos = sum(1 for linha in linhas if any(c in SIMBOLOS_CODIGO for c in linha))
    return media < 25 and com_simbolos / len(linhas) < 0.3


def ler_pdf(caminho: Path) -> tuple[list[dict], int]:
    """Lê um PDF. Devolve (páginas úteis, quantidade de páginas de índice ignoradas)."""
    leitor = PdfReader(str(caminho))
    paginas = []
    ignoradas_indice = 0
    for numero, pagina in enumerate(leitor.pages, start=1):
        if MAX_PAGINAS and numero > MAX_PAGINAS:
            break
        try:
            texto = limpar_texto(pagina.extract_text() or "")
        except Exception as erro:
            print(f"  aviso: página {numero} ignorada ({erro})")
            continue
        if parece_indice(texto):
            ignoradas_indice += 1
            continue
        texto = remover_cabecalho_rodape(texto)
        if texto:
            paginas.append({"pagina": numero, "texto": texto})
    return paginas, ignoradas_indice


def criar_chunks(paginas: list[dict], nome_arquivo: str) -> tuple[list[dict], list[str]]:
    """Divide as páginas em chunks. Devolve (chunks mantidos, textos descartados por serem tabela quebrada)."""
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=TAMANHO_CHUNK,
        chunk_overlap=SOBREPOSICAO,
    )
    chunks = []
    descartados = []
    contador = 0
    for pagina in paginas:
        for pedaco in divisor.split_text(pagina["texto"]):
            if len(pedaco) < TAMANHO_MINIMO:
                continue
            if FILTRAR_TABELAS and parece_tabela_quebrada(pedaco):
                descartados.append(pedaco)
                continue
            contador += 1
            chunks.append(
                {
                    "id": f"{Path(nome_arquivo).stem}-{contador}",
                    "arquivo": nome_arquivo,
                    "pagina": pagina["pagina"],
                    "texto": pedaco,
                }
            )
    return chunks, descartados


def main():
    pdfs = sorted(PASTA_PDFS.glob("*.pdf"))
    if not pdfs:
        print(f"Nenhum PDF encontrado em {PASTA_PDFS}. Veja a Etapa 2.1.")
        return

    todos = []
    todos_descartados = []
    for caminho in pdfs:
        print(f"Lendo {caminho.name} ...")
        paginas, ignoradas = ler_pdf(caminho)
        chunks, descartados = criar_chunks(paginas, caminho.name)
        print(
            f"  {len(paginas)} páginas úteis ({ignoradas} de índice ignoradas) "
            f"-> {len(chunks)} chunks ({len(descartados)} descartados por tabela quebrada)"
        )
        todos.extend(chunks)
        todos_descartados.extend(descartados)

    ARQUIVO_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(ARQUIVO_SAIDA, "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)

    print(f"\nTotal: {len(pdfs)} PDFs, {len(todos)} chunks salvos em {ARQUIVO_SAIDA}")

    random.seed(42)

    # 1) Amostra do que foi MANTIDO
    for chunk in random.sample(todos, min(3, len(todos))):
        print("\n--- MANTIDO ---")
        print(f"{chunk['arquivo']} | página {chunk['pagina']} | {chunk['id']}")
        print(chunk["texto"])

    # 2) Amostra do que foi DESCARTADO (para conferir se o filtro não joga fora texto bom)
    for texto in random.sample(todos_descartados, min(2, len(todos_descartados))):
        print("\n--- DESCARTADO ---")
        print(texto)


if __name__ == "__main__":
    main()