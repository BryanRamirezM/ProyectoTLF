#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analizador_lenguaje.py
Implementación inicial (punto 4.3) - detección de patrones y validación.
Incluye:
 - tokenizador básico
 - detección artículo + sustantivo
 - detección sustantivo + adjetivo
 - validación de entrada
 - pequeño léxico para mejorar inferencia de género/numero
 - opción de interfaz con Streamlit (ejecutar con: streamlit run analizador_lenguaje.py)
"""

import re
from typing import List, Tuple, Dict

# -------------------------
# Configuración de patrones
# -------------------------
# Tokenizador: palabras (incluye acentos y ñ) y signos de puntuación comunes
PATTERN_TOKEN = re.compile(r"\b\w+\b|[.,;:!?¿¡()\"']", re.UNICODE)

# Patrón para artículo definido + sustantivo (captura artículo y sustantivo)
PATTERN_ART_NOUN = re.compile(
    r'\b(el|la|los|las)\s+([a-záéíóúñü]+[a-záéíóúñü\-]*)\b', re.IGNORECASE | re.UNICODE
)

# Patrón simplificado para sustantivo + adjetivo (terminaciones en -o/-a/-os/-as)
PATTERN_NOUN_ADJ = re.compile(
    r'\b([a-záéíóúñü]+[oa]s?)\s+([a-záéíóúñü]+[oa]s?)\b', re.IGNORECASE | re.UNICODE
)

# Artículos y su información de género/número esperada
ARTICLES = {'el': ('m', 's'), 'la': ('f', 's'), 'los': ('m', 'p'), 'las': ('f', 'p')}

# -------------------------
# Léxico (mejora heurística)
# -------------------------
# Diccionario pequeño con género conocido (m/f) y forma plural si aplica.
# Ampliar este diccionario reduce los falsos positivos/negativos de la heurística.
LEXICON = {
    "día": ("m", "s"),
    "días": ("m", "p"),
    "mano": ("f", "s"),
    "manos": ("f", "p"),
    "mapa": ("m", "s"),
    "mapas": ("m", "p"),
    "problema": ("m", "s"),
    "problemas": ("m", "p"),
    "examen": ("m", "s"),
    "exámenes": ("m", "p"),
    "aroma": ("m", "s"),
    "vacaciones": ("f", "p"),
    "serie": ("f", "s"),
    # añade más palabras según el dominio del proyecto
}

# -------------------------
# Funciones principales
# -------------------------


def tokenize(text: str) -> List[str]:
    """
    Tokeniza el texto usando PATTERN_TOKEN.
    Retorna la lista de tokens en el orden en que aparecen.
    """
    if text is None:
        return []
    return PATTERN_TOKEN.findall(text)


def _normalize_word(word: str) -> str:
    """Normaliza palabra: elimina puntuación adjunta y pasa a minúsculas."""
    if word is None:
        return ""
    w = re.sub(r'^[^\wáéíóúñü]+|[^\wáéíóúñü]+$', '', word, flags=re.UNICODE)
    return w.lower()


def guess_gender_number_from_noun(word: str) -> Tuple[str, str]:
    """
    Heurística para estimar género y número de un sustantivo/adjetivo basada en:
      1) Léxico (LEXICON) — si está disponible, se usa.
      2) Terminación: 'a' -> femenino, 'o' -> masculino.
      3) Plural: termina en 's' -> plural.
    Retorna (gender, number) donde gender ∈ {'m','f','?'} y number ∈ {'s','p','?'}.
    """
    w = _normalize_word(word)
    if not w:
        return '?', '?'

    # 1) Consultar léxico
    if w in LEXICON:
        g, n = LEXICON[w]
        return g, n

    # 2) Detectar número
    # cuidado: palabras que terminan en 's' pueden ser singulares (tesis) -> heurística simple
    number = 'p' if w.endswith('s') and len(w) > 1 else 's'

    # 3) Detectar género por terminación (heurística)
    # Terminaciones comunes: -a (femenino), -o (masculino)
    if w.endswith('a') or w.endswith('as'):
        gender = 'f'
    elif w.endswith('o') or w.endswith('os'):
        gender = 'm'
    else:
        # terminación en consonante o 'e' -> indeterminado '?'
        gender = '?'

    return gender, number


def check_article_noun_concordance(text: str) -> List[Dict[str, str]]:
    """
    Busca estructuras artículo + sustantivo y reporta concordancia/discordancia
    usando heurística y léxico.
    Devuelve lista de dicts: {match, article, noun, article_gn, noun_gn, concordant, reasons}
    """
    issues = []
    if not text:
        return issues

    for m in PATTERN_ART_NOUN.finditer(text):
        article = m.group(1).lower()
        noun = m.group(2)
        art_gender, art_number = ARTICLES.get(article, ('?', '?'))
        noun_gender, noun_number = guess_gender_number_from_noun(noun)

        concordant = True
        reasons = []

        # comparar género si ambos son conocidos
        if art_gender != '?' and noun_gender != '?' and art_gender != noun_gender:
            concordant = False
            reasons.append(
                f"género: artículo '{article}' ({art_gender}) != sustantivo '{noun}' ({noun_gender})"
            )
        # comparar número si ambos son conocidos
        if art_number != '?' and noun_number != '?' and art_number != noun_number:
            concordant = False
            reasons.append(
                f"número: artículo '{article}' ({art_number}) != sustantivo '{noun}' ({noun_number})"
            )

        issues.append({
            'match': m.group(0),
            'article': article,
            'noun': noun,
            'article_gn': f"{art_gender}/{art_number}",
            'noun_gn': f"{noun_gender}/{noun_number}",
            'concordant': str(concordant),
            'reasons': '; '.join(reasons) if reasons else ''
        })

    return issues


def check_noun_adjective_concordance(text: str) -> List[Dict[str, str]]:
    """
    Busca parejas sustantivo + adjetivo y reporta posibles discordancias.
    Devuelve lista de dicts: {match, noun, adj, noun_gn, adj_gn, concordant, reasons}
    """
    issues = []
    if not text:
        return issues

    for m in PATTERN_NOUN_ADJ.finditer(text):
        noun = m.group(1)
        adj = m.group(2)
        noun_gender, noun_number = guess_gender_number_from_noun(noun)
        adj_gender, adj_number = guess_gender_number_from_noun(adj)

        concordant = True
        reasons = []

        if noun_gender != '?' and adj_gender != '?' and noun_gender != adj_gender:
            concordant = False
            reasons.append(f"género: {noun}({noun_gender}) != {adj}({adj_gender})")
        if noun_number != '?' and adj_number != '?' and noun_number != adj_number:
            concordant = False
            reasons.append(f"número: {noun}({noun_number}) != {adj}({adj_number})")

        issues.append({
            'match': m.group(0),
            'noun': noun,
            'adj': adj,
            'noun_gn': f"{noun_gender}/{noun_number}",
            'adj_gn': f"{adj_gender}/{adj_number}",
            'concordant': str(concordant),
            'reasons': '; '.join(reasons) if reasons else ''
        })

    return issues


def validate_input(text: str, max_length: int = 2000) -> Tuple[bool, str]:
    """
    Validación básica de la entrada:
      - No nula y no vacía
      - Longitud máxima
      - Solo caracteres permitidos (letras con acentos, dígitos, espacios, signos de puntuación comunes)
    Retorna (es_valida, mensaje).
    """
    if text is None:
        return False, "Entrada nula."
    txt = text.strip()
    if not txt:
        return False, "Entrada vacía."
    if len(txt) > max_length:
        return False, f"Entrada demasiado larga (>{max_length} caracteres)."

    # Patrón que acepta letras (incluye acentos), dígitos, espacios y puntuación común
    allowed = re.compile(r"^[\w\s\.,;:!?¿¡()\"'áéíóúÁÉÍÓÚñÑüÜ\-]+$", re.UNICODE)
    if not allowed.match(txt):
        return False, "Entrada contiene caracteres no permitidos."

    # Chequeos adicionales (opcionales):
    # - Evitar cadenas con >50% de símbolos no alfabéticos
    non_alpha = re.sub(r'[A-Za-zÀ-ÖØ-öø-ÿáéíóúñÑüÜ]', '', txt)
    if len(non_alpha) > 0 and (len(non_alpha) / len(txt) > 0.6):
        return False, "Entrada contiene demasiados símbolos o caracteres no alfabéticos."

    return True, "Entrada válida."


# -------------------------
# Interfaz mínima: Streamlit (opcional)
# -------------------------
STREAMLIT_APP = """
# Interfaz Streamlit en el mismo archivo.
Para ejecutar la interfaz: `streamlit run analizador_lenguaje.py`
"""

try:
    import streamlit as st  # type: ignore
    HAS_STREAMLIT = True
except Exception:
    HAS_STREAMLIT = False


def run_streamlit_app():
    """
    Interfaz muy simple para probar las funciones con Streamlit.
    (Solo funciona si Streamlit está instalado y se ejecuta con `streamlit run ...`)
    """
    st.set_page_config(page_title="Analizador de concordancias - Demo", layout="wide")
    st.title("Analizador de concordancias (Artículo-Sustantivo, Sustantivo-Adjetivo)")
    text = st.text_area("Escribe o pega un texto en español para analizar:", height=200)

    if st.button("Analizar"):
        valid, msg = validate_input(text)
        st.write("Validación:", valid, "-", msg)
        if not valid:
            return

        tokens = tokenize(text)
        st.write("Tokens:", tokens)

        art_noun = check_article_noun_concordance(text)
        st.subheader("Artículo + Sustantivo")
        if art_noun:
            st.table(art_noun)
        else:
            st.write("No se encontraron coincidencias artículo+sustantivo con el patrón simple.")

        noun_adj = check_noun_adjective_concordance(text)
        st.subheader("Sustantivo + Adjetivo")
        if noun_adj:
            st.table(noun_adj)
        else:
            st.write("No se encontraron coincidencias sustantivo+adjetivo con el patrón simple.")

        st.info("Nota: el análisis usa heurísticas básicas y un léxico pequeño. Para mayor precisión, usar spaCy o un lexicón más amplio.")


# -------------------------
# Pruebas / Ejemplos CLI
# -------------------------
EXAMPLE_SENTENCES = [
    "El casa es grande.",          # discordancia artículo-sustantivo (El vs casa)
    "Las niñas juegan en el parque.",
    "La perro come.",              # discordancia La vs perro
    "Los niño juega.",             # discordancia número/género
    "La casa blanca es bonita.",
    "El examen difíciles",         # 'examen' en léxico -> m; adjetivo plural -> discordancia de número
    "El día soleado",              # día es masculino (lexicon)
    "La mano izquierda",           # mano es femenino (lexicon)
    "Una frase con símbolos ##!!"  # entrada con caracteres no permitidos
]


def run_cli_examples():
    print("=" * 80)
    print("EJEMPLOS DE ANÁLISIS (salida de prueba)")
    for s in EXAMPLE_SENTENCES:
        print("-" * 60)
        print("Texto:", s)
        valid, msg = validate_input(s)
        print("Validación:", valid, "-", msg)
        if not valid:
            continue
        tokens = tokenize(s)
        print("Tokens:", tokens)
        art_noun = check_article_noun_concordance(s)
        print("Artículo-Sustantivo encontradas:")
        for x in art_noun:
            print("  ", x)
        noun_adj = check_noun_adjective_concordance(s)
        print("Sustantivo-Adjetivo encontradas:")
        for x in noun_adj:
            print("  ", x)
    print("=" * 80)


# -------------------------
# Punto de entrada
# -------------------------
if __name__ == "__main__":
    import sys

    # Si se ejecuta con 'streamlit run ...' Streamlit llamará al archivo y no entrará aquí.
    # Permitir ejecutar el app de streamlit con un argumento 'web' para abrir la interfaz si está instalado.
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("web", "streamlit"):
        if HAS_STREAMLIT:
            # Nota: este bloque solo se alcanzará si el usuario ejecuta `python analizador_lenguaje.py streamlit`
            # Sin embargo la forma recomendada de ejecutar streamlit es: `streamlit run analizador_lenguaje.py`
            print("Iniciando interfaz Streamlit... (si usa 'streamlit run' funcionará mejor).")
            run_streamlit_app()
        else:
            print("Streamlit no está instalado. Instálalo con: pip install streamlit")
    else:
        # Ejecutar pruebas CLI
        run_cli_examples()
