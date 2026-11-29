"""
ColImpact - validação com o PEER Structural Performance Database (sem Streamlit)

Lê as tabelas de propriedades (texto separado por tabulação, cabeçalho na primeira linha) e os arquivos de
força-deslocamento do banco, converte cada ensaio em uma entrada do ColImpact (pilar em balanço equivalente
com força lateral no topo) e compara a capacidade lateral do modelo com a do ensaio.

Notação e unidades do banco: https://nisee.berkeley.edu/spd/about.html
  propriedades em mm, MPa e kN | força-deslocamento: deslocamento no topo em mm, força lateral em kN,
  sempre de um pilar em balanço equivalente.

Como o modelo é monotônico e o ensaio é cíclico, a comparação é feita com o pico do ensaio e com a
envoltória externa da histerese.
"""

import io
import re
import unicodedata

import numpy as np
import pandas as pd

import colimpact_core as core
import colimpact_modelo as mod

URLS_PROPRIEDADES = {
    "retangular": "https://nisee.berkeley.edu/spd/rectangular_properties.txt",
    "espiral": "https://nisee.berkeley.edu/spd/spiral_properties.txt",
}

TIPOS = ("retangular", "espiral")


# --------------------------------------------------------------------------------------
# Leitura das tabelas
# --------------------------------------------------------------------------------------
def _decodificar(conteudo):
    if isinstance(conteudo, str):
        return conteudo
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return conteudo.decode(enc)
        except UnicodeDecodeError:
            continue
    return conteudo.decode("latin-1", errors="replace")


def ler_propriedades(conteudo):
    """Tabela de propriedades (bytes ou texto, separador de tabulação, cabeçalho na 1ª linha)."""
    texto = _decodificar(conteudo)
    df = pd.read_csv(io.StringIO(texto), sep="\t", dtype=str, keep_default_na=False, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed")]]
    return df.dropna(how="all").reset_index(drop=True)


def _norm(txt):
    t = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.lower())


# Campos lógicos -> nomes possíveis de coluna (já normalizados: minúsculas, sem pontuação nem espaços).
# O primeiro nome que existir na tabela é usado; o usuário pode trocar o mapeamento na interface.
CANDIDATOS = {
    "retangular": {
        "nome": ["testname", "test", "name", "specimen", "columnname", "column", "id"],
        "fc": ["fc", "fcmpa", "fcprime"],
        "fyl": ["fyl", "fylong", "fylmpa"],
        "B": ["b", "width", "columnwidth"],
        "H": ["h", "depth", "columndepth"],
        "L": ["l", "length"],
        "dia_estribo": ["bardia", "stirrupdia", "tiedia", "transdia"],
        "cobrimento": ["clearcover", "cover"],
        "n_barras": ["totalbars", "totalofbars", "nbars", "numbars"],
        "dia_barra": ["diameter", "longdia", "bardiameter"],
        "carga_P": ["p", "axialload", "axialloadkn", "pkn", "nd"],
        "razao_P": ["axialloadratio", "alr", "pfcag", "pagfc", "pfcga"],
        "config": ["configuration", "config"],
        "ruptura": ["failuretype", "failure"],
        "codigo_pd": ["pdcodes", "pdcode", "pdelta", "pd"],
    },
    "espiral": {
        "nome": ["testname", "test", "name", "specimen", "columnname", "column", "id"],
        "fc": ["fc", "fcmpa", "fcprime"],
        "fyl": ["fylongbars", "fylong", "fyl"],
        "D": ["diameter", "columndiameter", "d"],
        "L": ["length", "l"],
        "carga_P": ["p", "axialload", "axialloadkn", "pkn", "nd"],
        "razao_P": ["axialloadratio", "alr", "pfcag", "pagfc"],
        "dia_estribo": ["diameterspiral", "spiraldia", "hoopdia"],
        "cobrimento": ["covertoctrofhoopbar", "covertocenterofhoopbar", "cover"],
        "n_barras": ["longitudinalbars", "totalbars", "nbars"],
        "dia_barra": ["diameterlongbars", "longbardiameter", "longdia"],
        "secao": ["crosssection", "section"],
        "config": ["configuration", "config"],
        "ruptura": ["failuretype", "failure"],
        "codigo_pd": ["pdcodes", "pdcode", "pdelta", "pd"],
    },
}

OBRIGATORIOS = {
    "retangular": ["fc", "fyl", "B", "H", "L", "dia_estribo", "cobrimento", "n_barras", "dia_barra"],
    "espiral": ["fc", "fyl", "D", "L", "dia_estribo", "cobrimento", "n_barras", "dia_barra"],
}

ROTULOS = {
    "nome": "Nome do ensaio", "fc": "f'c (MPa)", "fyl": "fy longitudinal (MPa)", "B": "B – largura (mm)",
    "H": "H – profundidade (mm)", "D": "D – diâmetro (mm)", "L": "L – balanço equivalente (mm)",
    "dia_estribo": "Ø estribo/espiral (mm)", "cobrimento": "Cobrimento (mm)", "n_barras": "Nº de barras long.",
    "dia_barra": "Ø barra long. (mm)", "carga_P": "Carga axial P (kN)", "razao_P": "Razão de carga axial",
    "config": "Configuração do ensaio", "ruptura": "Tipo de ruptura", "codigo_pd": "Código P-Δ",
    "secao": "Forma da seção",
}


def detectar_colunas(df, tipo):
    """Mapeia cada campo lógico para uma coluna da tabela (ou None se não achar)."""
    por_norma = {}
    for c in df.columns:
        por_norma.setdefault(_norm(c), c)
    mapa = {}
    for campo, nomes in CANDIDATOS[tipo].items():
        mapa[campo] = next((por_norma[n] for n in nomes if n in por_norma), None)
    if mapa.get("nome") is None and len(df.columns):
        mapa["nome"] = df.columns[0]
    return mapa


def _num(x):
    """Número a partir de texto do banco ('--', vazio e similares viram NaN)."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.floating, np.integer)):
        return float(x)
    t = str(x).strip().replace(",", ".")
    try:
        return float(t)
    except ValueError:
        m = re.match(r"^[-+]?\d*\.?\d+", t)
        return float(m.group(0)) if m else np.nan


# --------------------------------------------------------------------------------------
# Ensaio -> entrada do ColImpact
# --------------------------------------------------------------------------------------
def sugerir_camadas(n_barras, B, H):
    """Barras por camada (ao longo de H) com as barras distribuídas no perímetro da seção.

    Camadas externas com m barras e camadas intermediárias com 2 barras cada. Número ímpar de barras
    não tem arranjo simétrico: usa-se N − 1 e o usuário pode editar o resultado.
    """
    N = int(round(n_barras))
    aviso = None
    if N % 2:
        aviso = (f"{N} barras (número ímpar) não têm arranjo simétrico: a sugestão usa {N - 1}. "
                 "Edite as barras por camada se souber o arranjo real.")
        N -= 1
    N = max(N, 4)
    m = int(round((N / 2) * B / (B + H))) + 1
    m = min(max(m, 2), N // 2)
    k_interm = N // 2 - m
    return [m] + [2] * k_interm + [m], aviso


def d_linha_mm(cobrimento, dia_estribo, dia_barra, tipo):
    """Distância da face ao centro da barra longitudinal (mm)."""
    if tipo == "retangular":      # cobrimento até a face externa do estribo
        return cobrimento + dia_estribo + dia_barra / 2.0
    return cobrimento + dia_estribo / 2.0 + dia_barra / 2.0   # espiral: cobrimento até o centro da espiral


def parametros_ensaio(linha, mapa, tipo, *, Es_gpa=200.0, n_elementos=40, gamma_c=1.0, gamma_s=1.0, gamma_f3=1.0,
                      Nd_manual=None, trocar_BH=False, camadas=None, n_barras_circ=None):
    """Converte uma linha do banco no dicionário de entrada do ColImpact.

    Devolve (p, info, avisos). Levanta ValueError se faltar algum dado essencial.
    """
    def v(campo):
        col = mapa.get(campo)
        return _num(linha[col]) if col is not None and col in linha.index else np.nan

    faltam = [ROTULOS[c] for c in OBRIGATORIOS[tipo] if not np.isfinite(v(c))]
    if faltam:
        raise ValueError("Dados ausentes no banco: " + ", ".join(faltam) + ".")

    avisos = []
    fc, fyl, L = v("fc"), v("fyl"), v("L")
    dia_t, cob, N, phi = v("dia_estribo"), v("cobrimento"), v("n_barras"), v("dia_barra")
    dl = d_linha_mm(cob, dia_t, phi, tipo)

    if tipo == "retangular":
        B, H = (v("H"), v("B")) if trocar_BH else (v("B"), v("H"))
        Ag = B * H
    else:
        D = v("D")
        Ag = np.pi * D**2 / 4
        col_sec = mapa.get("secao")
        if col_sec is not None and str(linha[col_sec]).strip().upper()[:1] not in ("C", ""):
            avisos.append(f"Seção '{linha[col_sec]}': o ColImpact modela apenas seção circular; foi usado o diâmetro D.")

    # carga axial
    Nd = np.nan
    if Nd_manual is not None:
        Nd = float(Nd_manual)
    elif np.isfinite(v("carga_P")):
        Nd = v("carga_P")
    elif np.isfinite(v("razao_P")):
        Nd = v("razao_P") * fc * Ag / 1000.0
    if not np.isfinite(Nd):
        raise ValueError("Carga axial não encontrada na tabela: informe Nd manualmente.")
    if Nd < 0:
        avisos.append("Carga axial de tração: fora do escopo do modelo (pilar comprimido).")

    p = dict(
        apoio="engastado", L=L / 1000.0, DeltaZ=(L / 1000.0) / int(n_elementos), dLinha=dl / 1000.0,
        bitola=float(phi), fck=float(fc), fyk=float(fyl), Es=float(Es_gpa),
        Nd=float(Nd), qd=0.0, MBd=0.0, MTd=0.0, QTd=0.0, Fveic=0.0, Pos_Fveic=None,
        gamma_c=float(gamma_c), gamma_s=float(gamma_s), gamma_f3=float(gamma_f3),
    )
    if tipo == "retangular":
        sug, av = sugerir_camadas(N, B, H)
        if av:
            avisos.append(av)
        p.update(tipo_secao="retangular", b=B / 1000.0, h=H / 1000.0, D=0, n_barras=list(camadas or sug),
                 n_barras_circ=8)
    else:
        nb = int(n_barras_circ or round(N))
        if nb % 2:
            avisos.append(f"{nb} barras: o modelo circular exige número par; foi usado {nb - 1}.")
            nb -= 1
        p.update(tipo_secao="circular", b=0, h=0, D=D / 1000.0, n_barras=[2, 2], n_barras_circ=max(nb, 4))

    ruptura = linha[mapa["ruptura"]] if mapa.get("ruptura") in linha.index else None
    info = dict(
        tipo=tipo, Ag_mm2=Ag, ALR=Nd * 1000.0 / (fc * Ag) if fc * Ag else np.nan, Nd=Nd,
        n_barras_total=int(N), camadas_sugeridas=sug if tipo == "retangular" else None,
        ruptura=_codigo(ruptura), codigo_pd=_codigo(linha[mapa["codigo_pd"]]) if mapa.get("codigo_pd") in linha.index else None,
        config=str(linha[mapa["config"]]).strip() if mapa.get("config") in linha.index else None,
    )
    if info["ruptura"] not in (None, "1"):
        avisos.append("O ensaio não rompeu por flexão (tipo de ruptura "
                      f"{info['ruptura']}): o ColImpact só representa flexão, então a comparação pode não valer.")
    erros = core.validar_entradas(dict(p, Fveic=0.0, QTd=1.0))
    if erros:
        raise ValueError(" ".join(erros))
    return p, info, avisos


def _codigo(x):
    """Primeiro dígito de um código do banco (tipo de ruptura, código P-Δ); None se vazio ou '--'."""
    if x is None:
        return None
    m = re.search(r"\d", str(x))
    return m.group(0) if m else None


codigo_banco = _codigo


def forca_inclui_PD(codigo_pd, modo="auto"):
    """True se a força do arquivo é Feff = Mbase/L (já contém o efeito P-Δ do ensaio)."""
    if modo == "feff":
        return True
    if modo == "atuador":
        return False
    return codigo_pd == "1"


# --------------------------------------------------------------------------------------
# Histórico força-deslocamento do ensaio
# --------------------------------------------------------------------------------------
def ler_historico(conteudo):
    """Arquivo do banco: linha 1 = nome do ensaio, linha 2 = nº de pares, depois deslocamento (mm) e
    força (kN) em colunas vizinhas (uma terceira coluna, se existir, é a carga axial)."""
    linhas = _decodificar(conteudo).splitlines()
    if len(linhas) < 3:
        raise ValueError("Arquivo de força-deslocamento vazio ou fora do formato do banco.")
    nome = linhas[0].strip()
    try:
        n_decl = int(float(re.split(r"[\s,;]+", linhas[1].strip())[0]))
    except ValueError:
        n_decl = None
    pares = []
    for ln in linhas[2:]:
        partes = [x for x in re.split(r"[\t ,;]+", ln.strip()) if x]
        if len(partes) < 2:
            continue
        a, b = _num(partes[0]), _num(partes[1])
        if np.isfinite(a) and np.isfinite(b):
            pares.append((a, b, _num(partes[2]) if len(partes) > 2 else np.nan))
    if n_decl and 0 < n_decl <= len(pares):
        pares = pares[:n_decl]
    if len(pares) < 3:
        raise ValueError("Poucos pares força-deslocamento válidos no arquivo.")
    a = np.array(pares)
    return dict(nome=nome, disp=a[:, 0], forca=a[:, 1], axial=a[:, 2] if np.isfinite(a[:, 2]).any() else None)


def envoltoria_experimental(disp, forca):
    """Envoltória externa da histerese em cada sentido: para cada nível de deslocamento, a maior força já
    alcançada até ele. Devolve {'+': (d, f), '-': (d, f)} em valores absolutos."""
    disp, forca = np.asarray(disp, float), np.asarray(forca, float)
    out = {}
    for sinal, chave in ((1.0, "+"), (-1.0, "-")):
        m = (sinal * disp > 0) & (sinal * forca > 0)
        if not m.any():
            out[chave] = (np.array([]), np.array([]))
            continue
        d, f = sinal * disp[m], sinal * forca[m]
        ordem = np.argsort(d, kind="stable")
        d, f = d[ordem], np.maximum.accumulate(f[ordem])
        out[chave] = (d, f)
    return out


def picos_experimentais(disp, forca):
    """Pico de força e deslocamento correspondente em cada sentido (valores absolutos)."""
    disp, forca = np.asarray(disp, float), np.asarray(forca, float)
    res = {}
    for sinal, chave in ((1.0, "+"), (-1.0, "-")):
        f = sinal * forca
        if (f > 0).any():
            i = int(np.argmax(f))
            res[chave] = (float(f[i]), float(abs(disp[i])))
        else:
            res[chave] = (np.nan, np.nan)
    validos = [res[k][0] for k in res if np.isfinite(res[k][0])]
    res["medio"] = float(np.mean(validos)) if validos else np.nan
    return res


# --------------------------------------------------------------------------------------
# Resposta do modelo
# --------------------------------------------------------------------------------------
def _msd_max(r):
    return float(np.max(np.abs(r["M_NLG_NLF_maj"])))


def _rodar(p, diag, Q, tol, max_iter):
    return core.executar_analise(dict(p, QTd=float(Q)), tol=tol, max_iter=max_iter, diagramas=diag)


def capacidade_lateral(p, diag, tol=1e-4, max_iter=100, rel_tol=1e-4):
    """Força lateral no topo (kN) para a qual Msd = γf3·M(NLG & NLF) atinge Mrd, por bisseção.

    Devolve dict(Q_u, Feff_u, desl_u_mm, Mrd, convergiu, r). Feff_u = Msd/L é a força equivalente do ensaio quando o
    banco reporta Feff = Mbase/L (já com P-Δ); Q_u é a força do atuador.
    """
    L = p["L"]
    Mrd = float(diag["M85"][-1])
    lo, hi = 0.0, 1.2 * Mrd / L
    for _ in range(30):
        r_hi = _rodar(p, diag, hi, tol, max_iter)
        if _msd_max(r_hi) >= Mrd:
            break
        lo, hi = hi, hi * 1.5
    else:
        raise RuntimeError("Não foi possível alcançar o momento resistente aumentando a força lateral.")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _msd_max(_rodar(p, diag, mid, tol, max_iter)) >= Mrd:
            hi = mid
        else:
            lo = mid
        if hi - lo < rel_tol * hi:
            break
    Q_u = lo if lo > 0 else hi
    r = _rodar(p, diag, Q_u, tol, max_iter)
    return dict(Q_u=float(Q_u), Feff_u=_msd_max(r) / L, desl_u_mm=float(r["W_NLG_NLF"].flatten()[-1] * 1000.0),
                Mrd=Mrd, convergiu=bool(r["convergiu"]), r=r)


def curva_modelo(p, diag, Q_u, n=30, tol=1e-4, max_iter=100):
    """Curva força × deslocamento do topo do modelo, de 0 até a capacidade (n passos)."""
    L = p["L"]
    Q = np.linspace(0.0, Q_u, n + 1)
    d, feff = [0.0], [0.0]
    for q in Q[1:]:
        r = _rodar(p, diag, q, tol, max_iter)
        d.append(float(r["W_NLG_NLF"].flatten()[-1] * 1000.0))
        feff.append(_msd_max(r) / L)
    return pd.DataFrame({"Q (kN)": Q, "Feff = Msd/L (kN)": feff, "Desl. topo (mm)": d})


def rodar_ensaio(p, info, hist=None, modo_pd="auto", tol=1e-4, max_iter=100, n_curva=30, diag=None, com_curva=True):
    """Roda um ensaio completo e compara com o histórico (se houver)."""
    diag = diag if diag is not None else core.calcular_diagramas(dict(p, QTd=1.0))
    cap = capacidade_lateral(p, diag, tol, max_iter)
    feff = forca_inclui_PD(info.get("codigo_pd"), modo_pd)
    F_modelo = cap["Feff_u"] if feff else cap["Q_u"]
    out = dict(diag=diag, cap=cap, usa_feff=feff, F_modelo=F_modelo)
    if com_curva:
        out["curva"] = curva_modelo(p, diag, cap["Q_u"], n_curva, tol, max_iter)
    if hist is not None:
        pk = picos_experimentais(hist["disp"], hist["forca"])
        out.update(picos=pk, envoltoria=envoltoria_experimental(hist["disp"], hist["forca"]),
                   razao=F_modelo / pk["medio"] if pk["medio"] else np.nan)
    return out


def nome_normalizado(nome):
    return _norm(nome)
