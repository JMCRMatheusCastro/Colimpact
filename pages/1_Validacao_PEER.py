"""
ColImpact - Validação com o banco PEER (Structural Performance Database)

Página do Streamlit (aparece no menu lateral junto com o app principal). Lê a tabela de propriedades do banco,
converte cada ensaio em um pilar em balanço do ColImpact e compara a capacidade lateral do modelo com a do ensaio.
"""

import hashlib
import json
import traceback
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st

import colimpact_plots as plots
import colimpact_validacao as val

st.set_page_config(page_title="ColImpact – Validação PEER", page_icon="🧪", layout="wide")
ss = st.session_state

st.title("🧪 Validação com o banco PEER")
st.markdown(
    "Roda no ColImpact os ensaios de pilares do **PEER Structural Performance Database** (pilar em balanço "
    "equivalente, força lateral no topo) e compara a força de ruptura do modelo com a do ensaio."
)
with st.expander("Como funciona e o que comparar", expanded=False):
    st.markdown(
        """
1. **Propriedades:** baixe a tabela do banco (botão abaixo, ou envie o `.txt` de
   [nisee.berkeley.edu/spd/search.html](https://nisee.berkeley.edu/spd/search.html)).
2. **Ensaio → modelo:** B, H, L, f'c, fy, barras, cobrimento e carga axial viram a entrada do ColImpact
   (apoio engastado, força lateral no topo). As barras são distribuídas no perímetro; você pode editar.
3. **Coeficientes:** o padrão aqui é **γc = γs = γf3 = 1,0**, porque o ensaio mede a resistência real. Com os
   valores de projeto (1,2 / 1,0 / 1,1) o modelo fica deliberadamente conservador.
4. **Força de ruptura do modelo:** a força no topo para a qual o momento solicitante (com 2ª ordem NLG & NLF) atinge
   o momento resistente Mrd. O Mrd usa o critério de projeto (0,85·ηc·fcd).
5. **Força do ensaio:** o pico do arquivo de força-deslocamento (média dos dois sentidos). Se o banco informa
   Feff = Mbase/L (código P-Δ 1), compara-se com Msd/L; caso contrário, com a força do atuador.

**Limites:** o modelo é monotônico e o ensaio é cíclico; o ColImpact só representa ruptura por flexão
(tipo 1); ensaios com tração ou seções não circulares (espirais) são aproximados.
"""
    )

# --------------------------------------------------------------------------------------
# Barra lateral: coeficientes e opções do modelo
# --------------------------------------------------------------------------------------
sb = st.sidebar
sb.header("Modelo")
sb.subheader("Coeficientes de ponderação")
c1, c2, c3 = sb.columns(3)
gamma_c = c1.number_input("γc", min_value=0.5, max_value=3.0, value=1.0, step=0.05, format="%.2f", key="v_gc",
                          help="Divide f'c. Use 1,0 para comparar com ensaios; 1,2 é o valor do código de projeto.")
gamma_s = c2.number_input("γs", min_value=0.5, max_value=3.0, value=1.0, step=0.05, format="%.2f", key="v_gs",
                          help="Divide fy. Use 1,0 para ensaios; 1,0 também é o valor original do código.")
gamma_f3 = c3.number_input("γf3", min_value=0.5, max_value=3.0, value=1.0, step=0.05, format="%.2f", key="v_gf3",
                           help="Reduz as cargas na análise de 2ª ordem e majora o momento solicitante. "
                                "Use 1,0 para ensaios; 1,1 é o valor da NBR 6118.")
if (gamma_c, gamma_s, gamma_f3) != (1.0, 1.0, 1.0):
    sb.warning("Com coeficientes diferentes de 1,0 a comparação deixa de ser com a resistência real do ensaio. "
               "Com γf3 ≠ 1, os deslocamentos da curva correspondem à carga dividida por γf3.")

sb.subheader("Outros dados")
Es_gpa = sb.number_input("Es (GPa)", min_value=100.0, max_value=300.0, value=200.0, step=10.0, format="%.0f",
                         key="v_Es", help="O banco não informa Es; 200 GPa é o valor típico do aço dos ensaios.")
n_el = sb.number_input("Elementos ao longo de L", min_value=10, max_value=200, value=40, step=5, key="v_nel",
                       help="ΔZ = L / nº de elementos (L do ensaio não é múltiplo de um passo fixo).")
modo_pd_txt = sb.selectbox(
    "Força do ensaio inclui P-Δ?", ["Automático (pelo código P-Δ do banco)", "Sim: Feff = Mbase/L", "Não: força do atuador"],
    key="v_pd", help="Código P-Δ 1 do banco = Feff (Mbase/L). Outros códigos = força do atuador.")
modo_pd = {"A": "auto", "S": "feff", "N": "atuador"}[modo_pd_txt[0]]
tol = sb.number_input("Tolerância da iteração não linear", min_value=1e-8, max_value=1e-1, value=1e-4, step=1e-5,
                      format="%.1e", key="v_tol")
max_iter = int(sb.number_input("Máximo de iterações", min_value=5, max_value=500, value=100, step=5, key="v_it"))
lang = "pt" if sb.selectbox("Idioma dos gráficos", ["Português", "English"], key="v_lang") == "Português" else "en"

# --------------------------------------------------------------------------------------
# 1. Tabela de propriedades
# --------------------------------------------------------------------------------------
st.header("1. Tabela de propriedades")
tipo_txt = st.radio("Tipo de pilar", ["Retangular", "Espiral (circular)"], horizontal=True, key="v_tipo")
tipo = "retangular" if tipo_txt == "Retangular" else "espiral"

col_a, col_b = st.columns([2, 1])
arq = col_a.file_uploader("Enviar a tabela de propriedades (.txt, separada por tabulação)", type=["txt", "tsv", "csv"],
                          key=f"v_up_{tipo}")
col_b.write("")
col_b.write("")
if col_b.button("⬇️ Baixar do site do PEER", key=f"v_dl_{tipo}"):
    try:
        with urllib.request.urlopen(val.URLS_PROPRIEDADES[tipo], timeout=25) as resp:
            ss[f"v_bytes_{tipo}"] = resp.read()
        ss[f"v_origem_{tipo}"] = "site do PEER"
    except Exception as exc:
        st.error(f"Não foi possível baixar ({exc}). Baixe o arquivo no navegador e envie ao lado.")
if arq is not None:
    ss[f"v_bytes_{tipo}"] = arq.getvalue()
    ss[f"v_origem_{tipo}"] = arq.name

dados = ss.get(f"v_bytes_{tipo}")
if dados is None:
    st.info("Envie a tabela de propriedades ou baixe-a do site para começar.")
    st.stop()

try:
    df = val.ler_propriedades(dados)
except Exception as exc:
    st.error(f"Não consegui ler a tabela: {exc}")
    st.stop()
if df.shape[1] < 5:
    st.error("A tabela tem poucas colunas: confira se o arquivo é o de propriedades (separado por tabulação).")
    st.stop()

fid = hashlib.md5(dados).hexdigest()[:8]
st.caption(f"{len(df)} ensaios · {df.shape[1]} colunas · origem: {ss.get(f'v_origem_{tipo}', '—')}")

mapa_auto = val.detectar_colunas(df, tipo)
mapa = {}
faltando = [c for c in val.OBRIGATORIOS[tipo] if mapa_auto.get(c) is None]
with st.expander("Colunas da tabela ↔ campos do ColImpact" + ("  ⚠️ confira os campos sem coluna" if faltando else ""),
                 expanded=bool(faltando)):
    st.caption("O app tenta reconhecer as colunas pelos nomes do banco. Se algum campo ficou sem coluna ou errado, "
               "escolha a coluna correta.")
    opcoes = ["(nenhuma)"] + list(df.columns)
    cols = st.columns(3)
    for i, campo in enumerate(val.CANDIDATOS[tipo]):
        atual = mapa_auto.get(campo)
        escolha = cols[i % 3].selectbox(val.ROTULOS[campo], opcoes, index=opcoes.index(atual) if atual in opcoes else 0,
                                        key=f"v_map_{tipo}_{fid}_{campo}")
        mapa[campo] = None if escolha == "(nenhuma)" else escolha
    st.dataframe(df.head(8), hide_index=True)
mapa = mapa or mapa_auto

# filtros
f1, f2 = st.columns(2)
so_flexao = f1.checkbox("Somente ruptura por flexão (tipo 1)", value=True, key="v_flex",
                        help="O ColImpact representa flexão; cisalhamento e flexo-cisalhamento não são comparáveis.")
so_balanco = f2.checkbox("Somente configuração em balanço (C)", value=False, key="v_bal")
mascara = pd.Series(True, index=df.index)
if so_flexao and mapa.get("ruptura"):
    mascara &= df[mapa["ruptura"]].map(val.codigo_banco) == "1"
if so_balanco and mapa.get("config"):
    mascara &= df[mapa["config"]].astype(str).str.strip().str.upper() == "C"
idx_ok = list(df.index[mascara])
if not idx_ok:
    st.warning("Nenhum ensaio passa nos filtros (ou as colunas de ruptura/configuração não foram reconhecidas).")
    st.stop()
st.write(f"**{len(idx_ok)}** ensaios nos filtros.")

nome_col = mapa.get("nome") or df.columns[0]


def nome_ensaio(i):
    return str(df.loc[i, nome_col]).strip()


def ler_hist_upload(arquivo):
    try:
        return val.ler_historico(arquivo.getvalue())
    except Exception as exc:
        st.error(f"{arquivo.name}: {exc}")
        return None


@st.cache_data(show_spinner=False, max_entries=40)
def executar_ensaio(p_json, codigo_pd, modo, hist_bytes, tol_, max_iter_, com_curva):
    p = json.loads(p_json)
    hist = val.ler_historico(hist_bytes) if hist_bytes else None
    return val.rodar_ensaio(p, dict(codigo_pd=codigo_pd), hist, modo, tol_, max_iter_, com_curva=com_curva)


aba_ind, aba_lote = st.tabs(["Ensaio individual", "Lote (estatística)"])

# --------------------------------------------------------------------------------------
# 2. Ensaio individual
# --------------------------------------------------------------------------------------
def aba_individual():
    i_sel = st.selectbox("Ensaio", idx_ok, format_func=lambda i: f"{i + 1}. {nome_ensaio(i)}", key=f"v_sel_{fid}")
    linha = df.loc[i_sel]
    chave_t = f"{fid}_{i_sel}"

    trocar = False
    if tipo == "retangular":
        trocar = st.checkbox("Inverter B e H (flexão em torno do outro eixo)", key=f"v_sw_{chave_t}",
                             help="Por padrão a força age na direção de H (profundidade).")

    try:
        p0, info0, av0 = val.parametros_ensaio(
            linha, mapa, tipo, Es_gpa=Es_gpa, n_elementos=int(n_el), gamma_c=gamma_c, gamma_s=gamma_s,
            gamma_f3=gamma_f3, trocar_BH=trocar)
    except Exception as exc:
        st.error(str(exc))
        return

    cA, cB = st.columns(2)
    nd_manual = None
    if cA.checkbox("Informar Nd manualmente", key=f"v_ndm_{chave_t}"):
        nd_manual = cA.number_input("Nd (kN), (+) compressão", value=float(round(info0["Nd"], 1)), step=10.0,
                                    key=f"v_nd_{chave_t}")
    camadas = None
    nb_circ = None
    if tipo == "retangular":
        txt = cB.text_input("Barras por camada (ao longo de H, separadas por vírgula)",
                            value=",".join(str(x) for x in info0["camadas_sugeridas"]), key=f"v_cam_{chave_t}_{int(trocar)}",
                            help="Total de barras no banco: " + str(info0["n_barras_total"]))
        try:
            camadas = [int(x) for x in txt.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error("Use apenas números inteiros separados por vírgula.")
            return
    else:
        nb_circ = int(cB.number_input("Nº de barras (par)", min_value=4, max_value=64, step=2,
                                      value=max(4, int(info0["n_barras_total"]) // 2 * 2), key=f"v_nbc_{chave_t}"))

    try:
        p, info, avisos = val.parametros_ensaio(
            linha, mapa, tipo, Es_gpa=Es_gpa, n_elementos=int(n_el), gamma_c=gamma_c, gamma_s=gamma_s,
            gamma_f3=gamma_f3, Nd_manual=nd_manual, trocar_BH=trocar, camadas=camadas, n_barras_circ=nb_circ)
    except Exception as exc:
        st.error(str(exc))
        return
    for a in avisos:
        st.warning(a)
    if tipo == "retangular":
        n_tot = sum(p["n_barras"])
        if n_tot != info["n_barras_total"]:
            st.warning(f"As camadas somam {n_tot} barras, mas o banco informa {info['n_barras_total']}.")

    m = st.columns(5)
    if tipo == "retangular":
        m[0].metric("Seção B × H", f"{p['b'] * 1000:.0f} × {p['h'] * 1000:.0f} mm")
    else:
        m[0].metric("Diâmetro D", f"{p['D'] * 1000:.0f} mm")
    m[1].metric("L (balanço)", f"{p['L'] * 1000:.0f} mm")
    m[2].metric("f'c / fy", f"{p['fck']:g} / {p['fyk']:g} MPa")
    m[3].metric("Nd", f"{p['Nd']:.0f} kN", help=f"Razão de carga axial P/(f'c·Ag) = {info['ALR']:.3f}")
    m[4].metric("Armadura", f"{info['n_barras_total']} Ø{p['bitola']:g}")

    hist_up = st.file_uploader(
        "Arquivo de força-deslocamento deste ensaio (.txt, opcional)", type=["txt", "tsv", "csv"], key=f"v_h_{chave_t}",
        help="Baixe na página do ensaio, em nisee.berkeley.edu/spd. Sem ele, o app mostra só a resposta do modelo.")
    hist = ler_hist_upload(hist_up) if hist_up is not None else None
    if hist is not None and val.nome_normalizado(hist["nome"]) != val.nome_normalizado(nome_ensaio(i_sel)):
        st.info(f"O nome no arquivo ('{hist['nome']}') difere do ensaio escolhido ('{nome_ensaio(i_sel)}'). "
                "Confira se é o arquivo certo.")

    if st.button("▶ Rodar ensaio", type="primary", key=f"v_run_{chave_t}"):
        try:
            with st.spinner("Calculando o diagrama N, M, 1/r e a capacidade lateral..."):
                out = executar_ensaio(json.dumps(p, sort_keys=True), info["codigo_pd"], modo_pd,
                                      hist_up.getvalue() if hist_up is not None else None, float(tol), max_iter, True)
            ss["v_resultado"] = dict(chave=chave_t, out=out, hist=hist, p=p, nome=nome_ensaio(i_sel))
        except Exception as exc:
            st.error(f"Não foi possível concluir a análise: {exc}")
            with st.expander("Detalhes técnicos"):
                st.code(traceback.format_exc())

    res = ss.get("v_resultado")
    if res and res["chave"] == chave_t:
        out, hist_r = res["out"], res["hist"]
        cap = out["cap"]
        base = "Feff = Msd/L (com P-Δ)" if out["usa_feff"] else "força do atuador Q"
        st.subheader(res["nome"])
        r1 = st.columns(4)
        r1[0].metric("Mrd", f"{cap['Mrd']:.1f} kN·m")
        r1[1].metric("Força de ruptura do modelo", f"{out['F_modelo']:.1f} kN", help=f"Base de comparação: {base}.")
        r1[2].metric("Desl. no topo na ruptura (modelo)", f"{cap['desl_u_mm']:.1f} mm")
        if "picos" in out:
            pk = out["picos"]
            r1[3].metric("Força máxima do ensaio", f"{pk['medio']:.1f} kN",
                         help=f"+: {pk['+'][0]:.1f} kN (a {pk['+'][1]:.1f} mm)  ·  −: {pk['-'][0]:.1f} kN (a {pk['-'][1]:.1f} mm).")
            razao = out["razao"]
            if np.isfinite(razao):
                (st.success if 0.85 <= razao <= 1.15 else st.info)(
                    f"Modelo / ensaio = **{razao:.3f}** (base de comparação: {base}).")
        if not cap["convergiu"]:
            st.warning("A iteração da rigidez não linear não convergiu na ruptura; aumente o máximo de iterações.")
        fig = plots.plot_validacao_ensaio(hist_r, out, lang)
        st.pyplot(fig)
        cdl1, cdl2 = st.columns(2)
        cdl1.download_button("⬇️ Figura (PNG, 600 dpi)", plots.fig_to_png(plots.plot_validacao_ensaio(hist_r, out, lang, 600), 600),
                             file_name="ColImpact_validacao_ensaio.png", mime="image/png")
        cdl2.download_button("⬇️ Curva do modelo (CSV)",
                             out["curva"].to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                             file_name="ColImpact_curva_modelo_ensaio.csv", mime="text/csv")


with aba_ind:
    aba_individual()

# --------------------------------------------------------------------------------------
# 3. Lote
# --------------------------------------------------------------------------------------
with aba_lote:
    st.markdown(
        "Envie **vários arquivos de força-deslocamento** de uma vez. O app associa cada um ao ensaio pelo nome na "
        "primeira linha do arquivo, roda todos com as configurações da barra lateral e calcula a estatística da razão "
        "modelo/ensaio (média e coeficiente de variação). As barras são distribuídas automaticamente."
    )
    ups = st.file_uploader("Arquivos de força-deslocamento (.txt)", type=["txt", "tsv", "csv"], accept_multiple_files=True,
                           key=f"v_lote_{fid}")
    if ups and st.button("▶ Rodar lote", type="primary", key=f"v_runlote_{fid}"):
        nomes = {}
        for i in df.index:
            nomes.setdefault(val.nome_normalizado(nome_ensaio(i)), i)
        linhas_res, sem_par, erros = [], [], []
        barra = st.progress(0.0, text="Lendo arquivos...")
        for k, up in enumerate(ups):
            barra.progress(k / len(ups), text=f"{k + 1}/{len(ups)}: {up.name}")
            try:
                h = val.ler_historico(up.getvalue())
            except Exception as exc:
                erros.append((up.name, str(exc)))
                continue
            i = nomes.get(val.nome_normalizado(h["nome"])) or nomes.get(val.nome_normalizado(up.name.rsplit(".", 1)[0]))
            if i is None:
                sem_par.append(f"{up.name} (nome no arquivo: '{h['nome']}')")
                continue
            if i not in idx_ok:
                erros.append((nome_ensaio(i), "fora dos filtros (ruptura/configuração)"))
                continue
            try:
                p_i, info_i, _ = val.parametros_ensaio(df.loc[i], mapa, tipo, Es_gpa=Es_gpa, n_elementos=int(n_el),
                                                       gamma_c=gamma_c, gamma_s=gamma_s, gamma_f3=gamma_f3)
                o = executar_ensaio(json.dumps(p_i, sort_keys=True), info_i["codigo_pd"], modo_pd, up.getvalue(),
                                    float(tol), max_iter, False)
                linhas_res.append({
                    "Ensaio": nome_ensaio(i),
                    "B (mm)": round(p_i["b"] * 1000, 1) if tipo == "retangular" else np.nan,
                    "H / D (mm)": round((p_i["h"] if tipo == "retangular" else p_i["D"]) * 1000, 1),
                    "L (mm)": round(p_i["L"] * 1000, 1), "f'c (MPa)": p_i["fck"], "fy (MPa)": p_i["fyk"],
                    "P/(f'c·Ag)": round(info_i["ALR"], 3), "Nd (kN)": round(p_i["Nd"], 1),
                    "Mrd (kN·m)": round(o["cap"]["Mrd"], 2),
                    "F modelo (kN)": round(o["F_modelo"], 2), "F ensaio (kN)": round(o["picos"]["medio"], 2),
                    "F modelo / F ensaio": round(o["razao"], 3),
                    "Base": "Feff" if o["usa_feff"] else "atuador",
                })
            except Exception as exc:
                erros.append((nome_ensaio(i), str(exc)))
        barra.progress(1.0, text="Concluído")
        ss["v_lote"] = dict(fid=fid, df=pd.DataFrame(linhas_res), sem_par=sem_par, erros=erros)

    lote = ss.get("v_lote")
    if lote and lote["fid"] == fid:
        dfr = lote["df"]
        if len(dfr):
            r = dfr["F modelo / F ensaio"].replace([np.inf, -np.inf], np.nan).dropna()
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Ensaios", f"{len(r)}")
            s2.metric("Média modelo/ensaio", f"{r.mean():.3f}")
            s3.metric("Coef. de variação", f"{(r.std(ddof=1) / r.mean() * 100) if len(r) > 1 else 0:.1f} %")
            s4.metric("Mín. – máx.", f"{r.min():.2f} – {r.max():.2f}")
            st.pyplot(plots.plot_validacao_lote(dfr, lang))
            st.dataframe(dfr, hide_index=True)
            st.download_button("⬇️ Tabela do lote (CSV)", dfr.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                               file_name="ColImpact_validacao_lote.csv", mime="text/csv")
        else:
            st.warning("Nenhum ensaio foi calculado.")
        if lote["sem_par"]:
            with st.expander(f"{len(lote['sem_par'])} arquivo(s) sem ensaio correspondente na tabela"):
                st.write("\n".join(f"- {x}" for x in lote["sem_par"]))
        if lote["erros"]:
            with st.expander(f"{len(lote['erros'])} ensaio(s) com problema"):
                st.write("\n".join(f"- **{n}**: {e}" for n, e in lote["erros"]))
