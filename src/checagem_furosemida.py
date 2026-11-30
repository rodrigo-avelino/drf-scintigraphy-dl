"""Erro das redes nos adultos que receberam furosemida antes de 20 min, contra
os adultos sem furosemida (Resultados do artigo). Descritivo, sem regra e sem
re-treino.

Em 24 adultos a furosemida foi injetada entre 13 e 18 min, entao os ultimos 2
a 7 quadros de 1 min da entrada sao posteriores a ela. Se as redes se
confundissem com esses quadros, o erro seria maior nesse grupo.

Controle: a PDI recalibrada usa so de 60 a 150 s e nao ve os quadros depois
do diuretico. Se ela tambem errar mais no grupo com furosemida, a diferenca
vem dos casos (por exemplo, mais estudos nas pontas da DRF), nao dos quadros.
Por isso tambem se compara, estudo a estudo, o erro da rede menos o da PDI.

Fontes: tempo da furosemida na planilha do drsprg (coluna "T - FRU");
predicoes da validacao interna (4 sementes por fold), como no artigo; o erro
de cada estudo e a media do erro absoluto entre as sementes. O mosaico aparece
com e sem a execucao que nao convergiu. IC 95% por bootstrap dos estudos,
reamostrados dentro de cada grupo (5000 reamostragens, semente 0).

Grava data/checagens/furosemida_erro.csv e imprime o resumo.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fase4_analise as a  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAIDA = ROOT / "data" / "checagens"
PLANILHA = (ROOT / "dynamicrenalstudy_DICOM_package" / "database" / "TABLES_b"
            / "drsprg" / "data_tables_export_120719.xlsx")


def tempos_furosemida():
    d = pd.read_excel(PLANILHA, sheet_name="MAG3_IN_VIVO", header=None)
    d = d.iloc[2:, [0, 3]]
    d.columns = ["study", "t_furosemida_min"]
    d = d[d.study.astype(str).str.startswith("drsprg")]
    d["t_furosemida_min"] = pd.to_numeric(d.t_furosemida_min, errors="coerce")
    return d.set_index("study")


def grupo(t):
    if np.isnan(t):
        return "sem furosemida"
    return "furosemida < 20 min" if t < 20 else "furosemida >= 20 min"


def boot_dif(x, y, n=a.N_BOOT, semente=a.SEMENTE_BOOT):
    """Diferenca de medias entre dois grupos de estudos (x - y), IC 95%."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(semente)
    bx = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    by = y[rng.integers(0, len(y), size=(n, len(y)))].mean(axis=1)
    return x.mean() - y.mean(), np.percentile(bx - by, 2.5), \
        np.percentile(bx - by, 97.5)


def erros_por_estudo():
    """Erro absoluto por estudo (media entre sementes) de cada metodo."""
    fontes = [(a.q.PASTA, a.q.NOME), (a.q.PASTA_F3, "fase3")]
    preds, falt = a._ler_bracos(a._bracos_artigo(True), fontes)
    if falt:
        sys.exit(f"Predicoes incompletas: {falt}")
    cols = {}
    for rot, d in preds.items():
        curto = a.CURTO[rot]
        cols[curto] = a.erro_por_estudo(d).ea
        ex = a.por_execucao(d)
        ruins = ex[ex.mae > a.LIMIAR_NAO_CONVERGIU][["semente", "fold"]]
        if len(ruins):
            excl = list(ruins.itertuples(index=False, name=None))
            cols[curto + "_sem_falha"] = a.erro_por_estudo(
                a.sem_execucoes(d, excl)).ea
    e = pd.DataFrame(cols)
    p, _ = a.pdi_por_estudo()
    e["pdi_recal"] = (p.pdi_recal - p.y).abs()
    e["y"] = p.y
    return e


def main():
    e = erros_por_estudo()
    e = e[e.index.str.startswith("drsprg")].join(tempos_furosemida())
    e["grupo"] = e.t_furosemida_min.map(grupo)
    e["faixa"] = np.where((e.y < 35) | (e.y >= 65), "pontas", "centro")
    SAIDA.mkdir(parents=True, exist_ok=True)
    e.to_csv(SAIDA / "furosemida_erro.csv")

    fur, sem = e[e.grupo == "furosemida < 20 min"], e[e.grupo == "sem furosemida"]
    print(f"Adultos: {len(e)}; furosemida < 20 min: {len(fur)}; sem "
          f"furosemida: {len(sem)}; furosemida >= 20 min: "
          f"{int((e.grupo == 'furosemida >= 20 min').sum())} (fora da comparacao)")
    for g, nome in ((fur, "furosemida < 20 min"), (sem, "sem furosemida")):
        print(f"  {nome}: pontas {int((g.faixa == 'pontas').sum())}, centro "
              f"{int((g.faixa == 'centro').sum())}; DRF de {g.y.min():.0f} a "
              f"{g.y.max():.0f}%")
    metodos = [c for c in ("colapsado_1x1", "mosaico_3x3", "mosaico_3x3_sem_falha",
                           "r3d18", "pdi_recal") if c in e.columns]
    print("\nMAE (pp): furosemida < 20 min | sem furosemida | diferenca (IC 95%)")
    # os estudos com DRF de 0% ou 100% (um rim sem funcao mensuravel) so
    # existem no grupo sem furosemida e concentram os maiores erros; por isso
    # as comparacoes tambem aparecem sem eles
    extremos = [0, 100]
    filtros = {
        "todos": lambda g: g,
        "todos sem DRF de 0% ou 100%": lambda g: g[~g.y.isin(extremos)],
        "pontas": lambda g: g[g.faixa == "pontas"],
        "pontas sem DRF de 0% ou 100%":
            lambda g: g[(g.faixa == "pontas") & ~g.y.isin(extremos)],
        "centro": lambda g: g[g.faixa == "centro"],
    }
    for faixa, filtro in filtros.items():
        f_, s_ = filtro(fur), filtro(sem)
        print(f"[{faixa}: n = {len(f_)} contra {len(s_)}]")
        for m in metodos:
            dif, lo, hi = boot_dif(f_[m], s_[m])
            print(f"  {m:24s} {f_[m].mean():6.2f} | {s_[m].mean():6.2f} | "
                  f"{dif:+6.2f} ({lo:+.2f} a {hi:+.2f})")
        for m in ("r3d18", "mosaico_3x3_sem_falha", "colapsado_1x1"):
            if m in e.columns:
                dif, lo, hi = boot_dif(f_[m] - f_.pdi_recal, s_[m] - s_.pdi_recal)
                print(f"  {m + ' menos PDI':24s} {(f_[m] - f_.pdi_recal).mean():6.2f} | "
                      f"{(s_[m] - s_.pdi_recal).mean():6.2f} | {dif:+6.2f} "
                      f"({lo:+.2f} a {hi:+.2f})")


if __name__ == "__main__":
    main()
