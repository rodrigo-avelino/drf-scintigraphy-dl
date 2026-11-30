"""Chegada do bolus ao campo de visao em cada estudo real, contada a partir
do inicio da aquisicao (Metodos do artigo, representacoes de entrada).

O artigo descarta o bloco de 0 a 1 min e a linha de base por ROI usa de 60 a
150 s, ambos contados do inicio da aquisicao; as diretrizes contam a partir da
injecao ou da chegada do bolus. Este script mede essa defasagem.

Metodo: projecao posterior original (quadros de 10 s); contagens do campo
inteiro em cada quadro; plato = mediana das contagens entre 60 e 120 s. A
chegada e o inicio do primeiro quadro que passa de 10% do plato, e a subida e o
inicio do primeiro que passa de 50%. Se o primeiro quadro (0 a 10 s) ja passa
do limiar, o bolus chegou nesse quadro ou antes do inicio da aquisicao.

Grava data/checagens/bolus_por_estudo.csv e imprime o resumo por conjunto.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eda_sanity as e  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAIDA = ROOT / "data" / "checagens"


def primeiro_acima(tot, t, frac, plato):
    """Inicio (s) do primeiro quadro com contagens >= frac * plato."""
    return float(t[int(np.argmax(tot >= frac * plato))])


def medir(path):
    cube, t, _ = e.load_dynamic(path)
    tot = cube.reshape(len(cube), -1).sum(axis=1).astype(float)
    plato = float(np.median(tot[(t >= 60) & (t < 120)]))
    return dict(dt_s=float(t[1] - t[0]),
                chegada_s=primeiro_acima(tot, t, 0.10, plato),
                subida_s=primeiro_acima(tot, t, 0.50, plato),
                frac_q0=tot[0] / plato, frac_q1=tot[1] / plato)


def main():
    m = pd.read_csv(ROOT / "data" / "master.csv")
    m = m[m.dataset.isin(["drsprg", "drsbru"])]
    d = pd.DataFrame([dict(study=r.study, conjunto=r.dataset, **medir(r.path_post))
                      for r in m.itertuples()])
    SAIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA / "bolus_por_estudo.csv", index=False)
    for c, g in d.groupby("conjunto"):
        print(f"\n{c}: {len(g)} estudos; quadros de {sorted(g.dt_s.unique())} s")
        for col, rot in (("chegada_s", "chegada (10% do plato)"),
                         ("subida_s", "subida (50% do plato)")):
            cont = g[col].value_counts().sort_index()
            print(f"  {rot}, inicio do quadro em s: "
                  + ", ".join(f"{int(k)} s: {v}" for k, v in cont.items()))
        print(f"  primeiro quadro (0 a 10 s) com >= 50% do plato: "
              f"{int((g.frac_q0 >= 0.5).sum())}; com >= 10%: "
              f"{int((g.frac_q0 >= 0.1).sum())}")
        print(f"  fracao do plato no 1o quadro: mediana {g.frac_q0.median():.2f} "
              f"(min {g.frac_q0.min():.2f}, max {g.frac_q0.max():.2f})")


if __name__ == "__main__":
    main()
