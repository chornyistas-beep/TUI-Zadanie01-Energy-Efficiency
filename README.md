```markdown
# Predikcia energetickej náročnosti budov (MLP v PyTorch)

Semestrálny projekt z predmetu **Techniky umelej inteligencie** (Zadanie 01: Regresia | MLP). Cieľom projektu je predikovať tepelnú záťaž budov pri vykurovaní (`Heating Load`) na základe ich geometrických a konštrukčných parametrov pomocou viacvrstvového perceptrónu v knižnici PyTorch a porovnať jeho presnosť s lineárnou regresiou.

## Zdroj dát
* **Názov:** Energy Efficiency Data Set (UCI ID 242)
* **Odkaz:** https://archive.ics.uci.edu/dataset/242/energy+efficiency
* **Súbor:** `ENB2012_data.xlsx` (768 vzoriek, 8 vstupných príznakov, cieľová premenná `Y1` – Heating Load; `Y2` – Cooling Load je odstránená).

## Štruktúra repozitára
* `ENB2012_data.xlsx` – vstupná dátová množina.
* `main.py` – načítanie dát, kontrola rozsahu hodnôt a chýbajúcich dát, generovanie grafov exploračnej analýzy (`eda_plots.png`).
* `train.py` – rozdelenie dát (70:15:15), škálovanie (`StandardScaler`), definícia modelov v PyTorch (`LinearBaseline`, `MLP1Hidden`, `MLP2Hidden`), výber hyperparametrov na validačnej množine, trénovanie, výpočet metrík (`MAE`, `RMSE`, `R²`), analýza najväčších chýb a generovanie grafov (`learning_curves.png`, `actual_vs_predicted.png`).

## Postup spustenia

1. Nainštalujte potrebné knižnice:
```bash
pip install torch pandas numpy scikit-learn matplotlib openpyx