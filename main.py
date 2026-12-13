import pandas as pd
import matplotlib.pyplot as plt

# 1. Načítame Excel súbor
df = pd.read_excel("ENB2012_data.xlsx")

# 2. Dáme stĺpcom zrozumiteľné názvy namiesto X1-X8 a Y1-Y2
df.columns = [
    "Relative_Compactness",      # X1: Relatívna kompaktnosť
    "Surface_Area",              # X2: Celková plocha povrchu
    "Wall_Area",                 # X3: Plocha stien
    "Roof_Area",                 # X4: Plocha strechy
    "Overall_Height",            # X5: Celková výška budovy
    "Orientation",               # X6: Orientácia podľa svetových strán
    "Glazing_Area",              # X7: Plocha zasklenia (okien)
    "Glazing_Area_Distribution", # X8: Rozloženie zasklenia
    "Heating_Load",              # Y1: Vykurovacia záťaž (NÁŠ CIEĽ)
    "Cooling_Load"               # Y2: Chladiaca záťaž (odstránime)
]

# Odstránime Cooling_Load, pretože podľa zadania sa nesmie použiť
df = df.drop(columns=["Cooling_Load"])

# 3. Skontrolujeme chýbajúce hodnoty a rozsahy čísel
print("Počet chýbajúcich hodnôt v každom stĺpci:")
print(df.isnull().sum())

print("\nMinimálne a maximálne hodnoty:")
print(df.describe().loc[["min", "max"]].round(2))

# 4. Vykreslíme 2 grafy závislosti Heating_Load od vlastností budovy
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Graf 1: Výška budovy vs Vykurovanie
axes[0].scatter(df["Overall_Height"], df["Heating_Load"], alpha=0.5, color="royalblue")
axes[0].set_title("Vplyv výšky budovy na vykurovanie")
axes[0].set_xlabel("Overall Height (m)")
axes[0].set_ylabel("Heating Load")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Graf 2: Plocha strechy vs Vykurovanie
axes[1].scatter(df["Roof_Area"], df["Heating_Load"], alpha=0.5, color="darkorange")
axes[1].set_title("Vplyv plochy strechy na vykurovanie")
axes[1].set_xlabel("Roof Area (m²)")
axes[1].set_ylabel("Heating Load")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150)  # Uložíme obrázok pre správu
plt.show()