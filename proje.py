import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")
KLASOR = Path(__file__).parent
CIKTI = KLASOR / "sonuclar"
SINIFLAR = ["Olumsuz", "Nötr", "Olumlu"]
TOHUM = 42


def veriyi_yukle():
    """Yorumları okur, 1-5 puanı üç sınıfa çevirir (1-2, 3, 4-5)."""
    ham = pd.read_parquet(KLASOR / "veri" / "tripadvisor.parquet")
    df = pd.DataFrame({
        "yorum": ham["text"].str.strip(),
        "puan": ham["prediction"].map(lambda p: int(p[0]["label"])),
    })
    df["sinif"] = df["puan"].map(
        {1: "Olumsuz", 2: "Olumsuz", 3: "Nötr", 4: "Olumlu", 5: "Olumlu"})
    return df


def boru_hatti(model, onbellek=None):
    """TF-IDF yalnızca eğitim verisinden öğrenilir, test verisi sızmaz.

    onbellek: aynı TF-IDF hesabının her ayar için tekrarlanmasını önler.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=5, sublinear_tf=True)),
        ("model", model),
    ], memory=onbellek)


def modelleri_egit(X, y):
    """İki modelin ayarlarını 5 katlı çapraz doğrulama ile seçer.

    Sınıflar dengesiz olduğu için iki modele de dengesizliği hesaba katma
    seçeneği verilir (NB: fit_prior, LR: class_weight).
    """
    adaylar = {
        "Naive Bayes": (MultinomialNB(), {
            "model__alpha": [0.01, 0.1, 0.5, 1.0],
            "model__fit_prior": [True, False]}),
        "Lojistik Regresyon": (LogisticRegression(max_iter=1000), {
            "model__alpha": [0.1, 1, 10],  # düzenlileştirme gücü (eski adıyla 1/C)
            "model__class_weight": [None, "balanced"]}),
    }
    kat = StratifiedKFold(5, shuffle=True, random_state=TOHUM)
    egitilen = {}
    for ad, (model, ayarlar) in adaylar.items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as onbellek:
            arama = GridSearchCV(boru_hatti(model, onbellek), ayarlar,
                                 scoring="f1_macro", cv=kat, n_jobs=4)
            arama.fit(X, y)
        i = arama.best_index_
        print(f"{ad}: {arama.best_params_} | çapraz doğrulama makro F1 = "
              f"{arama.best_score_:.3f} ± {arama.cv_results_['std_test_score'][i]:.3f}")
        egitilen[ad] = arama.best_estimator_
    return egitilen


def f1_farki_araligi(y, tahmin_a, tahmin_b, tekrar=1000):
    """Makro F1 farkı (b - a) için %95 bootstrap güven aralığı."""
    kod = {s: i for i, s in enumerate(SINIFLAR)}
    y, a, b = (np.array([kod[v] for v in d]) for d in (y, tahmin_a, tahmin_b))

    def makro_f1(g, t):
        m = np.bincount(3 * g + t, minlength=9).reshape(3, 3)
        return np.mean(2 * np.diag(m) / (m.sum(0) + m.sum(1)))

    rng = np.random.default_rng(TOHUM)
    farklar = []
    for _ in range(tekrar):
        s = rng.integers(0, len(y), len(y))
        farklar.append(makro_f1(y[s], b[s]) - makro_f1(y[s], a[s]))
    return np.percentile(farklar, [2.5, 97.5])


def degerlendir(modeller, X, y):
    """Genel skorları, sınıf bazında F1'i ve tahminleri döndürür."""
    genel, sinif_f1, tahminler = [], {}, {}
    for ad, model in modeller.items():
        t = model.predict(X)
        tahminler[ad] = t
        genel.append({"Model": ad, "Doğruluk": accuracy_score(y, t),
                      "Makro F1": f1_score(y, t, average="macro")})
        sinif_f1[ad] = f1_score(y, t, average=None, labels=SINIFLAR)
    return (pd.DataFrame(genel).set_index("Model"),
            pd.DataFrame(sinif_f1, index=SINIFLAR).T, tahminler)


def grafikleri_ciz(df, sinif_f1, y_test, tahminler):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    cubuk = ax.bar(SINIFLAR, df["sinif"].value_counts()[SINIFLAR], color="#4C78A8")
    ax.bar_label(cubuk)
    ax.margins(y=0.1)
    ax.set(title="Sınıf dağılımı", ylabel="Yorum sayısı")
    fig.tight_layout()
    fig.savefig(CIKTI / "sinif_dagilimi.png", dpi=150)

    ax = sinif_f1.T.plot.bar(rot=0, figsize=(6, 4), color=["#F58518", "#4C78A8"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f")
    ax.set(title="Sınıf bazında F1 (test verisi)", ylabel="F1", ylim=(0, 1.1))
    ax.legend(loc="upper left")
    ax.figure.tight_layout()
    ax.figure.savefig(CIKTI / "sinif_f1.png", dpi=150)

    fig, eksenler = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (ad, t) in zip(eksenler, tahminler.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, t, labels=SINIFLAR, normalize="true", values_format=".2f",
            cmap="Blues", colorbar=False, ax=ax)
        ax.set(title=ad, xlabel="Tahmin", ylabel="Gerçek")
    fig.tight_layout()
    fig.savefig(CIKTI / "karisiklik_matrisi.png", dpi=150)
    plt.close("all")


def main():
    CIKTI.mkdir(exist_ok=True)
    df = veriyi_yukle()
    print(f"Yorum sayısı: {len(df)}\n{df['sinif'].value_counts().to_string()}\n")

    # 1) Ana deney: verinin gerçek dağılımı, %80 eğitim / %20 test
    X_eg, X_te, y_eg, y_te = train_test_split(
        df["yorum"], df["sinif"], test_size=0.2, stratify=df["sinif"],
        random_state=TOHUM)
    modeller = modelleri_egit(X_eg, y_eg)
    genel, sinif_f1, tahminler = degerlendir(modeller, X_te, y_te)

    # Alt sınır: her yoruma en kalabalık sınıfı (Olumlu) veren model
    t = DummyClassifier(strategy="most_frequent").fit(X_eg, y_eg).predict(X_te)
    genel.loc["Hep 'Olumlu' diyen"] = [accuracy_score(y_te, t),
                                       f1_score(y_te, t, average="macro")]

    print("\nGenel sonuçlar (test)\n", genel.round(3).to_string())
    print("\nSınıf bazında F1 (test)\n", sinif_f1.round(3).to_string())
    alt, ust = f1_farki_araligi(y_te, *tahminler.values())
    print(f"\nMakro F1 farkı (LR - NB) %95 güven aralığı: [{alt:.3f}, {ust:.3f}]")
    for ad, t in tahminler.items():
        print(f"\n{ad}\n{classification_report(y_te, t, labels=SINIFLAR, digits=3)}")

    # 2) Kontrol deneyi: nötr yalnızca az örnek olduğu için mi zor?
    #    Her sınıftan eşit sayıda yorumla aynı işlem tekrarlanır.
    n = df["sinif"].value_counts().min()
    denge = df.groupby("sinif").sample(n, random_state=TOHUM)
    Xd_eg, Xd_te, yd_eg, yd_te = train_test_split(
        denge["yorum"], denge["sinif"], test_size=0.2, stratify=denge["sinif"],
        random_state=TOHUM)
    print(f"\nKontrol deneyi: her sınıftan {n} yorum")
    genel_d, sinif_f1_d, _ = degerlendir(modelleri_egit(Xd_eg, yd_eg), Xd_te, yd_te)
    print(genel_d.round(3).to_string(), "\n", sinif_f1_d.round(3).to_string())

    # 3) Lojistik regresyonda her sınıfı en çok destekleyen kelimeler
    lr = modeller["Lojistik Regresyon"]
    kelimeler = lr["tfidf"].get_feature_names_out()
    print("\nLojistik regresyonda sınıfların en belirleyici kelimeleri")
    for sinif, katsayi in zip(lr["model"].classes_, lr["model"].coef_):
        print(f"  {sinif}: {', '.join(kelimeler[katsayi.argsort()[::-1][:12]])}")

    genel.round(4).to_csv(CIKTI / "genel_sonuclar.csv", encoding="utf-8-sig")
    sinif_f1.round(4).to_csv(CIKTI / "sinif_f1.csv", encoding="utf-8-sig")
    sinif_f1_d.round(4).to_csv(CIKTI / "sinif_f1_dengeli.csv", encoding="utf-8-sig")
    grafikleri_ciz(df, sinif_f1, y_te, tahminler)
    print(f"\nGrafikler ve tablolar: {CIKTI}")


if __name__ == "__main__":
    main()
