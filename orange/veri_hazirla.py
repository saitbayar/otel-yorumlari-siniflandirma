"""Orange için her sınıftan rastgele 500 yorum seçer (toplam 1.500)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from proje import TOHUM, veriyi_yukle

df = veriyi_yukle()
ornek = (df.groupby("sinif").sample(500, random_state=TOHUM)
           .sample(frac=1, random_state=TOHUM))
cikti = Path(__file__).with_name("otel_yorumlari_1500.tab")
with open(cikti, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    # Orange'ın üç satırlık başlığı: sütun adı, türü, rolü
    w.writerow(["sinif", "puan", "yorum"])
    w.writerow(["discrete", "string", "string"])
    w.writerow(["class", "meta", "meta include=True"])
    for s in ornek.itertuples():
        w.writerow([s.sinif, s.puan, " ".join(s.yorum.split())])
print(cikti.name, len(ornek), ornek["sinif"].value_counts().to_dict())
