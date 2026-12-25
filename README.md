# Otel Yorumlarından Müşteri Memnuniyetinin Tahmini

TripAdvisor veri setinde olumlu, nötr ve olumsuz yorumların Naive Bayes ve lojistik regresyon ile sınıflandırılması. İleri Veri Madenciliği dersi final projesi.

## Araştırma sorusu

Otel yorumlarını olumlu, nötr ve olumsuz olarak ayırmada Naive Bayes mi, lojistik regresyon mu daha başarılıdır ve en zor tahmin edilen sınıf nötr müdür?

## Sonuç

Bu veri setinde **lojistik regresyon daha başarılıdır ve iki modelde de en zor sınıf nötrdür.** Test verisi 4.099 yorumdur.

| Model | Doğruluk | Makro F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 |
|---|---|---|---|---|---|
| Naive Bayes | %78,4 | 0,659 | 0,727 | 0,366 | 0,884 |
| **Lojistik regresyon** | **%82,8** | **0,709** | 0,775 | 0,438 | 0,913 |
| Her yoruma "olumlu" diyen | %73,7 | 0,283 | | | |

- Makro F1 farkının %95 güven aralığı: 0,035 ile 0,067
- Her sınıftan eşit sayıda (2.184) yorumla yapılan kontrol deneyinde de nötr en düşük F1'i almıştır.

![Sınıf bazında F1](sonuclar/sinif_f1.png)

## Yöntem

1. Puanlar sınıfa çevrilir: 1-2 olumsuz, 3 nötr, 4-5 olumlu.
2. Veri %80 eğitim, %20 test olarak ayrılır.
3. Yorumlar TF-IDF ile sayısallaştırılır.
4. Model ayarları 5 katlı çapraz doğrulama ve makro F1 ile seçilir.
5. Modeller test verisinde karşılaştırılır.

## Çalıştırma

Python 3.12 ile denenmiştir.

1. [Veri dosyasını](https://huggingface.co/datasets/argilla/tripadvisor-hotel-reviews/resolve/main/data/train-00000-of-00001-0e99e58b23dccc25.parquet) (yaklaşık 20 MB) indirin ve `veri/tripadvisor.parquet` adıyla kaydedin.
2. Kütüphaneleri kurup kodu çalıştırın:

```
pip install -r requirements.txt
python proje.py
```

Tablolar ve grafikler `sonuclar` klasörüne yazılır.

## Dosyalar

- `proje.py`: analizin tamamı
- `sonuclar/`: tablolar, grafikler ve program çıktısı
- `orange/`: aynı sürecin 1.500 yorumluk (her sınıftan 500, rastgele) Orange gösterimi. Akış için Orange'ın Text eklentisi gerekir. Dosya yolu bulunamazsa Corpus kutusunda `otel_yorumlari_1500.tab` seçilmelidir. Raporlanan sonuçlar verinin tamamından gelir.

## Kaynaklar

- Veri: [TripAdvisor Hotel Reviews](https://huggingface.co/datasets/argilla/tripadvisor-hotel-reviews), CC BY-NC 4.0. Alam, M. H., Ryu, W.-J., Lee, S. (2016). Joint multi-grain topic sentiment: modeling semantic aspects for online reviews. *Information Sciences*, 339, 206-223. `orange/` klasöründeki dosya bu verinin bir alt kümesidir.
- Çıkış makalesi: Nadeem, A. vd. (2025). Resolving ambiguity in natural language for enhancement of aspect-based sentiment analysis of hotel reviews. *PeerJ Computer Science*, 11, e2635. https://doi.org/10.7717/peerj-cs.2635
