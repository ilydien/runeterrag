# BAB I PENDAHULUAN

## Daftar Isi

- [1.1 Latar Belakang](#11-latar-belakang)
- [1.2 Rumusan Masalah](#12-rumusan-masalah)
- [1.3 Tujuan](#13-tujuan)
- [1.4 Batasan Masalah](#14-batasan-masalah)
- [1.5 Manfaat](#15-manfaat)
  - [1.5.1 Manfaat Teoretis](#151-manfaat-teoretis)
  - [1.5.2 Manfaat Praktis](#152-manfaat-praktis)
- [1.6 Sistematika Penulisan](#16-sistematika-penulisan)
- [Daftar Pustaka](#daftar-pustaka)

---

## 1.1 Latar Belakang

Model bahasa besar (*large language model*/LLM) dalam beberapa tahun terakhir berubah dari objek penelitian menjadi komponen yang dipakai luas pada aplikasi tanya jawab, asisten percakapan, dan sistem pendukung keputusan. Kemampuan generatifnya yang tinggi, bagaimanapun, tidak menghilangkan dua kelemahan mendasar. Pertama, pengetahuan model bersifat parametrik dan membeku pada saat pelatihan, sehingga informasi yang terbit setelah tanggal tersebut tidak dikenali. Kedua, model cenderung menghasilkan pernyataan yang tampak meyakinkan namun tidak berdasar pada sumber mana pun, sebuah gejala yang secara umum disebut halusinasi (Ji et al., 2023). Pada domain yang menuntut ketepatan faktual, kedua sifat ini membuat keluaran LLM sulit dipertanggungjawabkan tanpa mekanisme tambahan yang mengikat jawaban pada sumber pengetahuan yang dapat ditelusuri.

*Retrieval-Augmented Generation* (RAG) merupakan salah satu jawaban paling banyak diadopsi atas persoalan tersebut. Alih-alih mengandalkan memori parametrik model, RAG mengambil sekumpulan potongan dokumen yang relevan dari basis pengetahuan eksternal, menyisipkannya ke dalam konteks prompt, lalu membiarkan LLM menyusun jawaban berdasarkan bukti yang disediakan (Lewis et al., 2020). Pendekatan ini terbukti menurunkan halusinasi dan memungkinkan pembaruan pengetahuan tanpa pelatihan ulang, sebagaimana dirangkum pada survei arsitektur, pelatihan, dan tantangan RAG kontemporer (Gao et al., 2024). Di Indonesia, penerapannya juga sudah merambah berbagai domain: layanan akademik kampus dengan strategi penolakan adaptif ketika bukti tidak memadai (Budiasto et al., 2026), serta tanya jawab putusan pengadilan tindak pidana perdagangan orang yang menuntut rujukan pasal secara presisi (Wicaksono et al., 2026).

Namun, arsitektur RAG yang paling lazim—pemotongan dokumen menjadi *chunk*, representasi vektor, lalu pencarian *top-k* berdasarkan kemiripan semantik—memiliki batas yang justru muncul paling tajam pada pertanyaan relasional. Karena setiap chunk diperlakukan sebagai unit pengetahuan yang berdiri sendiri, hubungan antarentitas yang sebenarnya terikat kuat terpotong menjadi fragmen yang terpisah. Akibatnya sistem kesulitan menjawab pertanyaan yang menuntut penelusuran berantai (*multi-hop*), misalnya "kartu apa yang memicu efek A, yang kemudian berinteraksi dengan mekanisme B", maupun pertanyaan agregatif yang memerlukan ringkasan atas sekumpulan entitas, bukan sekadar pengambilan satu potongan teks (Edge et al., 2024). Keterbatasan serupa juga muncul pada tataran representasi: metrik kemiripan semantik yang menjadi dasar pencarian vektor tidak selalu berperilaku konsisten ketika diterapkan pada representasi transformer yang berbeda (Pradana et al., 2026), sehingga relevansi yang dihasilkan tidak dapat dianggap setara dengan keterhubungan struktural antarentitas.

Pendekatan berbasis graf, yang dikenal sebagai *GraphRAG*, mengisi celah tersebut dengan mengubah korpus menjadi sebuah graf pengetahuan (*knowledge graph*/KG) yang eksplisit. Proses ini menuntut ekstraksi entitas dan relasi dari teks tidak terstruktur (Nugroho et al., 2025; Khouya et al., 2026), penyatuan entitas yang merujuk objek sama (*entity resolution*), penataan metadata pada basis data graf (Faradila & Maghfiroh, 2023), hingga pengelompokan komunitas untuk mendapatkan ringkasan pada tingkat global, umumnya melalui algoritma deteksi komunitas seperti Leiden yang menjamin komunitas yang terhubung dengan baik (Traag et al., 2019; Febtriko et al., 2026). Keunggulan struktural ini juga telah dimanfaatkan untuk verifikasi fakta lintas bahasa (Agustina et al., 2025). Sejumlah kajian kemudian menunjukkan bahwa kekuatan kedua pendekatan justru paling produktif bila digabungkan: pencarian informasi dan graf pengetahuan dipakai bersama pada asisten virtual domain hukum (Faisal et al., 2023), retrieval berbasis graf dikombinasikan dengan representasi multimodal (Hafizh & Wiharja, 2026), dan LLM diperkaya graf pengetahuan untuk penalaran yang lebih terarah (Alhamadi, 2026). Gagasan penyatuan LLM dengan graf pengetahuan ini sendiri telah dipetakan sebagai agenda riset yang mapan (Pan et al., 2024), dan pembangunan KG dari dokumen domain spesifik telah dicontohkan pada korpus hukum Indonesia (Muninggar & Krisnadhi, 2023).

Domain yang dipilih pada penelitian ini adalah *Legends of Runeterra* (LoR), permainan kartu digital yang pengetahuannya sangat padat relasi. Data resmi yang disediakan Riot Games melalui *Data Dragon* (Riot Games, n.d.; patch 7.11.0) memuat 2.512 kartu yang tersebar pada sembilan set, dengan 1.647 di antaranya berstatus *collectible*. Setiap kartu memiliki atribut terstruktur berupa biaya, attack, health, tipe, region, rarity, dan daftar keyword, disertai teks deskripsi bebas pada 2.329 kartu serta teks level-up pada 127 kartu. Sifat data ini menciptakan ketidakseimbangan yang khas: relasi yang eksplisit hanya tersedia untuk 1.053 kartu melalui medan `associatedCardRefs` (2.089 edge), sementara 699 kartu lain menyebut nama kartu lain di dalam teksnya (839 penyebutan) sehingga keterhubungan tersebut tersembunyi dalam bahasa alami dan tidak dapat ditelusuri secara langsung. Persoalan bertambah oleh ambiguitas entitas: dari 2.512 kode kartu hanya terdapat 2.233 nama unik, dan 193 nama muncul lebih dari sekali—sebut saja "Lucky Find" yang direpresentasikan oleh sepuluh kartu berbeda—akibat cetak ulang maupun penyesuaian antarversi. Sistem berbasis vektor yang menerima potongan teks kartu secara terpisah tidak memiliki cara alami untuk merekonstruksi rantai interaksi yang melintasi banyak kartu, sementara basis data relasional konvensional kesulitan merepresentasikan penelusuran bertingkat tanpa query yang rumit.

Berdasarkan kesenjangan tersebut, penelitian ini merancang dan membangun sistem tanya jawab **hybrid GraphRAG** untuk domain kartu LoR yang menggabungkan dua jalur pengambilan: pencarian semantik berbasis vektor dan penelusuran graf pengetahuan. Graf dibangun dari data semi-terstruktur Data Dragon melalui skema entitas dan relasi yang dirancang khusus, dilengkapi tahap *entity resolution* untuk menangani duplikasi nama dan versi kartu, serta deteksi komunitas untuk menangkap kelompok sinergi pada tingkat global. Hasil kedua jalur pengambilan kemudian digabungkan dan diperingkat ulang sebelum diserahkan kepada LLM sebagai konteks. Kinerja sistem dievaluasi secara kuantitatif terhadap RAG berbasis vektor murni menggunakan metrik *faithfulness*, *answer relevance*, dan *context relevance* (Es et al., 2024). Dengan demikian, penelitian ini tidak hanya menghasilkan artefak perangkat lunak, tetapi juga bukti empiris mengenai nilai tambah representasi graf pada domain yang kaya relasi implisit.

## 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah penelitian ini adalah sebagai berikut.

1. Bagaimana memodelkan data kartu *Legends of Runeterra* ke dalam skema graf pengetahuan—meliputi tipe entitas, tipe relasi, dan atribut—serta bagaimana melakukan ekstraksi relasi dan *entity resolution* dari data semi-terstruktur Data Dragon yang memuat teks bebas dan entitas bernama duplikat?
2. Bagaimana merancang mekanisme pengambilan hybrid yang menggabungkan pencarian semantik berbasis vektor dengan penelusuran graf, sehingga sistem mampu menjawab pertanyaan single-hop maupun multi-hop atas interaksi antarkartu?
3. Seberapa besar peningkatan kualitas jawaban sistem hybrid GraphRAG dibandingkan RAG berbasis vektor murni, ditinjau dari *faithfulness*, *answer relevance*, dan *context relevance*?

## 1.3 Tujuan

Tujuan yang ingin dicapai pada penelitian ini adalah sebagai berikut.

1. Merancang skema graf pengetahuan untuk domain kartu *Legends of Runeterra* dan mengimplementasikan pipeline ekstraksi relasi serta *entity resolution* dari dataset Data Dragon.
2. Merancang dan mengimplementasikan mekanisme pengambilan hybrid yang memadukan pencarian semantik berbasis vektor dengan penelusuran graf untuk menjawab pertanyaan single-hop dan multi-hop.
3. Mengevaluasi dan membandingkan kinerja sistem hybrid GraphRAG terhadap RAG berbasis vektor murni menggunakan metrik *faithfulness*, *answer relevance*, dan *context relevance*.

## 1.4 Batasan Masalah

Agar pembahasan terarah dan dapat dipertanggungjawabkan, penelitian ini dibatasi pada hal-hal berikut.

1. **Sumber data.** Penelitian hanya menggunakan dataset resmi *Legends of Runeterra Data Dragon* berbahasa Inggris (en-US) patch 7.11.0, yang mencakup set 1 sampai set 9 (2.512 kartu, 1.647 di antaranya *collectible*). Data diambil dari berkas JSON yang telah tersedia pada repositori proyek.
2. **Cakupan domain.** Pengetahuan yang dimodelkan terbatas pada isi kartu—atribut, teks deskripsi, teks level-up, flavor text, keyword, dan relasi antarkartu. Log pertandingan, statistik kemenangan, data meta, serta diskusi komunitas (forum, media sosial, atau wiki pihak ketiga) tidak digunakan.
3. **Batasan model bahasa.** LLM yang dipakai adalah model siap pakai (*off-the-shelf*), baik melalui API maupun model lokal. Penelitian ini tidak melakukan pelatihan ulang (*fine-tuning*) maupun *retrieval-specific training* terhadap model bahasa.
4. **Batasan arsitektur.** Graf pengetahuan disimpan pada basis data graf. Penelitian tidak membandingkan beberapa mesin basis data graf, dan tidak mengevaluasi alternatif selain pendekatan hybrid yang diusulkan.
5. **Batasan evaluasi.** Evaluasi dilakukan pada himpunan pertanyaan-jawaban yang dikurasi secara manual dan dibagi berdasarkan tingkat kesulitan (single-hop dan multi-hop), diukur dengan metrik berbasis RAG serta penilaian LLM sebagai juri. Evaluasi tidak melibatkan pengguna manusia dalam skala besar.
6. **Batasan pengetahuan implisit.** Pengetahuan implisit tingkat pemain ahli—misalnya sinergi yang hanya diketahui dari pengalaman bertanding dan tidak tertulis pada teks kartu—berada di luar cakupan sistem. Sistem hanya dapat menjawab berdasarkan pengetahuan yang secara eksplisit maupun implisit tertuang dalam data.
7. **Batasan infrastruktur.** Seluruh proses dibangun dan dijalankan pada satu mesin tanpa ketergantungan pada layanan berbayar, sehingga hasil dapat direproduksi dengan biaya minimal.

## 1.5 Manfaat

### 1.5.1 Manfaat Teoretis

Penelitian ini diharapkan memperkaya khazanah kajian GraphRAG pada domain yang belum banyak disentuh, yaitu permainan kartu digital. Kontribusi teoretisnya berupa skema graf pengetahuan yang menyesuaikan struktur data kartu—entitas, keyword, region, dan interaksi antarkartu—serta bukti empiris mengenai sejauh mana representasi graf menambah nilai dibandingkan representasi vektor murni pada pertanyaan relasional. Penelitian ini juga memperjelas peran *entity resolution* dan deteksi komunitas dalam pipeline GraphRAG untuk data yang memiliki banyak entitas bernama serupa, sehingga dapat menjadi rujukan bagi kajian sejenis pada domain lain.

### 1.5.2 Manfaat Praktis

Secara praktis, hasil penelitian ini dapat dimanfaatkan sebagai berikut.

1. **Bagi komunitas pemain.** Sistem tanya jawab yang dihasilkan dapat membantu pemain memahami interaksi antarkartu, termasuk rantai efek yang sulit ditelusuri secara manual dari teks kartu.
2. **Bagi pengembangan aplikasi.** Arsitektur hybrid yang dirancang dapat diadaptasi untuk domain lain yang memiliki data semi-terstruktur dan relasi implisit, seperti katalog produk, basis pengetahuan hukum, atau dokumentasi teknis.
3. **Bagi lingkungan akademik.** Pipeline yang dibangun bersifat reproduktif dan berjalan pada infrastruktur minimal, sehingga dapat dipakai sebagai bahan praktikum maupun titik awal penelitian lanjutan mengenai GraphRAG.

## 1.6 Sistematika Penulisan

Laporan ini disusun dalam lima bab dengan sistematika sebagai berikut.

- **BAB I PENDAHULUAN** memuat latar belakang, rumusan masalah, tujuan, batasan masalah, manfaat, dan sistematika penulisan.
- **BAB II TINJAUAN PUSTAKA** memuat landasan teori mengenai RAG, graf pengetahuan, GraphRAG, ekstraksi relasi, *entity resolution*, deteksi komunitas, serta penelitian terdahulu yang relevan.
- **BAB III METODOLOGI PENELITIAN** memuat rancangan penelitian, skema graf, pipeline ekstraksi dan *entity resolution*, arsitektur pengambilan hybrid, serta rancangan evaluasi.
- **BAB IV HASIL DAN PEMBAHASAN** memuat hasil implementasi, statistik graf yang terbentuk, hasil pengujian sistem, dan analisis perbandingan terhadap RAG berbasis vektor murni.
- **BAB V PENUTUP** memuat kesimpulan dari seluruh tahapan penelitian serta saran untuk pengembangan selanjutnya.

---

## Daftar Pustaka

Agustina, N., Kusrini, & Utami, E. (2025). DiG-MFV: Dual-integrated graph for multilingual fact verification. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 9*(4), 729–736. https://doi.org/10.29207/resti.v9i4.6695

Alhamadi, A. A. (2026). Knowledge graph-enhanced large language model for intelligent curriculum adaptation and learning outcome improvement. *JOIV: International Journal on Informatics Visualization, 10*(4), 1702. https://doi.org/10.62527/joiv.10.4.6017

Budiasto, J., Tallulembang, T. M., & Pare, S. (2026). Reliable Indonesian academic service chatbot using retrieval-augmented generation and adaptive refusal. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 10*(5), 1207–1214. https://doi.org/10.29207/resti.v10i5.8018

Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). *From local to global: A graph RAG approach to query-focused summarization*. arXiv. https://doi.org/10.48550/arXiv.2404.16130

Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented generation. Dalam *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations* (hlm. 150–158). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.eacl-demo.16

Faisal, D. R., Darari, F., Ghifari, M. I. A., Zamrud, M. Z., O'Vara, M. C., Tobing, B. C. L., & Lee, O. (2023). A hybrid virtual assistant for legal domain based on information retrieval and knowledge graphs. *Jurnal Ilmu Komputer dan Informasi, 16*(2), 125–140. https://doi.org/10.21609/jiki.v16i2.1152

Faradila, A., & Maghfiroh, L. R. (2023). Modelling metadata and data from censuses and surveys with graph databases. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 7*(5), 1088–1096. https://doi.org/10.29207/resti.v7i5.5273

Febtriko, A., Giatman, M., & Irfan, D. (2026). A novel framework for dynamic semantic network analysis with evolutionary community detection applied to LMS research. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 10*(2), 247–256. https://doi.org/10.29207/resti.v10i2.7250

Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2024). *Retrieval-augmented generation for large language models: A survey*. arXiv. https://doi.org/10.48550/arXiv.2312.10997

Hafizh, R. A., & Wiharja, K. R. S. (2026). DETR-CLIP-BLIP integrated framework for context-guided multimodal knowledge graph retrieval. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 10*(5), 1301–1312. https://doi.org/10.29207/resti.v10i5.7647

Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). Survey of hallucination in natural language generation. *ACM Computing Surveys, 55*(12), 1–38. https://doi.org/10.1145/3571730

Khouya, N., Retbi, A., & Bennani, S. (2026). GraphiBERT-ML: A knowledge-enhanced NER approach for cross-domain comparative analysis of machine learning literature. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 10*(2), 280–288. https://doi.org/10.29207/resti.v10i2.7160

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-augmented generation for knowledge-intensive NLP tasks*. arXiv. https://doi.org/10.48550/arXiv.2005.11401

Muninggar, N. S., & Krisnadhi, A. A. (2023). LexID: The metadata and semantic knowledge graph construction of Indonesian legal document. *Jurnal Ilmu Komputer dan Informasi, 16*(1), 15–46. https://doi.org/10.21609/jiki.v16i1.1096

Nugroho, R., Krisnadhi, A., & Saptawijaya, A. (2025). Large language model-based extraction of logic rules from technical standards for automatic compliance checking. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 9*(2), 343–356. https://doi.org/10.29207/resti.v9i2.6285

Pan, S., Luo, L., Wang, Y., Chen, C., Wang, J., & Wu, X. (2024). Unifying large language models and knowledge graphs: A roadmap. *IEEE Transactions on Knowledge and Data Engineering, 36*(7), 3580–3599. https://doi.org/10.1109/TKDE.2024.3352100

Pradana, M. G., Irzavika, N., & Maulana, N. (2026). Behavioral analysis of semantic similarity metrics under transformer-based representations. *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi), 10*(2), 332–340. https://doi.org/10.29207/resti.v10i2.7490

Riot Games. (n.d.). *Legends of Runeterra Data Dragon* [Data set]. Diakses dari https://developer.riotgames.com/docs/lor

Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: Guaranteeing well-connected communities. *Scientific Reports, 9*(1), 5233. https://doi.org/10.1038/s41598-019-41695-z

Wicaksono, G. W., Hidayah, N. P., Aditya, C. S. K., Anwar, M. H. F., Anhari, N. A., Dewa, A. F. P., Fatikasari, H., & Insani, M. A. P. (2026). Leveraging retrieval-augmented generation to support legal question answering: Evidence from Indonesian human trafficking court decisions. *JOIV: International Journal on Informatics Visualization, 10*(4), 1674. https://doi.org/10.62527/joiv.10.4.4760
