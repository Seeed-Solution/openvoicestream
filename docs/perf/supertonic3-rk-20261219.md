# Supertonic 3 RK multilingual acceptance

The tables and timing statistics were computed from `rk3576-final.jsonl` and `rk3588-final.jsonl`.
The image release record is in [deploy/IMAGE-TAGS.md](../../deploy/IMAGE-TAGS.md).
The client used the normalization function from the same image source for these
calls. The 2026-12-14 empty-directory TTS download and read-only ASR reuse are
recorded separately in the deployment evidence.

## 21-language A set

| Language | Original text | RK3576 re-ASR | RK3576 TTS ms | RK3576 ASR ms | RK3588 re-ASR | RK3588 TTS ms | RK3588 ASR ms |
|---|---|---|---:|---:|---|---:|---:|
| `en` | The book is on the shelf beside the lamp. | The book is on the shelf beside the lamp | 493.83 | 1836.04 | The book is on the shelf beside the lamp | 370.11 | 826.19 |
| `es` | El libro está en la estantería junto a la lámpara. | El libro está en la estantería junto a la lámpara | 431.24 | 3671.17 | El libro está en la estantería junto a la lámpara | 277.91 | 2341.53 |
| `ru` | Книга лежит на полке рядом с лампой. | Книга лежит на полке рядом с лампой | 422.05 | 3010.63 | Книга лежит на полке рядом с лампой | 329.56 | 1002.01 |
| `tr` | Kitap lambanın yanındaki rafta. | Kitap Lambanın yanındaki rafda | 413.25 | 1890.65 | Kitap lambanın yanındaki rafda | 278.74 | 749.12 |
| `de` | Das Buch liegt im Regal neben der Lampe. | Das Buch liegt im Regal neben der Lampe | 415.50 | 1923.18 | Das Buch liegt im Regal neben der Lampe | 268.86 | 739.68 |
| `id` | Buku itu ada di rak sebelah lampu. | Buku itu ada di rak sebelah lampu | 544.04 | 2029.53 | Buku itu ada di rak sebelah lampu | 367.11 | 750.26 |
| `it` | Il libro è sullo scaffale accanto alla lampada. | Il libro è sullo scaffale accanto alla lampada | 428.80 | 2636.11 | Il libro è sullo scaffale accanto alla lampada | 289.26 | 1051.31 |
| `sv` | Boken ligger på hyllan bredvid lampan. | Boken ligger på hylan bredvid lampan | 442.72 | 2204.35 | Boken ligger på hylan bredvid lampan | 286.87 | 1140.13 |
| `pl` | Książka leży na półce obok lampy. | Książka leży na półce obok lampy | 415.19 | 2999.74 | Książka leży na półce obok lampy | 294.90 | 894.32 |
| `pt` | O livro está na prateleira ao lado do candeeiro. | O livro está na prateleira ao lado do cadeiro | 405.83 | 2748.01 | O livro está na prateleira ao lado do candeeiro | 288.39 | 1133.16 |
| `cs` | Kniha je na polici vedle lampy. | Knihovny je na policey Vdla Lumpy | 459.51 | 2141.84 | Kniha je napolici vedle lampy | 285.27 | 788.37 |
| `el` | Το βιβλίο είναι στο ράφι δίπλα στη λάμπα. | Το βιβλίο είναι στρα φυδύπλαση λάμψα | 421.75 | 3573.40 | Το βιβλίο είναι στο ράφη δύπλαστη λάμψη | 286.51 | 1548.79 |
| `fr` | Le livre est sur l'étagère près de la lampe. | Le livre est sur l'étagère près de la lampe | 418.51 | 2191.80 | Le livre est sur l'étagère près de la lampe | 277.43 | 868.75 |
| `nl` | Het boek ligt op de plank naast de lamp. | Het boek ligt op de plank naast de lamp | 424.60 | 2732.54 | Het boek ligt op de plank naast de lamp | 285.19 | 814.16 |
| `fi` | Kirja on lampun vieressä hyllyllä. | Kriikonlampun viresä hyllylla | 430.54 | 2275.37 | Kirjan lampun viereessä hyllyllä | 286.84 | 814.91 |
| `ro` | Cartea este pe raft, lângă lampă. | Carta este perafțt, lungă lampa | 424.13 | 2214.53 | Carta este perafd, lunga lampa | 294.44 | 1087.12 |
| `hu` | A könyv a lámpa melletti polcon van. | A könyv a lámpa mellettipoltson van | 432.58 | 2261.11 | A könyv alámpa melett tipoltson van | 287.75 | 914.14 |
| `ja` | 本はランプの隣の棚にあります。 | 本はランプの隣の棚にあります | 430.61 | 2729.05 | 本はランプの隣の棚にあります | 278.92 | 853.30 |
| `ko` | 책은 스탠드 옆 선반에 있어요. | 최근 스팬드 였 선반에 있어요 | 415.71 | 3106.43 | 책은 스탠드 옆 선반에 있어요 | 287.51 | 906.46 |
| `ar` | الكتاب على الرف بجانب المصباح. | الكتاب على الرف بجانب المصابح | 430.00 | 2068.73 | الكتابة على الرف بجانب المصبح | 266.84 | 780.07 |
| `vi` | Cuốn sách ở trên kệ cạnh chiếc đèn. | Cuốn sách ở trên kệ cạnh chiếc đèn | 419.00 | 1912.46 | Cuốn sách ở trên kệ cạnh chiếc đèn | 289.89 | 735.20 |

A-set recognition matching removes NFKC differences, case, punctuation, and whitespace across all 21 languages.
A-set normalized matches including Japanese: RK3576 11 of 21, RK3588 14 of 21

Median timings across the 21 A rows
RK3576 TTS 424.60 ms, ASR 2261.11 ms
RK3588 TTS 286.87 ms, ASR 868.75 ms

## Six Japanese pairs

| Pair | Kanji input | Kana input | RK3576 re-ASR kanji | RK3576 re-ASR kana | RK3588 re-ASR kanji | RK3588 re-ASR kana |
|---|---|---|---|---|---|---|
| `ja0` | 受付で待ってください。 | うけつけで待ってください。 | 上手く着て待ってください | 受付で待ってください | うぐつけで待ってください | 受け付けて待ってください |
| `ja1` | 荷物を玄関に置いてください。 | にもつをげんかんに置いてください。 | 荷物を元缶に置いてください | 荷物を元缶に置いてください | 荷物を玄関に置いてください | 荷物を玄関に置いてください |
| `ja2` | 明日は雨が降ります。 | 明日はあめが降ります。 | 明日は雨が降ります | 明日は雨が降ります | 明日は雨が降ります | 明日は雨が降ります |
| `ja3` | 人気の店を教えてください。 | にんきのみせを教えてください。 | 人気の店を教えてください | 人気の店を教えてください | 人気の店を教えてください | 人気の店を教えてください |
| `ja4` | 上着を忘れないでください。 | うわぎを忘れないでください。 | 上手を忘れないでください | 上着を忘れないでください | 上場を忘れないでください | 上着を忘れないでください |
| `ja5` | 店は何時に開きますか。 | みせは何時に開きますか。 | 店は何時に開きますか | 店は何時に開きますか | 店は何時に開きますか | 店は何時に開きますか |

## Runtime boundary

All accepted rows returned HTTP 200 with 44100 Hz mono PCM16 and non-empty ASR output. The image digest is `sha256:b408d0f4797ad2211b612924d4d5648765b182ce2ec8b93d72f1e7357cd1ebed`. TTS used the shared RK image, the F1 voice, six denoising steps, and the 64 or 128 duration buckets.

The measurements were taken on 2026-12-19. Each board produced 33 rows. TTS and ASR timings are full HTTP request wall time rather than first-packet latency. The same-device Qwen3-ASR language hint was used for each request.

The measurements cover single-sentence HTTP TTS and ASR re-recognition only. They do not establish LLM or V2V behavior, native-speaker blind listening quality, or full Japanese disambiguation. Japanese dictionary conversion runs on the client before the request and the service keeps `TTS_SUPERTONIC_JA_KANA=0`.

The recommendation is based on the measured A set. `ja`, `ko`, `ar`, and `vi` remain conditional because their quality or reading behavior needs further review. `el`, `ro`, and `hu` show language-specific recognition or pronunciation deviations that should be tracked before treating them as native-quality output. RK3576 shows additional row-level deviations for `cs`, `fi`, and `ko`.

The 2026-12-14 image test downloaded TTS artifacts into an empty directory and reused ASR artifacts read-only. The 2026-12-19 unified image test used the same-device recognition path.
