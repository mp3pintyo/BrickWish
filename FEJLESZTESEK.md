# BrickWish: fejlesztési napló

Ez a dokumentum azt írja le, hogyan készült a BrickWish, mit mértünk közben, és hogyan kell használni. A projekt az eredeti
[BrickGPT](https://github.com/AvaLovelace1/BrickGPT) kutatási kódból (régi nevén LegoGPT) nőtt ki, és 2026-12-16-án vált
önállóvá. A régi modellek mérései azért maradtak benne, mert ezekből látszik, miért készül ma kép a kockák előtt.
Angol nyelvű bemutatás: [README.md](README.md).

Röviden:

- **Új út: szöveg → kép → 3D modell → kockák** (ez az ajánlott mód). A „macska” macska, a „fehér ház piros
  tetővel” ház. Minden a projekten belül fut, nem kell hozzá ComfyUI ([11. pont](#11-szöveg--kép--3d-modell--kockák)).
- **Windows alatt, WSL nélkül fut**, `uv`-vel kezelt környezetben, CUDA-s PyTorch-csal.
- **Nem kell Gurobi.** A fizikai stabilitáselemzést a nyílt forrású HiGHS LP-megoldó végzi
  (a SciPy része), ugyanazzal a modellel.
- **Gyorsabb generálás**: új dekódoló (kizáró mintavétel, KV-cache visszavágás, CUDA graph).
- **Saját, újabb alapmodellre tanított modell** egy tömörebb „téglanyelven” (egy token = egy tégla),
  **magyar promptokkal** is.
- **Webes felület** élő 3D nézettel.
- **Építési útmutató** minden generált modellhez: megépíthető sorrend, lépésenkénti alkatrészlista,
  nyomtatható / PDF-be menthető füzet, és lépésekre bontott LDraw-fájl LPub3D-hez, Stud.io-hoz.
- **Színes modell (v2)**, amely alapfogalmakat (fa, kutya, macska, ház…) is tanult az Objaverse-ből.
- **v3 nyelvi modell** (a korábbi, kockákat közvetlenül író út; továbbra is választható), amely a kétszínű leírásokat is követi („fehér ház piros tetővel”, „zöld fa barna törzzsel”).
- **Ferde elemek és hengerek** a kész modellen, ahol beférnek, a stabilitás megváltozása nélkül.
- **Valódi, forgó kerekek** a járműveken, szabványos elemekből, Technic nélkül ([14. pont](#14-valódi-kerekek-a-járműveken)).
- **Csak hivatalos LEGO-elemek**: kockák, lapok, ferde tetők, üveges ablakok, mind olyan színben, amelyben gyártották; a lista
  BrickLink-kívánságlistaként menthető ([15. pont](#15-csak-valódi-elemekből-lapok-tetők-ablakok-kívánságlista)).

## Eredmények

Mérés egy RTX 3090-en, üresjáratú GPU-n, 2026-12-14. Mindkét modell a **gyors dekódolóval** fut:
az eredeti BrickGPT-nek ez már maga is nagy gyorsulás az eredeti `generate()`-es kódhoz képest.
A saját modell: `qwen3-0.6b-enhu-v1/best` (Qwen3-0.6B, kompakt téglanyelv, angol + magyar feliratok,
forgatás/tükrözés bővítés, 1 epoch, ~2 óra 17 perc tanítás).

| Prompt-készlet | Modell | Idő (átlag / medián) | Stabil elsőre | CLIP ↑ | Érvényes és stabil |
|---|---|---|---|---|---|
| 15 új angol prompt | eredeti BrickGPT (Llama-1B) | 51,6 s / 9,7 s | 33% | 16,96 | 100% |
| | **saját (Qwen3-0.6B)** | **3,1 s / 0,9 s** | **73%** | **18,39** | 100% |
| 15 új magyar prompt | eredeti + gépi fordítás | 18,0 s / 9,3 s | 33% | 16,89 | 100% |
| | **saját, fordítás nélkül** | **11,5 s / 0,8 s** | **67%** | **18,87** | 100% |
| 30 teszt-felirat (StableText2Brick) | eredeti BrickGPT | 63,4 s / 9,3 s | 30% | 20,26 | 100% |
| | **saját** | **1,9 s / 0,9 s** | **77%** | **21,27** | 100% |

- Az „új” promptok nem szerepelnek a tanítóadatban. A magyarok az angolok fordításai, ezért a CLIP-pontjuk
  is az angol szöveghez mérve készült.
- **Stabil elsőre**: hány modell lett stabil fizikai visszagörgetés (újragenerálás) nélkül.
  A visszagörgetés miatt végül minden modell stabil, de ez a lassú rész.
- **CLIP**: 4 nézetből renderelt kép és a prompt hasonlósága (`openai/clip-vit-large-patch14`, ×100).
  A nagyobb érték jobb prompt-követést jelent.
- A tipikus (medián) generálás egy másodperc alatt van, ami nagyjából 10× gyorsabb. Az átlagot néhány
  hosszú, sok visszagörgetéses eset húzza fel: átlagban a gyorsulás angolul 17×, a teszt-feliratokon 33×.
  Magyarul csak 1,6×, mert egyetlen eset (a 462 téglás virágcserép, 29 újragenerálással) 146 másodpercig
  tartott. A többi 14 magyar prompt mind 9 s alatt elkészült.
- A tematikán kívüli tárgyak (világítótorony, sportautó, gőzmozdony) mindkét modellnek gyengébbek: a tanítóadat
  21 bútor- és járműkategóriából áll.

### v2: színek és alapfogalmak

`qwen3-0.6b-enhu-v2/best`: a v1-ről folytatott tanítás a StableText2Brick + 13 304 Objaverse-modell
színes adatán (78 422 felirat, angol + magyar), 1 epoch, 2487 lépés, RunPod RTX 4090-en 1 óra 54 perc.
A validációs veszteség 1,203-ról (500. lépés) 1,044-re csökkent, és a végén is még csökkent.

| Prompt-készlet | Modell | Idő (átlag / medián) | Téglák (átlag) | Stabil elsőre | CLIP ↑ |
|---|---|---|---|---|---|
| 18 alapfogalom, angol (`basic_en`) | v1 | 3,8 s / 1,0 s | 134 | 61% | 15,67 |
| | **v2** | 8,1 s / 2,6 s | 283 | **78%** | **18,06** |
| 18 alapfogalom, magyar (`basic_hu`) | v1 | 3,4 s / 1,4 s | 136 | 50% | 15,00 |
| | **v2** | 10,2 s / 2,7 s | 260 | **83%** | **18,72** |
| 15 új angol prompt | v1 | 3,1 s / 0,9 s | 136 | 73% | 18,39 |
| | v2 | 8,7 s / 3,7 s | 268 | 67% | 18,08 |
| 15 új magyar prompt | v1 | 11,5 s / 0,8 s | 125 | 67% | 18,87 |
| | v2 | 37,7 s / 4,9 s | 473 | 40% | 17,63 |
| 30 teszt-felirat (StableText2Brick) | v1 | 1,9 s / 0,9 s | 107 | 77% | 21,27 |
| | v2 | 1,9 s / 1,3 s | 92 | 73% | **21,71** |

**Színhűség** ([color_match.py](tools/color_match.py)): a színt kérő promptoknál hány kért szín jelenik
meg a modellen. A v1 nem ismer színeket (0%). A v2-nél angolul a kért színek 80%-a, magyarul 70%-a
megjelenik, és a téglák átlagosan 73%-a a kért színű. A fő szín jól működik (barna kutya, fekete macska,
sárga autó). A második szín viszont többnyire elmarad: „barna asztal sárga lábakkal” → csak barna,
„fehér ház piros tetővel” → fehér-drapp tömb.

Értékelés: az alapfogalmakon jelentősen javult (CLIP +2,4 / +3,7 pont, több elsőre stabil modell), a
StableText2Brick-teszt sem romlott. Ennek ára, hogy a v2 nagyobb, tömörebb modelleket épít, és az új
magyar promptokon lassabb és gyengébb lett. Az állatok formája még bizonytalan (például a ló függőleges
oszlop lett). Az adat iránya rendben van (az autóknál 0%, a lovaknál 28% a hosszánál magasabb modell),
tehát a modellnek kevés a kategóriánkénti kb. 60 példa és az 1 epoch. A következő lépés javaslata lent, az
„Ismert korlátok” alatt van.

### v3: többszínű leírások

`qwen3-0.6b-enhu-v3/last` (a nyelvi modellek közül az ajánlott): a v2-ről folytatott tanítás 2 epochon,
5694 lépés, RunPod RTX 4090-en 4 óra 23 perc (kb. 4 $). Az adat változásai:

- **Rész-színes feliratok**: a fáknál a törzs színe, a házaknál és tornyoknál a tető színe, a bútoroknál
  a láb színe, a kétszínű tárgyaknál a „felül/alul” forma. Minden megfogalmazás bekerült angolul és magyarul
  ([make_objaverse_captions.py](tools/make_objaverse_captions.py)).
- **Átszínezett másolatok** ([recolor_objaverse.py](tools/recolor_objaverse.py)): a kétszínű Objaverse-modellek
  felső és alsó színét 3 másik színpárra cseréli (5145 új minta). Így a modell nem csak „zöld fa barna törzzsel”
  példát lát. A validációs halmaz az eredeti uid szerint van kiválasztva, ezért egy tárgy másolata sem kerül át
  a tanítóadatba.
- Két új prompt-készlet: [colors2_en.txt](tools/prompts/colors2_en.txt) és [colors2_hu.txt](tools/prompts/colors2_hu.txt),
  12-12 kétszínű prompt (például „Piros ház fehér tetővel.”).

A validációs veszteség a 2000. lépésnél volt a legkisebb (1,086, ez a `best`), a második epochban 1,169-re nőtt.
Ez túltanulásra utal, de a tényleges mérésekben a végső `last` állapot lett a jobb. A `best` többször nem állt le,
és 11 esetben elérte a 2000 kockás felső korlátot (a `last` 2-szer, a v2 4-szer).

A mérés két lépésben készült: a `v3 last` a nyers modell, a **v3 végleges** ugyanez a modell az automatikus
szöveghűséggel (10. pont) és az elszaladás elleni lezárással. A webes felület ezt használja.

| Prompt-készlet | Stabil elsőre (v2 / v3 last / **v3 végleges**) | CLIP (v2 / v3 last / **v3 végleges**) | Medián idő (v2 / v3 last / **v3 végleges**) | Legnagyobb modell (v2 / v3 last / **v3 végleges**) |
|---|---|---|---|---|
| 18 alapfogalom, angol | 78% / 33% / **39%** | 18,06 / 18,46 / **18,42** | 2,6 / 16,3 / **8,1 s** | 1108 / 2000 / **838** |
| 18 alapfogalom, magyar | 83% / 50% / **28%** | 18,72 / 19,94 / **20,12** | 2,7 / 8,6 / **8,7 s** | 2000 / 971 / **808** |
| 15 új angol prompt | 67% / 80% / **80%** | 18,08 / 19,49 / **19,79** | 3,7 / 4,4 / **1,9 s** | 685 / 1043 / **869** |
| 15 új magyar prompt | 40% / 80% / **73%** | 17,63 / 18,57 / **18,78** | 4,9 / 4,5 / **3,2 s** | 2000 / 825 / **751** |
| 30 teszt-felirat | 73% / 80% / **80%** | 21,71 / 21,42 / **21,42** | 1,3 / 1,2 / **1,5 s** | 321 / 232 / **232** |
| 12 kétszínű, angol | 42% / 75% / **75%** | – | 12,7 / 6,8 / **4,9 s** | 2000 / 2000 / **853** |
| 12 kétszínű, magyar | 83% / 75% / **67%** | – | 2,1 / 4,3 / **5,0 s** | 2000 / 2000 / **838** |

Minden modell végül stabil (100%). Az idők egy részét más folyamatokkal párhuzamosan mértük, ezért tájékoztató
jellegűek.

**Színhűség** (kért színek megjelenése / a rész-szín jó helyen: a tető felül, a törzs vagy a láb alul):

| Prompt-készlet | v2 | v3 best | **v3 last és végleges** (megegyezik) |
|---|---|---|---|
| alapfogalmak, angol | 80% / 0% | 100% / 67% | **100% / 67%** |
| alapfogalmak, magyar | 70% / 0% | 80% / 50% | **90% / 50%** |
| kétszínű, angol | 65% / 62% | 87% / **92%** | **96%** / 77% |
| kétszínű, magyar | 70% / 30% | 87% / **80%** | 87% / 40% |

Értékelés:

- A v3 végleges a CLIP-pontban öt készletből négyen jobb a v2-nél, a teszt-feliratokon csak kicsit gyengébb.
- Az új (tanítóadatban nem szereplő) promptokon elsőre sokkal gyakrabban stabil.
- A kért színek szinte mindig megjelennek. A második szín már nem marad el: a fehér háznak piros a teteje,
  a fának barna a törzse és zöld a lombja.
- A fenyő és a ló formája is felismerhetőbb lett.
- Gyengébb lett viszont az alapfogalmakon elsőre stabil modellek aránya: angolul 39%, a v2-nél 78%.
  Ilyenkor a fizikai visszagörgetés javít, ezért minden modell végül stabil, de lassabban készül el.
  Az ok: a szöveghűséggel készült alakok karcsúbbak (lábak, fatörzs), a nyers v3 pedig nagy, tömör modelleket
  épített. A lezárás óta egyik modell sem lépte túl a 900 kockát (a nyers v3 többször elérte a 2000-et).
- A magyar rész-színek gyengébbek, mint az angolok (40% az angol 77%-kal szemben).
- A `best` állapot a rész-színekben pontosabb (92% / 80%), de gyakrabban fut túl, és magyarul gyengébb
  a CLIP-pontja. Ezért a `last` az alapértelmezés. A futás mappájában lévő `RECOMMENDED` fájl jelöli ki, melyik
  állapotot ajánlja fel elsőként a webes felület.
- Óvatosan kell kezelni az eredményt: a kétszínű promptok ugyanazokat a mintákat követik, mint a tanító
  feliratok („X Y tetővel”), és a készletek kicsik (12–18 prompt), ezért egy-egy eset 6–8 százalékpontot mozgat.

## Telepítés (Windows)

Kell hozzá: NVIDIA GPU friss driverrel, [uv](https://docs.astral.sh/uv/getting-started/installation/), git.

```powershell
git clone https://github.com/mp3pintyo/BrickWish.git; cd BrickWish
uv sync                                  # Python 3.11 + CUDA 13-as PyTorch + minden függőség
uv sync --extra training                 # ha tanítani is szeretnél
```

A `uv sync` a `pyproject.toml` alapján a PyTorch CUDA-s buildjét telepíti
(`[tool.uv.sources]`, cu130 index). A projektet Python 3.11-gyel teszteltük.

Az eredeti modellhez (`AvaLovelace/BrickGPT`) a Hugging Face-en hozzáférést kell kérni a
`meta-llama/Llama-3.2-1B-Instruct` modellhez, és be kell állítani a `HF_TOKEN` környezeti változót.
A saját, Qwen3-alapú modellhez ez nem kell.

## Használat

### Webes felület

```powershell
uv run brickwish                         # http://127.0.0.1:7860
uv run brickwish --model models/qwen3-0.6b-enhu-v3/last
```

Alapértelmezés a **Kép → 3D modell → kocka** mód. A kérés bármilyen nyelvű lehet. Az oldal mutatja, hol tart a
folyamat, és azt a képet is, amelyből a modell készül. A „Beállítások” alatt a méret (8–20 bütyök) és a véletlenmag
állítható: más mag más képet ad. Az első indulás kb. 27 GB modellfájlt tölt le a Hugging Face-ről.

**Memória.** A képes mód hálói a saját lépésük végén azonnal lekerülnek a videokártyáról, hiba után is. Ami két kérés
között bent marad (nyelvi modell, magyar–angol szótár, fizikai folyamatok), azt a szerver 10 perc tétlenség után
üríti, munka közben soha. Más idő: `--idle-minutes 30`, kikapcsolás: `--idle-minutes 0`. A következő kérés magától
újratölti, ami kell. Mérés a v3 nyelvi modellel: 1,4–1,6 GB videomemória és a 6 segédfolyamat (0,5 GB RAM) szabadult
fel. A szerver maga kb. 3 GB RAM-ot tart meg (PyTorch, CUDA), ez csak a leállításakor szabadul fel.

A „Beállítások → Építési mód” alatt a nyelvi modellek is választhatók. A lista a `BRICKWISH_MODELS_DIR` mappában
(alapértelmezés: a projekt `models` mappája) talált modelleket és az eredeti `AvaLovelace/BrickGPT`-t mutatja. A saját
modellek súlyait nem tettük közzé; a tanításhoz szükséges kód a `tools/` mappában van.

- A prompt lehet magyar is. Ha a választott modellt nem tanították magyarul, a szerver a promptot
  helyben lefordítja angolra (`Helsinki-NLP/opus-mt-hu-en`), és a fordítást meg is mutatja.
- A téglák generálás közben, egyenként jelennek meg. Visszagörgetéskor (instabil tégla) az utolsó
  stabil állapotig törlődnek.
- **Szöveghűség** (alapból automatikus): mennyire kövesse a modell a leírást. Rövid leírásnál (1–3 szó) 1,5,
  hosszabbnál 0. Kikapcsolva rövid szóra gyakran általános tömböt vagy tornyot épít, nagyobb értéknél jellegzetesebb,
  de lassabban stabilizálódó alakot (lásd a 10. pontot). A csúszka felülírja az automatikát. **Változatok**: ennyi modellt épít, és a leírásra legjellemzőbbet tartja meg.
- A nézet alján lépésenként végig lehet menni az építésen; mindig az új elemek látszanak élénk színnel,
  mellettük az ahhoz a lépéshez kellő alkatrészek.
- **Terhelés**: a fizikai elemzés szerinti igénybevétel színskálán.
- **Építési útmutató**: nyomtatható füzet (borító a kész modellel és a teljes alkatrészlistával, utána
  6 vagy 2 lépés oldalanként). A böngésző nyomtatási ablakában „Mentés PDF-ként” választható.
- **Nyelv**: a felület és az útmutató magyar vagy angol. Alapból a böngésző nyelvét követi, az oldal tetején és az útmutatóban
  az EN / HU gombbal váltható; a betöltött modell közben megmarad. Egy hivatkozásban `?lang=en` is megadható.
- Exportálás: LDraw (`.ldr`, lépésekre bontva), BrickLink-kívánságlista (`.xml`), szöveg (`.txt`), kép (`.png`).

### Parancssor

```powershell
uv run brickwish-build "fehér ház piros tetővel" --out haz                # kép, kivágás, haz.json
uv run python -m brickwish.mesh_to_bricks modell.glb --out modell.json           # bármilyen 3D modellből kockák
```

A nyelvi modellek beállításai a `BrickLMConfig` mezői ([brick_lm.py](src/brickwish/models/brick_lm.py)):

| mező | jelentés |
|---|---|
| `stability_check`: `physics` / `connectivity` | fizikai elemzés (alapértelmezés) vagy egyszerű összefüggőség-vizsgálat |
| `physics_solver`: `highs` / `gurobi` | HiGHS (alapértelmezés) vagy Gurobi, ha van licenc |
| `decoder`: `fast` / `legacy` | új gyors dekódoló (alapértelmezés) vagy az eredeti |
| `guidance` | szöveghűség (classifier-free guidance), saját modelleknél; alapból automatikus (rövid leírásnál 1,5, hosszabbnál 0), 0 = kikapcsolva |
| `guidance_decay = 0.5` | ennyiszeresére csökken a guidance minden fizikai visszagörgetés után |
| `num_candidates = 1` | ennyi változatot épít, és a felirathoz legjellemzőbbet tartja meg |

## Mi változott és miért

### 1. Gurobi helyett HiGHS

A Gurobihoz magánszemélyként nem lehet licencet szerezni, a csomagba épített korlátozott licenc pedig
már két téglánál is elutasítja a modellt. A stabilitáselemzés eredetileg kvadratikus kényszereket
(`n·f = 0`) és abszolútértéket használt; ezeket átfogalmaztuk tiszta lineáris programmá:

- az `|x|` helyett `e⁺ − e⁻`, a `max` helyett segédváltozó (`m ≥ f`);
- a komplementaritási feltétel az optimumban magától teljesül a `β·Σf` költségtag miatt
  (minden példányon ellenőrizve: `max min(F, N) = 0`);
- az erők mN-ban skálázva, hogy a megoldó numerikusan stabil legyen.

Kód: [highs_stability.py](src/brickwish/stability_analysis/highs_stability.py). Ellenőrzés:

- a StableText2Brick teszthalmaz 200 szerkezete mind stabil (a referencia szerint is az);
  a pontszámok eltérésének mediánja 3·10⁻⁵;
- 150 szándékosan elrontott szerkezetből 36 instabil, és egyetlen szétesőt sem minősít stabilnak;
- az eredeti dekódolóval a README példáját (asztal) téglára pontosan reprodukálja:
  59 tégla, 98 elutasítás, 4 újragenerálás;
- átlagosan 123 ms szerkezetenként.

### 2. Gyors dekódoló

Az eredeti dekódoló téglánként több `generate()` hívást indít, és egy rossz tégla után újrakezdi.
Az új ([fast_decoding.py](src/brickwish/models/fast_decoding.py)):

- saját előre-léptető ciklus, a tokenizálótól független nyelvtan-trie-vel: csak formailag helyes
  téglát tud kiírni;
- **pontos kizáró mintavétel**: ha egy tégla ütközne vagy kilógna, csak azt az egy téglát vetjük el,
  és a KV-cache-t visszavágjuk; sok elutasítás után teljes megvalósíthatósági maszkra vált;
- a lehetséges helyeket rétegenként összegzett terület-táblával (summed-area table) számolja;
- CUDA graph hosszsávos statikus cache-sel (512…8192), a logitokat csak a megengedett tokenekre számolja;
- visszagörgetés után az az első tégla, amelyik instabillá tette a szerkezetet, tiltva van.

Az eredeti modellel téglánként kb. 1,0 s helyett kb. 0,16 s.

### 3. Kompakt téglanyelv, saját modell

Az eredeti formátumban egy tégla (`2x4 (3,5,0)`) kb. 10 token. Az új formátumban egy tégla egyetlen
token: `<b2x4_3_5>`, a rétegváltás pedig `<up>` (összesen 4538 új token,
[compact.py](src/brickwish/models/compact.py)). Előnyei:

- tízszer kevesebb előre-lépés téglánként;
- a dekódoló minden lépésben pontosan az aktuális rétegen érvényes téglák közül mintavételez,
  így ütközés és kilógás nem fordulhat elő;
- az új tokenek beágyazása a szöveges alak tokenjeinek átlagából indul, így a tanítás gyorsan beindul.

Alapmodell: **Qwen3-0.6B** (2025, Apache-2.0, többnyelvű). Az eredeti Llama-3.2-1B-hez nincs újabb kis
Llama. A Qwen3.5 sorozat transformers 5-öt igényel, a Gemma/LFM/Granite/Phi kisebb-nagyobb
licenc- vagy méretgondot hoz. A tanítás teljes finomhangolás egy RTX 3090-en
([train_compact.py](tools/train_compact.py)). A veszteséget csak a téglatokenekre, az `<up>`-ra és a
válasz végére számoljuk.

### 4. Magyar nyelv

A tanítóhalmaz 42 604 szerkezetéhez szerkezetenként két magyar feliratot gépi fordítással
(`Helsinki-NLP/opus-mt-en-hu`) készítettünk ([translate_captions.py](tools/translate_captions.py),
eredmény: `data/captions_hu_train.jsonl`). A magyarul is tanított modell közvetlenül érti a magyar
promptot; a többi modellnél a webes felület fordít.

### 5. Webes felület

FastAPI + Server-Sent Events + three.js (WebGL), helyben kiszolgált függőségekkel
([webui/](src/brickwish/webui/)).

### 6. Építési útmutató

A szigorúan rétegenkénti építés nem mindig kivitelezhető: a halmazban a téglák kb. 7–9%-át nem alulról
tartja semmi, hanem a fölötte lévő tégla, így ezeket csak alulról lehet felpattintani, miután az a
tégla már a helyén van. Az útmutató-tervező ([instructions.py](src/brickwish/instructions.py)):

- mindig a legalsó olyan téglát teszi le, amelyik már kapcsolódik a megépült részhez (alulról vagy
  felülről); a lógó téglák a tartójuk után jönnek, „alulról pattintsd fel” jelzéssel;
- a szomszédos, azonos sorba eső téglákat legfeljebb 6 elemes, kiegyensúlyozott lépésekbe csoportosítja;
- minden lépés utáni részállapotot ellenőrzi a fizikai modellel; ahol az épülő modell átmenetileg nem áll
  meg magától, ott „tartsd meg” figyelmeztetés jelenik meg (40 tesztszerkezeten a lépések 2%-a);
- ez az ellenőrzés nagy modellnél sokáig tart (568 tégla, 114 lépés: 16 s), ezért külön folyamatokban fut, és a
  felületen az útmutató azonnal megjelenik, a „tartsd meg” jelzések pedig utólag kerülnek rá;
- a nyomtatott oldalakon minden lépés képe a már megépült részre van keretezve; ha az új elemek a szokásos
  nézetből takarásban vannak, a program megméri, melyik nézőszögből látszanak a legjobban (pl. alulnézet).

Az LPub3D-t (C++/Qt asztali program, GPLv3) nem építettük be: magától nem bontja lépésekre a modellt,
pedig itt éppen ez a feladat, a kódja pedig GPL-licence miatt a MIT-licencű projektbe nem keverhető.
A lépésekre bontott `.ldr` fájl viszont közvetlenül megnyitható benne, ha valaki ott szeretné tovább
szépíteni az útmutatót.

### 7. Alapfogalmak és színek (Objaverse)

A StableText2Brick csak 21 ShapeNet-kategóriát tartalmaz (bútorok, járművek, hangszerek, edények), és
színeket egyáltalán nem. Ezért egy „fa”, „kutya”, „macska” promptra a v1 modell bútorszerű tömböt épített.
A v2 modell ezért kiegészítő tanítóadatot kapott:

- **Objaverse-LVIS modellek** ([build_objaverse_bricks.py](tools/build_objaverse_bricks.py),
  [objaverse_categories.py](tools/objaverse_categories.py)): kb. 200 LVIS-kategória (állatok, növények,
  járművek, épületek, háztartási tárgyak). Ehhez jönnek a Cap3D-feliratokból kulcsszóval keresett
  kategóriák is (fa, pálmafa, fenyő, ház, kastély, világítótorony, kaktusz, rakéta, robot, dinoszaurusz…).
  Csak a származékos és kereskedelmi felhasználást is engedő licencek kerültek be (CC BY, CC BY-SA, CC0).
  A szerző, a licenc és a forrás minden objektumnál megmarad. A
  [make_attribution.py](tools/make_attribution.py) ebből írja a forrásmegjelölési listát
  (`OBJAVERSE_ATTRIBUTION.csv`, a modell mellé kell tenni).
- **Mesh → tégla** ([mesh_to_bricks.py](src/brickwish/mesh_to_bricks.py)):
  - voxelizálás 18 egységre a leghosszabb oldal mentén, belül kitöltve;
  - a színek a glTF textúrákból, a vertex- és az anyagszínekből jönnek, a lineáris színeket sRGB-re
    alakítja, és L\*a\*b\* térben a legközelebbi LEGO-színhez illeszti (19 színű paletta, LDraw-kódokkal,
    [colors.py](src/brickwish/data/colors.py));
  - rétegenként, színenként mohó téglaelrendezés, váltakozó irányokkal és illesztésáthidalással;
  - csak a talajhoz kapcsolódó rész marad meg, végül HiGHS-stabilitásellenőrzés.
- **Feliratok** ([make_objaverse_captions.py](tools/make_objaverse_captions.py)):
  - név angolul és magyarul;
  - a domináns szín, vagy a felső és alsó harmad színe, lábas bútornál például „Barna asztal sárga
    lábakkal.”;
  - a Cap3D-felirat és annak magyar fordítása.
- **Színtokenek a modellben:** minden tégla után egy `<c_…>` token. A színezetlen StableText2Brick-adatnál
  ez `<c_none>`. Ha a prompt színt említ (angolul vagy magyarul), a dekódoló letiltja a `<c_none>` tokent.
  A webes felület a modell színeivel rajzol, az alkatrészlistát színenként bontja, és az `.ldr` export is
  színes.

Az adatépítés processzorigényes, ezért Google Cloud Spot VM-en fut. A helyi gép kétszer is leállt nagy
CPU-terhelés alatt. A futtatás menete ([gcp_build.py](tools/gcp_build.py)):

1. a Cloud Billing Catalog Spot-árai és a családonkénti sebesség alapján kiválasztja a legjobb ár/érték
   gépet, a projekt kvótáin belül;
2. csak olyan zónát próbál, ahol a géptípus létezik, és előbb minden régióban a legnagyobb méretet;
3. az eredményt menet közben letölti, a VM legkésőbb 2 óra után magától törlődik.

A Hugging Face névtelen korlátja 3000 kérés 5 percenként, ezért a letöltés fájlonként egyetlen GET, közös
korlátozóval (8 kérés másodpercenként).

### 8. Bemutató oldal (showcase/)

Interaktív, magyar nyelvű WebGL2-oldal a fejlesztésről. Az első képernyőn a valódi Objaverse-modellek
téglánként épülnek fel egy forgó alaplapon, mögöttük a
[cloud-lab](https://github.com/lovisdotio/cloud-lab) volumetrikus felhőmotorja fut, külön canvasban, és
háttérként kerül a jelenet mögé. A saját renderelő tudása:
- instancolt téglák és bütykök;
- PCF-árnyéktérkép;
- síktükrözés;
- 4× MSAA HDR;
- bloom.

A fény-presetek a cloud-lab könyvtárából jönnek.

- Forrás: [src.html](showcase/src.html), [engine3d.js](showcase/engine3d.js) és
  [models.json](showcase/models.json). Az adatokat a [build_showcase.py](tools/build_showcase.py) ágyazza be, a kimenet az `index.html`.
- A cloud-lab motor a `showcase/engine/` mappában van, két eltéréssel. A shaderek `.txt` kiterjesztést
  kaptak, a `cells.dat` zajtextúra pedig a böngészőben készül Web Workerben ([cells.mjs](showcase/engine/cells.mjs)).
  Az eredmény bájtra azonos az eredetivel.
- Helyi kipróbálás: `python -m http.server` a `showcase/` mappában. Az ES-modulok és a worker miatt kell
  HTTP-szerver.

### 9. Ferde elemek és hengerek (részletezés)

> A képes módban ezt a [15. pont](#15-csak-valódi-elemekből-lapok-tetők-ablakok-kívánságlista) váltotta le, ott a tető egészben, ferde
> elemekből épül. Az alábbi csere már csak a nyelvi modellek építményein fut, és csak teljes peremen: magányos ferde elem nem marad.

A modell csak téglalap alapú kockákat generál. A kész, stabil modellen a
[detailing.py](src/brickwish/detailing.py) egyes elemeket azonos alapterületű és magasságú LEGO-elemre cserél:

| Elem | LDraw | Mikor |
|---|---|---|
| 1×1 henger | 3062b | szabadon álló, 1×1-es elemekből álló oszlopban (láb, fatörzs, oszlop) |
| 45°-os ferde elem 2×1 / 2×2 / 2×4 | 3040b / 3039 / 3037 | lépcsős peremen: az alsó során és előtte nincs semmi, a felső során van elem |
| fordított ferde 2×1 / 2×2 | 3665 / 3660 | ugyanez alulról: a levágott sor alatt és előtt üres, a teljes sor alatt van elem |

A csere a stabilitást nem változtatja meg. A henger ugyanúgy kapcsolódik, mint az 1×1-es kocka. A ferde
elemről csak olyan bütyök (vagy alsó csatlakozás) tűnik el, amelyhez semmi nem kapcsolódott. A mintamodelleken
az elemek 4–5%-a cserélődik; a webes felületen a „Ferde és kerek elemek” gombbal ki-be kapcsolható. A 3D nézet,
az alkatrészlista, az építési útmutató és az `.ldr` export is az új elemeket mutatja. Az alkatrészek irányát
a hivatalos LDraw-fájlokból ellenőriztük, a szövegformátum (`.txt`) a modell eredeti kimenete marad.

Ha a tetőt végig 1 stud széles sorok alkotják, oda nem fér 45°-os elem (ahhoz 2 mély perem kell). Ilyenkor a
modell sima kockás marad. A teljes megoldás egy későbbi modell, amely maga generál ferde elemeket (új tokenek,
ferde felületeket felismerő adatépítés, bütyökmaszkos stabilitásmodell).

### 10. Szöveghűség (classifier-free guidance)

A v3 rövid promptokra („cat”, „dog”, „macska”) gyakran magas tömböt vagy tornyot épített. A tanítóadatban
a magasság és a hossz aránya mediánban macskánál 0,83, kutyánál 0,89, autónál 0,44. A v3 kimenetén guidance
nélkül macskánál 2,0, kutyánál 1,4, lónál 1,7 volt, 24 mintából 11 torony lett. Az ok: a modell eloszlásában
erős az a „bármire jó” alak, amelyet a felirattól függetlenül is épít (a StableText2Brick-adatban sok a magas
tárgy: torony, palack, váza). Rövid promptnál ez elnyomja a tárgyra jellemző alakot.

A javítás a kompakt dekódolóban ([fast_decoding.py](src/brickwish/models/fast_decoding.py)) a
*classifier-free guidance*: minden lépésben a modell kétszer fut, a felirattal és üres felirattal, és a választás a
`l_felirat + g · (l_felirat − l_üres)` logitokból történik. Ez a felirattól független, általános alakok felől a
feliratra jellemző alak felé tolja a kockákat. Az üres feliratos ág saját CUDA-gráfos gyorsítótárat kap.

- Alapértelmezett erősség: `g = 1,5`. Minden fizikai visszagörgetés után feleződik (`guidance_decay = 0,5`),
  mert az alakot az első menet adja meg, az újraépítésnél pedig a stabilitás a fontosabb. A feleződés a magyar
  alapfogalmakon az átlagidőt 121 s-ról 72 s-ra csökkentette, az alak minősége nem romlott.
- Mérés 24 rövid prompton (cat, dog, car, horse, kutya, autó, 4-4 minta):

  | | macska | kutya | autó | ló | Torony (>1,2) | CLIP | Idő (átlag / medián) |
  |---|---|---|---|---|---|---|---|
  | guidance nélkül | 2,0 | 1,4 | 0,4 | 1,7 | 11/24 | 16,22 | 10 s / 3 s |
  | **g = 1,5, feleződéssel** | **0,8** | **1,2** | 0,4 | **1,2** | **6/24** | **17,94** | 16 s / 11 s |
  | tanítóadat | 0,83 | 0,89 | 0,44 | 0,89 | | | |

  (a számok a magasság és a hosszabbik vízszintes méret aránya, medián)
- Ára: a guidance-szel készült alakok karcsúbbak (lábak, fatörzs), ezért elsőre ritkábban stabilak, és több
  visszagörgetés kell. A generálás lassabb, és a nehéz esetek (tornyos kastély) percekig is tarthatnak.
- **Automatikus (alapértelmezés)**: 1–3 szavas leírásnál 1,5, hosszabbnál ki van kapcsolva. A hosszabb leírás
  maga is meghatározza az alakot: ott a guidance a CLIP-pontot csak 0,4-del emelte (71 promptból 38-nál javított),
  az elsőre stabil modellek aránya viszont 73%-ról 31%-ra esett, és a medián idő 3 s-ról 9 s-ra nőtt. A rövid
  promptoknál a CLIP 0,3–0,9-del javult.
- A webes felületen a „Szöveghűség” csúszka felülírja az automatikát, kódból a `guidance` mező (0 = kikapcsolva).
  A régi modellekkel (v1, v2) is működik; az eredeti BrickGPT-nél nincs hatása.

**Elszaladás elleni lezárás.** A modell néha nem zárja le az építést, és tömör tömböt épít a 2000 kockás korlátig;
ekkora modell egyetlen fizikai ellenőrzése 35 s. 600 kocka fölött ezért az építés végét jelző token logitja minden
további kockánál 0,05-tel nő (`CompactBrickDecoder.end_bias_start`, `end_bias_rate`). A 600 kockánál kisebb
modelleket ez nem érinti (a tanítóadat 99%-a 1000 kocka alatti). Az „A tall lighthouse on a rock” prompt 249 s és
1404 kocka helyett 60 s alatt, 802 kockával lett kész, stabilan.

**Több változat, a legjellemzőbb marad.** Opcionálisan (`num_candidates`, a felületen „Változatok”) több modellt
épít, és azt tartja meg, amelyiknek a felirattal a legnagyobb a pontonkénti kölcsönös információja
(`log p(kockák | felirat) − log p(kockák | üres)`, tokenenként). Guidance nélkül, 4 változatból választva a CLIP-pont
átlagosan 1,2-vel nőtt. Mivel minden változat külön idő, alapértelmezésben ki van kapcsolva (1 változat).

### 11. Szöveg → kép → 3D modell → kockák

**Miért.** A v3 nyelvi modell a kért tárgyat sokszor nem találta el: a „brown color house” 8 mintájából 1–2 emlékeztetett
házra, a „small red cat” 7 mintájából egy sem volt felismerhető. Az ok nem a stabilitás, hanem a kevés példa
(61 macska, 92 ház) és a túltanulás. Macskát rajzolni viszont a képmodellek tudnak, ezért a kockák alakja most egy
képből készült 3D modellből jön, nem egy 0,6 milliárd paraméteres nyelvi modell fejéből.

A döntésben két cikk is segített: a [BrickAnything](https://github.com/xjtunzy/BrickAnything)
([cikk](https://arxiv.org/abs/2605.26182)) és a [STABLE](https://github.com/miniHuiHui/STABLE)
([cikk](https://arxiv.org/abs/2605.06947)) is kész 3D alakból indul, nem szövegből. A kódjukat, a modelljüket és az
adatukat nem használjuk: náluk tanított modell rakja le a kockákat, nálunk egy szabályokra épülő algoritmus.

| Lépés | Kód | Modell | Licenc |
|---|---|---|---|
| 1. A kérés angolra fordítása és a tárgy leírása | [caption.py](src/brickwish/text3d/caption.py) | Qwen3.5-9B, 4 bites (7,6 GB) | Apache-2.0 |
| 2. Kép, 512×512 | [moss_image.py](src/brickwish/text3d/moss_image.py) | MOSS-Image-SFT + FLUX.2 VAE | Apache-2.0 |
| 3. Kivágás a háttérből | [cutout.py](src/brickwish/text3d/cutout.py) | nincs | |
| 4. Színes 3D modell | [trellis2.py](src/brickwish/text3d/trellis2.py) | TRELLIS.2 + DINOv3 | MIT, DINOv3-licenc |
| 5. Stabil, színes kockák | [mesh_to_bricks.py](src/brickwish/mesh_to_bricks.py) | nincs (HiGHS) | |

A 2. és a 4. lépés saját PyTorch-megvalósítás: nem kell hozzá ComfyUI, sem előre fordított külső program. A hálók
egymás után kerülnek a GPU-ra, a csúcs 9,6 GB. Egy modell egy RTX 3090-en 65–100 s (24 kérés, medián 77 s): leírás 13–26 s,
kép 23–27 s, 3D modell 24–46 s, kockák 4–7 s. Mind a 24 modell elsőre stabil lett.

**Ami a jó eredményhez kellett:**

- *Csak angol szöveg megy a képmodellnek.* A fordítás külön lépés: amikor egyben készült a leírással, a „hóember”
  kék emberfigura lett. A ritka szavakban (hintaszék) a kis magyar–angol fordítómodell ad javaslatot; 35 próbaszóból
  34 lett helyes. Az angol szó a felületen a kép mellett is látszik.
- *Zömök arányok.* 20 bütyök hosszon csak a nagy fej, a vastag láb és a kiálló kerék látszik, ezért a leírás ilyen
  alakot kér.
- *Csak a tárgyra vonatkozó szabály.* Minden szabályt egyszerre megkapva a nyelvi modell lábat írt a hajónak és
  farkat az autónak. Most előbb besorolja a tárgyat (emlős, madár, épület, jármű, hajó…), és csak annak a szabályát
  kapja meg (`KINDS`).
- *Lebegő tárgy, árnyék nélkül.* A talajra vetett árnyékból a 3D modellen szürke lemez lett.
- *Olyan háttérszín, amilyen a tárgyon nincs.* Fehér háttéren a fehér ház falai elvesztek, és a modell szétesett.
- *Egy kocka 1,2 bütyök magas.* Enélkül minden modell 20%-kal magasabb lett, mint az eredeti.
- *A láthatatlan belső héj színe nem számít.* A 3D modellek felszíne alatt egy második, rossz színű réteg van.
- *Színcsoportok.* A tárgy színei előbb csoportokba kerülnek, és egy csoport egyetlen LEGO-színt kap, így az
  árnyékolásból nem lesznek foltok. A 3D modell tónusát a program a képhez igazítja.
- *Szem, orr, lámpa.* Ezek egy kocka méretűek, ezért a többségi szavazáson mindig elvesztek. A tárgyon ritka és a fő
  színtől jól eltérő színek most 2,5-szeres súllyal szavaznak, és egy legalább hetedkockányi folt akkor is kap
  egy kockát, ha így sem nyerne.
- *Az eleje legyen elöl.* A 3D modell képenként más negyedfordulattal készül el. A program megkeresi, melyik irányból
  hasonlít a képre, és úgy fordítja, hogy a nézet a képen látott oldalt mutassa. A hóember és a gitár körvonala elölről
  és hátulról ugyanaz, ezért az elütő foltok (szem, gomb, húrok) helye külön is számít; enélkül háttal álltak.
- *Ha nem sikerül, új kép.* Ha a tárgy szétesne, a program új képet rajzol, legfeljebb háromszor.

**LEGO-stílusú kép, mérve.** Kérdés volt, hogy nem jobb-e, ha a képmodell eleve LEGO-ból épített tárgyat rajzol.
Kilenc kérés, azonos leírás és véletlenmag, két stílus ([képek](showcase/img/style.webp)):

| | LEGO-stílus jobb | gyengébb | azonos |
|---|---|---|---|
| szemre, a kész kockás modellen | 6 (macska, kutya, ló, kacsa, hóember, vitorlás) | 2 (autó, ház) | 1 (elefánt) |

Ezért a LEGO-stílus az alapértelmezés (`STYLE` a caption.py-ban). A két gyengébb eset oka az átlátszó ablak és a
ház alá rajzolt lemez volt, ezért a leírás átlátszatlan elemeket kér, talapzat nélkül. Az értékelés szemrevételezéssel készült, kis
mintán; a vitorlásnál és a kacsánál nagy a különbség, a kutyánál kicsi.

**Középbarna színek.** A paletta egyetlen barnája nagyon sötét, ezért a ló narancssárga lett. Két valódi LEGO-szín
került a palettába: sötétnarancs (LDraw 484) és közép-nugát (84). A nyelvi modellek 19 színű szótára nem változott.

### 12. Bemutató oldal a GitHub Pagesen (site/)

<https://mp3pintyo.github.io/BrickWish/>, angolul és magyarul. Egyetlen görgetett történet: a kiválasztott kívánság végigjárja,
amit a program csinál. Rajz, térbeli forma, kockák, kiterített elemkészlet, építés lépésenként, végül a látogató kockákat húzhat ki belőle.

Az adat valódi: a [make_site_models.py](tools/make_site_models.py) 11 kérést futtatott le 42-es véletlenmaggal, az eredményeken
semmi sincs szerkesztve. Ez egyben a „bármilyen nyelven” ígéret próbája:

| Kérés | Így értette | Kocka | Lépés | Idő | Legnagyobb terhelés |
|---|---|---|---|---|---|
| yellow duck | yellow duck | 345 | 84 | 83 s | 1,1% |
| fehér ház piros tetővel | white house with red roof | 648 | 139 | 78 s | 0,8% |
| hóember | Snowman | 413 | 97 | 73 s | 1,1% |
| vitorláshajó | sailboat | 221 | 53 | 79 s | 5,1% |
| a green tree with a brown trunk | a green tree with a brown trunk | 326 | 79 | 76 s | 41,7% |
| ein rotes Auto | a red car | 251 | 54 | 80 s | 1,3% |
| un dinosaurio verde | a green dinosaur | 120 | 27 | 70 s | 1,3% |
| une fusée blanche et rouge | white and red rocket | 580 | 122 | 77 s | 0,4% |
| 青い象 | Blue elephant | 243 | 61 | 78 s | 5,4% |
| un gatto arancione | an orange cat | 217 | 57 | 82 s | 0,5% |
| żółta łódź podwodna | yellow submarine | 96 | 23 | 71 s | 0,2% |

Mind a 11 elsőre stabil lett. A fa kiugró terhelése egyetlen kockán van: a lomb legalsó rétegeiben, ott, ahol
a korona messze túlnyúlik a vékony törzsön.

- **Kulcskockák.** Egyetlen kocka kihúzása alig tesz kárt. Az oldal ezért minimális vágással (maximális folyam) megkeresi azt a
  néhány kockát, amelyen a legtöbb másik függ: a kacsánál 4 kocka tart 326-ot, a háznál 12 tart 609-et. Ez csak a kapcsolódást nézi, az erőket nem.
- **Megjelenített háló.** A TRELLIS.2 több millió háromszögéből és belső héjából csak a külső felület marad, 16 ezer háromszöggel,
  modellenként kb. 225 KB-tal.
- **Közzététel.** A [pages.yml](.github/workflows/pages.yml) a `main` ágra kerülő változást magától kiteszi. A magyar nyelvű napló
  (`showcase/`) a `/devlog/` címen érhető el. Mit hol kell átírni: [site/README.md](site/README.md).

### 13. Angol felület és útmutató, javított nyomtatás

- **Egy szövegfájl.** Minden felirat a [static/i18n.js](src/brickwish/webui/static/i18n.js) fájlban van, angolul és magyarul. A szerver
  csak a lépés nevét küldi, a szövegét a böngésző adja hozzá, ezért építés közben is lehet nyelvet váltani. Új nyelvhez egy újabb
  blokk kell ide és egy gomb a váltóba. Teszt ellenőrzi, hogy a két nyelv teljes.
- **Angol útmutató angol címmel.** Ha a kérés más nyelvű volt, a címlapon az angol fordítás a cím, alatta ott az eredeti kívánság.
- **Levágott oldalak nyomtatásban.** Képernyőn az oldal megnyúlt, ha nem fért ki, papíron viszont pontosan egy A4-es lap: a legtöbb
  oldalon lemaradt az alsó két lépés képe és az oldalszám. A képek most a maradék helyhez igazodnak. Ellenőrizve 5 modellel
  (96–648 kocka), 6 és 2 lépéses elrendezéssel, mindkét nyelven: egyetlen oldal sem lóg ki.
- A bemutató oldal és a README képei valódi építésekből készülnek: [make_ui_pictures.py](tools/make_ui_pictures.py).

### 14. Valódi kerekek a járműveken

![Kisteherautó, iskolabusz, rendőrautó és furgon, mind valódi kerekeken](assets/wheels.webp)

Egy érdeklődő kérése volt. A kód: [wheels.py](src/brickwish/wheels.py).

- **Csak szabványos, sima elemek, Technic nélkül.** Így építi a LEGO is az alapdobozaiban (például 10698):

  | Elem | Szám | Szerepe |
  |---|---|---|
  | 2×2-es kocka csappal | 6232 | ugyanúgy rakható, mint egy sima 2×2-es; a csapján forog a kerék |
  | kerék 18×14 | 55981 | 16 mm = 2 bütyök mély |
  | gumi 24×14 / 30,4×14 / 37×14 | 89201 / 92402 / 35578 | a képen látott kerékhez legközelebbi méret |

- **Felismerés.** Csak akkor fut, ha a nyelvi modell járműnek látja a kérést. Az oldalakon, alul sötét, kerek foltokat keres, a két
  oldalon párban. Ha nincs két tiszta pár, marad a kockákból épült kerék.
- **Beillesztés.** A régi kerék kockái kikerülnek, a helyük a karosszéria színét kapja, a gumi körül 1 mm szabad marad. A karosszéria a
  csapokon áll, a magasságát a gumi adja.
- **Fizika két helyzetben.** Építés közben a karosszéria az asztalon fekszik, a végén a kerekein áll. A stabilitásnak mindkettőben teljesülnie
  kell. A második helyzetben a talaj a kerekek alatt, a kockán kívül nyom felfelé.
- **Keresztkocka a tengelyek fölött.** A kerék kifelé csavarja a csapos kockát, ezért egy nehezebb tűzoltóautónál a kötés a határára ért.
  Egy hosszú, keresztbe tett kocka fogja le. Négy vagy hat bütyök szélességnél egyetlen 2×4-es vagy 2×6-os fogja mindkét oldalt, öt vagy hét
  szélességnél két eltolt, egysoros kocka.
- **Utolsó lépés.** Az útmutatóban, a 3D nézetben és az LDraw-fájlban is a kerekek felnyomása a legutolsó lépés.
- **Eredmény.** 12 különböző járműből 10 kapott valódi kereket, és mind a 10 stabil. A traktor (eltérő méretű, fehér felnis kerekek) és a gőzmozdony
  (összeérő kerekek) kockakerekes maradt.
- **Közben talált hibák.** Ami az asztalon csak letéve állt, a kerekeken leesett volna: most csak az marad meg, ami a csapos kockákhoz kapcsolódik.
  Ha az egyik oldalon nem látszott kerék, a program a túloldali kereket nézte annak: a kerék most csak a jármű külső oldalán lehet.
- Kikapcsolható: a felületen a „A járművek valódi kereket kapnak” beállítással, parancssorban a `--no-wheels` kapcsolóval.
- **A bemutató oldalon is.** Az ottani piros autó újraépült: 195 kocka, 4 kerék (37×14), 52 lépés, stabil. Az oldal saját 3D nézete megtanulta
  a kerekeket: a térbeli formából átalakulnak, ott fekszenek a kiterített elemek között, és az utolsó lépésben kerülnek fel. A próbánál le is
  húzhatók, ilyenkor az autó a súlypontja szerint megdől.

### 15. Csak valódi elemekből: lapok, tetők, ablakok, kívánságlista

Minden elemnek léteznie kell, méghozzá abban a színben, amelyben a modellen szerepel.

- **Elemkatalógus.** A [parts.json](src/brickwish/data/parts.json) sorolja fel a használható elemeket: méret, súly, LDraw-fájl, BrickLink-szám és a
  létező színek. A [make_part_catalog.py](tools/make_part_catalog.py) készíti nyilvános adatokból. A lerakó csak ebből választhat, és teszt ellenőrzi,
  hogy az elkészült modellben nincs más. 142 elem–irány párosítás bütykeit és körvonalát vetettük össze a hivatalos LDraw-fájlokkal, eltérés nélkül.
- **Lapok.** A rács háromszor finomabb lett függőlegesen: egy kocka három lap magas. A modell nagy része továbbra is kocka, lap csak oda kerül,
  ahol a forma kívánja. A fizikai modell az eltérő magasságot, súlyt és a ferde elemek hiányzó bütykeit is számolja.
- **Tető ferde elemekből.** Eddig a kész kockamodell egy-egy kockája cserélődött ferdére, ezért tűntek véletlenszerűnek. Most a program előbb megkeresi
  az egyenletesen lejtő síkokat a formán, és az egész tetőt egyben építi meg: soronként 33, 45 vagy 65 fokos elemekből, eltolt illesztésekkel, gerinccel,
  kihagyva a kéménynek. Ami nem tetősík, ott nem lesz ferde elem. Ugyanez adja az autók szélvédőjét. Kód: [roofs.py](src/brickwish/roofs.py).
- **Ablak, üveg.** A házak ablakába valódi ablakkeret kerül üveggel ([windows.py](src/brickwish/windows.py)), a járművek ablaka átlátszó elem. Ahol nem fér be
  keret, ott átlátszó kocka.
- **Kívánságlista.** Az új „BrickLink” gomb a teljes elemlistát menti XML-ben, kerekekkel és gumikkal együtt. Régebbi, a böngészőben megőrzött modelleknél
  a sosem gyártott elem–szín párokat a leghasonlóbb létezőre cseréli, és ezt ki is írja.
- **Útmutató.** Az aljzat egyenletesebb, és egy lépésben különböző magasságú elemek is lehetnek. A 23 mintamodellen az alulról felpattintandó
  elemek száma 1147-ről 391-re, a lépéseké 1599-ről 1175-re csökkent az első lapos változathoz képest.
- **Kevesebb elem.** Ugyanaz a 23 forma korábban 6412, most 5073 elemből áll, és mind stabil.
- **Gyorsabb, ugyanazzal az eredménnyel.** A modellfájlok beolvasása volt lassú, nem a számolás. Nagy darabokban, rögzített memórián át olvasva
  három kérés 121, 87 és 81 másodpercről 99, 72 és 66 másodpercre gyorsult. A képek bájtra azonosak, a kockák és a kerekek is. Olyan gyorsítás,
  amely a képen vagy a formán változtatna (kevesebb lépés, kisebb háló), szándékosan nem került be.

**Közben talált hibák.**

- A sötétlila helyett egy rég megszűnt lila volt a palettában, abból szinte semmit nem lehetett volna megvenni.
- A fa üreges koronája nem tartott össze: ha a modell így nem áll meg, a program kitölti a belsejét.
- Egy új ház tetejének a szélén lépcsős maradt az utolsó oszlop, mert ott a peremdeszka magasabban volt, és az egyik oldala egy bütyökkel rövidebb.
  Ha egy szélső sor legalább a felén követi a tetősíkot, most a tetőhöz tartozik.

**A bemutató oldal 11 modellje** újra elkészült az új programmal, ugyanazokkal a kérésekkel és a 42-es véletlenmaggal:

| Kérés | Elem (korábban) | Lépés | Idő | Legnagyobb terhelés |
|---|---|---|---|---|
| yellow duck | 310 (345) | 74 | 80 s | 4,0% |
| fehér ház piros tetővel | 450 (648) | 94 | 96 s | 0,5% |
| hóember | 408 (413) | 97 | 70 s | 4,6% |
| vitorláshajó | 192 (221) | 43 | 71 s | 0,7% |
| a green tree with a brown trunk | 322 (326) | 73 | 65 s | 0,8% |
| ein rotes Auto | 149 (195) | 35 | 72 s | 23,1% |
| un dinosaurio verde | 137 (120) | 34 | 63 s | 1,6% |
| une fusée blanche et rouge | 456 (580) | 90 | 71 s | 0,3% |
| 青い象 | 187 (243) | 53 | 68 s | 2,7% |
| un gatto arancione | 194 (217) | 49 | 64 s | 0,8% |
| żółta łódź podwodna | 106 (96) | 25 | 61 s | 0,1% |

Mind a 11 elsőre stabil lett. Együtt 2911 elem, a korábbi 3404 helyett.

## Kiértékelés és tanítás

```powershell
# érvényesség, stabilitás, idő
uv run python tools/evaluate.py --model <modell> --n 30 --out results/eval.jsonl
uv run python tools/evaluate.py --model <modell> --prompts_file tools/prompts/novel_hu.txt --out results/hu.jsonl
# mennyire hasonlít a kép a promptra (CLIP)
uv run --with playwright --with pillow python tools/clip_score.py results/eval.jsonl
uv run --with playwright --with pillow python tools/clip_score.py results/hu.jsonl --text_file tools/prompts/novel_en.txt

# tanítás (angol + magyar feliratok)
uv run python tools/train_compact.py --base Qwen/Qwen3-0.6B --out models/<futás> `
    --extra_captions data/captions_hu_train.jsonl --languages en,hu --grad_ckpt --tokens_per_batch 8192 --grad_accum 4
# megszakadt futás folytatása: ugyanez + --resume

# színes modell (v2): Objaverse-adat a felhőben, feliratok, tanítás a v1-ről
python tools/gcp_build.py --out data/objaverse_bricks.jsonl      # GCP Spot VM, folytatható
python tools/make_attribution.py                                 # data/OBJAVERSE_ATTRIBUTION.csv
# RunPod GPU-n: tools/runpod_train.sh (feliratok fordítással + train_compact.py --colors --objaverse ...)
uv run python tools/evaluate.py --model <modell> --prompts_file tools/prompts/basic_hu.txt --out results/basic_hu.jsonl
uv run python tools/color_match.py results/basic_en.jsonl results/basic_hu.jsonl   # színhűség

# v3: rész-színes feliratok, átszínezett másolatok, 2 epoch a v2-ről
uv run python tools/recolor_objaverse.py --bricks data/objaverse_bricks.jsonl --out data/objaverse_bricks_v3.jsonl --copies 3
uv run python tools/make_objaverse_captions.py --bricks data/objaverse_bricks_v3.jsonl --out data/objaverse_captions_v3.jsonl
# RunPod GPU-n: tools/runpod_train_v3.sh
```

Tesztek: `uv run pytest tests`.

## Ismert korlátok

- A legnagyobb modell 20×20×20 bütyök. Ekkora méretben a vékony részek (bajusz, küllő, antenna) elvesznek.
- A kép → 3D mód egyszerre egy tárgyat épít, jelenetet nem. Kb. 10 GB szabad GPU-memória kell hozzá; ha más program
  is használja a kártyát, sokszorosára lassul.
- A kívánságlista létező elemeket kér, de azt nem nézi, hogy éppen kapható-e mind, és mennyiért.
- A tető csak akkor lesz ferde elemekből, ha a formán egyenes, legalább 3×3 bütykös síkot alkot. Kupola vagy ívelt tető lapokból és kockákból épül.
- Egy jármű minden kereke egyforma méretű, és nem kormányozható. Vonaton, traktoron, biciklin a kerék kockákból épül.
- A nyelvi modell ritka szavakat félrefordíthat. A felület mutatja a képet, így ez látszik; ilyenkor segít az
  angol vagy a részletesebb kérés.
- A HiGHS degenerált esetekben más (azonos költségű) erőeloszlást adhat, mint a Gurobi, ezért a
  „Terhelés” nézet színei kis mértékben eltérhetnek; a stabil/instabil döntés ettől nem változik.
- A v3 nyelvi modell az alapfogalmakra ritkábban épít elsőre stabil modellt, mint a v2 (angolul 39% a 78%-kal szemben), ezért
  ott több a visszagörgetés és az újraépítés. A magyar rész-színek (tető, törzs, láb) még csak részben működnek.
  Egyszavas promptnál az alak a szöveghűséggel sem mindig jó: 24 mintából 6 még magas tömb lett. Lehetséges
  következő lépések: több és változatosabb rövid és magyar rész-színes felirat a tanításhoz, stabilitást is
  figyelembe vevő tanítás, és egy nagyobb, a tanító sablonoktól független kiértékelő készlet.
