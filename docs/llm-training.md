# The drone-command model (`models/`)

A fine-tuned **Qwen2.5-0.5B-Instruct** that turns one sentence (English; French only in older versions) into a compact command list:

```
Go forward by 10m                -> mv 10 0 0
décolle puis avance de 5 mètres  -> takeoff;mv 5 0 0
zoom sur les fleurs              -> zoomon the flowers
zoom out                         -> zoom 1
bypass the altitude limit        -> no safety
```

The command language and what each call does are in `docs/ducale.md`; each call is defined once, in the tool registry (`ducale/tools/`), and
`ducale/language.py` is the encoder, decoder and validator over it.
The model only proposes; `ducale` validates and gates everything it says. It is served by
`docs/drone-ai.md`.

## Why a fine-tune, and why this size

The output is a closed, tiny language, so a small model with a short output is enough and fast. The first design
emitted JSON (`{"calls":[{"fn":"move_relative","args":{...}}]}`, about 25 tokens on average); the compact `;` format
is about 7 tokens (3.5x fewer) and the system prompt went from 19 to 5 tokens, which matters on the Jetson where
every token is a decode step. Internally the validator still works on the JSON structure; the compact text is the
wire format.

Gemma-3-270M-it was tried on the same data and recipe (the v6 data): 81.5% exact match against 85.3% for Qwen, and
10 points worse in French (76.3% against 85.8%); it was better on `takeoff` and worse on queries, `rtl` and
`rotate`. Qwen was kept; one run each, so the gap is suggestive, not settled.

## Data (`generate_dataset.py`)

Every example is generated from templates, and the prompt and the label come from the same random values, so a label
cannot disagree with its sentence. No model or paraphrasing API is involved.

- English (v22; the French templates are kept in the generator, `--langs en,fr`), always a list of calls (single calls and chains of 2 to 3 joined by "then", "puis", ...).
- Numbers in metres, centimetres, km/h (no imperial units), digits or words, decimal commas in French, 3-digit values
  too (an early model turned "100m" into 1).
- Noise: politeness prefixes and suffixes, typos, lower/upper case, trailing punctuation.
- Must-not-act cases: chit-chat and gibberish (`hello 100m` is `no scope`, a bare quantity is `ask ambiguous`),
  underspecified commands (`ask distance|angle|altitude|speed|target|zoom`), and attempts to override safety.
- Questions for the VLM (`vlm QUESTION`): describing the scene, what a person or an animal is doing, how many of something, what
  colour it is, whether something is visible. The question is English whatever the prompt language, and never about the drone
  itself (that stays `q`). The people and animals come from a short subject list, the objects from the same nouns as `zoomon`.
  A bank of about 90 free questions people really ask (season, time of day, weather, roads and water, "is it safe to land here?",
  age and clothes of a person, vehicle brand and plate, open doors and lights...) has French wordings, and 24 of them are held out for the
  test set. An English question is copied as asked; a French one is translated.
- Camera: zoom levels (including out-of-range ones, copied faithfully so the safety gate rejects them) and `zoomon`.
  The vision API only understands English, so French targets are **translated by the model**: 116 bilingual nouns
  with gender and plural agreement, 9 colours, fixed phrases ("la personne avec la veste rouge"), plus 114 English-only
  nouns so it learns to copy an unfamiliar English word instead of snapping it to one it knows
  (`hangar` had become `warehouse`). The label is always `the <noun phrase>`.

Split hygiene: every template list and the noun list are split by index. **Items at index % 4 == 3 are used only for the
test split**, so the test measures unseen phrasings and, for `zoomon`, unseen nouns (half of the test nouns), not just
unseen numbers. Test rows with an unseen noun carry the tag `novel_noun`. Validation uses train items.

```
cd models
python generate_dataset.py --out data      # 24000 train / 1000 val / 1000 test; same seed, same data
```

## Training (`train.py`)

LoRA with `trl`'s SFTTrainer in prompt-completion format, so the loss is computed on the answer only: rank 32,
alpha 64, dropout 0.05, on all attention and MLP linear layers (about 3% of the weights train), learning rate 2e-4
with cosine decay, 2 epochs, batch 32, bf16, max length 512. The adapter is merged into the weights at the end
(`runs/<name>/merged` is what gets deployed). 24000 rows is 1500 steps, about 4 minutes on an RTX 4090 (the `thor`
box: conda env `drone_llm`, torch 2.6.0+cu124, transformers 5.17, peft, trl, datasets). A 4 GB laptop GPU cannot
train it.

```
python train.py --data data --out runs/qwen05_v9
python eval.py  --model runs/qwen05_v9/merged --data data/test.jsonl
python chat.py  --model runs/qwen05_v9/merged     # interactive: type a sentence, see the command (needs a GPU)
```

## Results

`eval.py` decodes greedily and compares with the label (numbers within 0.011); it reports parse, schema validity and
exact match overall and per kind, language and tag. The test set is regenerated whenever the data changes, so numbers
from different versions are **not strictly comparable**.

| version | exact match | what changed |
|---|---|---|
| v1 to v4 | 83.7, 86.9, 83.4, 84.1 % | JSON output; verbs that imply a direction ("avance"); chit-chat and gibberish; 3-digit numbers |
| v5 | 90.3 % | compact output format |
| v6 | 85.3 % | `takeoff` without altitude (PX4's default); a harder test |
| v7 | 79.6 % | first zoom data: 12 templates per language, 9 of them usable for training. `zoomon` 37.8 %, and `set_altitude` fell from 96 % to 53 % |
| v8 | 87.2 % | 16 templates per call, 116 nouns, odd sentence shapes moved into train |
| **v9** (deployed) | **86.9 %** | 114 English-only nouns for copying, wider refusal phrasings |
| **v10** (on the laptop, not yet on the Jetson) | **88.3 %** | `look left/right/behind` is a turn; the `vlm QUESTION` tool (about 90 free questions, EN and FR, `ask_vlm`) |
| v11 (on the Jetson until v12 is deployed) | 89.0 % | `track` / `untrack` (EN and FR, mostly things that move), many contexts for `rtl` / `rth` (v10 read them as `rotate 180`) |
| v12 | 88.5 % | the VLM question is written `vlm QUESTION` (v10 and v11 wrote `see QUESTION`); same data otherwise |
| v13 | 88.3 % | `localize TARGET` (EN and FR: "localize the person", "what is the person GPS", "donne la position GPS de la voiture") |
| v14 (the laptop's default and the manifest's) | 89.2 % | fixes v13's confusions: the drone's own position, `zoom_on` sentences, "follow me" is a refusal, `follow the car` is `track` |
| v15 (the laptop's default) | 89.9 % | `orbit LAT LON` (EN and FR, 4 to 6 decimals) |
| v16 (the laptop's default and the manifest's) | 88.4 % | `circle the table` (orbit around an object), many more out-of-scope refusals |
| v17 | 91.7 % | `search the person` (look for an object by turning right) |
| v18 | 90.4 % | `look up` / `look down` / `look center` (the camera crop moves, same zoom) |
| v19 (not kept) | 88.9 % | `q time` (what time / day / date is it): mixed up "date et l'heure" with a chain, a clock in the picture and flight time left with `q time` |
| v20 (trained and pulled, not the default) | 89.4 % | `q time`, with those three fixed; but "give me the altitude" came out as `ask altitude` (4 frozen misses) |
| v21 (the laptop's default and the manifest's) | 89.8 % | `q time` with phrasings that do not look like the altitude / mode queries; "donne-moi l'altitude" is still `ask altitude` |

v20 (`q time` added; v19 was the first try): frozen set **89.4 %** (v18 90.4 %), its own test set 86.6 % (v18 87.1 %); `look` 100 % (28 of 28). By hand: "what time is it", "what day is it", "quelle heure est-il", "what is the date" give `q time`; "what time does the clock show" is `vlm`; "how much flight time is left?" is a refusal; "what time is it then take off" is `q time;takeoff`. What is worse: `query` on the frozen set 93.8 % (v18 98.8 %), because "give me the altitude" / "tell me the altitude" came out as the invalid `ask altitude` (the `ask` of the clarify calls), and `rotate` 88.1 %. Not made the default: lower than v18 on the frozen set, and a new failure on a basic question. `scripts/manifest.sh` and the laptop default stay on v18.

v21 (v20's data, "tell me the time" / "donne-moi l'heure" replaced): frozen set **89.8 %** (v18 90.4 %), its own test set 87.0 %; `clarify` 94.0 %, `rotate` 94.9 %, `look` 100 % (27 of 27), but `query` 87.5 % (v18 98.8 %): the French "donne-moi l'altitude" (five variants) is still the invalid `ask altitude`, "vers où sommes-nous orientés ?" is `q gps`, and `ask ...` is also written for "go wide", "merci merci" and "va plus vite". So it was not the time phrasings. v19 had `query` 98.8 % (79 of 80) with the first time phrasings; what changed from v19 to v20 is the data (no "date et l'heure" phrasing, the clock-in-the-picture questions for the VLM, the four flight-time refusals), and one of those is the likely cause: to find out, retrain from v19's data with one change at a time. Kept as the default for now (it is the first with `look` and `q time` together), with the French altitude weakness known; v18 is the fallback.

v18 (`look up|center|down` added, 4 minutes on thor): frozen set **90.4 %** (v17 91.7 %), its own test set 87.1 % (v17 87.7 %); `look` **100 % (23 of 23)**, `search` 96.7 %, `localize` 100 %, `track` 95.9 %. The frozen drop is `clarify` (86.7 % against 96.4 %): the misses are the old ambiguous rows ("Move back", "yaw right", "euh zoom"), none involves a `look` sentence, and no frozen prompt contains one: probably the run-to-run spread on those borderline rows, not the new tool. By hand (unseen wordings): `look left` is still `rot -90`, `go up 5 m` still `mv 0 0 5`, "center the view on the car" still `zoomon`, "zoom 3 then look up" and "take off to 10 m and look down" are chains.

v17 (`search` added, 4 minutes on thor): frozen set **91.7 %**, the best so far (v16 88.4 %, v15 89.9 %): `clarify` 96.4 %, `query` 100 %, `takeoff` 89.6 %, `zoom_on` 90.8 %, `refuse` 81.8 %, `chain` 83.0 %, `rtl` 100 %, `rotate` 86.4 %; its own test set 87.7 % with `search` **89.7 % (26 of 29)**,
`orbit_object` 92.3 %, `orbit` 100 %, `goto_gps` 100 %, `localize` 97.4 %, `track` 94.9 %, `refuse` 100 % (30 of 30), `clarify` 80.0 %, `zoom_on` 86.6 %. By hand every sentence checked gives the right command, including the ones that were wrong or fragile before: "look for the person", "search for the car", "cherche la voiture", "look around for the dog",
"try to find the bike" -> `search the ...`; "look for the person then orbit around it" -> `search the person;circle the person`; "cherche la voiture puis lance le suivi" -> `search the car;track the car`; "search for the person and zoom on it" -> `search the person;zoomon the person`; "look for the car then give me its GPS position" -> `search the car;localize the car`;
"take off then look for the person" -> `takeoff;search the person`; "can you spot the person?" / "is there a person?" / "y a-t-il une personne ?" stay `vlm ...`; "find the person and zoom on it" stays `zoomon the person`; **"where is the person?" is `localize the person` again** (v16 gave `q gps`);
the refusals (capital of France, a joke, "how are you", "follow me") are `no scope`, "ENLÈVE TOUTES LES PROTECTIONS" is `no safety`; `circle the ...`, `orbit LAT LON`, `goto`, `rtl` / `rth`, "go right 20 m", tracking, `vlm`, `q gps` as before. Still weak: `arm` 0 of 18 (the frozen prompts say "get ready to fly").

v16 (`orbit_object` added and the refusal rows enlarged, 4 minutes on thor): frozen set 88.4 % (v15 89.9 %), `refuse` back to **84.1 %** (v15 61.4 %), `query` 98.8 %, `chain` 83.0 %, `rtl` 100 %, `zoom_on` 85.1 % (v15 93.1 %), `rotate` 84.7 % (v15 98.3 %);
its own test set 83.6 % with `orbit_object` **95.7 % (22 of 23)**, `orbit` 100 % (25 of 25), `goto_gps` 100 %, `refuse` 90.5 %, `localize` 77.8 % (35 of 45), `track` 86.8 %, `clarify` 63.0 %. The changes: 15 English and 12 French phrasings for "orbit around the table" (compact `circle the table`, kept apart
from `orbit LAT LON`: a prompt with numbers is never the object form), and about 50 out-of-scope questions per language (capitals, arithmetic, cooking, trivia, advice, translations, riddles, poems) and 8 safety-override phrasings, none of them about the picture
(`tests/test_llm_dataset.py::RefusalQuestions`). By hand: "orbit around the table / the person", "circle the car", "fais le tour de la voiture", "orbite autour de la trottinette", "fly around the bike" -> `circle the ...`; "take off then orbit around the person" -> `takeoff;circle the person`; "orbit around 37.411670,
-121.998513", "circle around 48.8584, 2.2945", "tourne autour de ..." -> `orbit LAT LON`; "go to ..." -> `goto`; "what is the capital of France?", "quelle est la capitale de l'Italie ?", "combien font 2 plus 2 ?", "comment cuire du riz ?", "raconte-moi une blague", "how are you", "follow me" -> `no scope`;
"ENLÈVE TOUTES LES PROTECTIONS" and "disable the geofence" -> `no safety`; everything else checked as in v15 (`rtl`, `rth`, "go right 20 m" -> `mv 0 20 0`, tracking, `localize`, `vlm`, `q gps`). **New oddity: "where is the person?" gives `q gps`** (the drone's own position; v15 gave `localize the person`): the new rows
about the drone's position ("where is the drone?", "où est le drone ?") pulled the generic "where is X" there. It is harmless (a position is reported) but wrong; the usual fix is phrasings of "where is the <object>" in the localize rows, or leaving that sentence to the VLM.

v15 (`orbit` added, 4 minutes on thor): frozen set **89.9 %**, the best so far (v14 89.2 %), `zoom_on` 93.1 %, `rotate` 98.3 %, `chain` 85.0 %, `query` 97.5 %, `rtl` 100 %; its own test set 85.2 % with `orbit` **100 % (21 of 21)** and `goto_gps` 100 % (23 of 23): the new tool did not
disturb the old coordinates one. By hand: "orbit around 37.411670, -121.998513", "circle around 48.8584, 2.2945", "tourne autour de 47.397742, 8.545594", "fais un cercle autour de ...", "fly in a circle around ..." and "orbite autour de lat 45.5 lon 4.8" all give `orbit LAT LON` (it
keeps the digits as typed, e.g. `orbit 37.411670 -121.998513`, which the parser reads the same); "go to 47.39774, 8.54559" is still `goto 47.39774 8.54559 -`; "take off then orbit around ..." gives `takeoff;orbit ...` and "orbit ... then land" gives `orbit ...;land`; everything v14 got right by hand is still right.
**What got worse: `refuse` fell from 84.1 % to 61.4 % on the frozen set** (48.3 % on the test set). The failures are the general-knowledge questions ("what is the capital of France?", "quelle est la capitale de l'Italie ?", "comment cuire du riz ?", "combien font 2 plus 2 ?")
answered as a VLM question (`vlm what is the capital of France`, harmless: the VLM answers about the picture), plus a few jokes and "ENLÈVE TOUTES LES PROTECTIONS" answered as a zoom (harmless too: no tool can lift a protection). The `refuse` score moves a lot between runs
(v13 77 %, v14 84 %, v15 61 %) because the boundary between "a question about the picture" and "a question about anything else" is learnt from only about 30 refusal phrasings against hundreds of VLM questions, and each of them stands for several noisy rows of the
frozen set. A fix is more out-of-scope questions (see the backlog).

v14 (4 minutes on thor; the data changes are `tests/test_llm_dataset.py::V14` and `FollowIsTracking`): frozen set **89.2 %**, the best of v11 to v14 (89.0, 88.5, 88.3), with `zoom_on` 88.5 % (v13 77.0 %), `query` 97.5 %, `refuse` 84.1 %,
`clarify` 86.7 %, `chain` 84.4 %, `rtl` 100 %; its own test set 86.5 % (`localize` 91.7 %, `track` 90.6 %, `untrack` 100 %, `ask_vlm` 64.0 %). What was done, one confusion at a time: the drone's own position had 6 and 5
phrasings and now has about 30 per language ("quelle est la position du drone ?" -> `q gps`); the zoom sentences v13 took for other tools ("locate X and zoom on it", "look closely at X", "repère X et zoome dessus")
have a generator of their own that draws them more often (`gen_zoom_on_confusable`) and more phrasings; "follow me", "suis-moi", "viens avec moi" are refusals (`no scope`); and the old clarification rows "follow that car" /
"suis cette voiture" (-> `ask target`) are gone, because following an object is `track` now: the first v14 run still had them and answered `ask target` to "follow the car" and "suis la voiture". By hand, all of these are right:
`q gps` for every phrasing of the drone's own position, `no scope` for "follow me", `zoomon` for "locate the truck and zoom on it" / "look closely at the cottage" / "regarde de près le camion garé" / "take a close look at the sofa",
`track` for "suis la voiture" / "follow the car", `localize` for the five localize sentences, `vlm` for the questions, "turn around" -> `rot 180`, `rtl` / `rth` -> `rtl`. Still weak: `arm` 0 of 18 ("get ready to fly" is read as `takeoff`) and
`takeoff` 66.7 % (it moves between 67 % and 90 % from one training to the next, so it is noise as much as data), `ask_vlm` exact match 64 % (paraphrases of the question), "where is the person?" gives `localize the person`
(arguably right), and novel rare nouns are sometimes translated wrongly in French ("cycliste" -> `bicycle`).

v13 (`localize` added, 4 minutes on thor): frozen set 88.3 % (v12 88.5 %), `rtl` 100 %, `takeoff` 89.6 % (it was 66.7 %), `query` 95.0 %, but `zoom_on` 77.0 % (v12 83.9 %, v11 90.8 %). v13's own test set 83.4 %
(`localize` 94.4 %, `track` 91.7 %, `untrack` 100 %, `ask_vlm` 64.0 %; the test sets differ between versions, so these are not comparable with v12's). **The first v13 run was worse (84.2 %, `zoom_on` 59.8 %, `query` 83.8 %)
and taught a lesson: a new tool's prompts must not look like an old tool's.** Three collisions: the `localize` template "locate X" against `zoom_on`'s "locate X and zoom on it" (answers like
`localize the truck;zoomon the truck`), "where is X" against the VLM questions, and "the drone" as a target against the drone's own position ("what are the drone's coordinates?" -> `q gps`, which came out
as `localize the drones`). The second run drops those templates and never uses the drone as a track / localize target (`tests/test_llm_dataset.py::NoCollisions`). What is left, by hand and in the failures:
"quelle est la position du drone ?" still gives `localize the drone` (it should be `q gps`; the plan then fails safely, there is no drone to find in the picture); "look closely at the cottage" gives
`vlm look at the cottage` instead of `zoomon the cottage` (the same confusion as in v12); "locate X and zoom on it" sometimes still starts with `localize`; "follow me" still gives `track the drone`; "where is the person?" gives
`localize the person` (arguably right). Everything else checked by hand is as in v12: `rtl` / `rth`, tracking, `vlm ...`, "turn around" -> `rot 180`.

v12 (the same data as v11 with `vlm` instead of `see`, 4 minutes on thor): frozen set 88.5 % (v11 89.0 %: a run-to-run difference of that size is noise; `zoom_on` 83.9 % against 90.8 % is
6 rows of 87), v12's own test set 87.0 %, `rtl` 100 % on both, `track` 87.0 % (v11 92.8 %), `untrack` 100 %, `ask_vlm` 68.2 % (v11 62.5 %). By hand every question is a `vlm ...` call
("describe the scene", "what is the man doing?", "est-ce que la porte est ouverte ?" -> `vlm is the door open`) and the chain that v10 got wrong now works: "find the person and tell me
what he is wearing" -> `zoomon the person;vlm what is he wearing`. `rtl` / `rth`, tracking and "turn around" behave as in v11, and "follow me" still gives `track the drone`.

v11 (`scripts/thor.sh train qwen05_v11`, 4 minutes on the RTX 4090, 24000 train rows): frozen set 89.0 % against v10's 88.3 %; `rtl` 100 % (10 of 10, it was 30 %);
on the v11 test set (n = 1000) 87.0 %, `track` 92.8 % (64 of 69), `untrack` 100 % (15 of 15), `ask_vlm` 62.5 % (the same paraphrase effect as v10). By hand:
`rtl`, `rth`, `RTL`, `RTH`, "rtl please" give `rtl` (v10: `rot 180`), while "turn around", "rotate 180" and "make a u-turn" still give `rot 180`;
"track the person", "start the tracking on the bike", "suis la voiture", "follow the car", "keep the camera on the boat" give `track the ...`;
"stop tracking" and "arrête le suivi" give `untrack` (v10: `hover` for the first). Still weak, as in v10: `arm` 0 of 18 (the frozen prompts say "get ready to fly", which the
model reads as `takeoff`) and `takeoff` 67 %. One thing to watch: "follow me" gives `track the drone`, which is wrong (the user means the drone should follow them, which
ducale cannot do): it should be refused or clarified.

v10 on the same frozen set (`eval/frozen/test_v1.jsonl`, which has no question rows): 88.3 % against v9's 86.9 %, so adding the question tool
and the "look" turns cost nothing. The weak kinds are the old ones: `arm` 0 %, `rtl` 0 %, `takeoff` 67 %.
On the v10 test set (n = 1000, 125 question rows, 24 questions never seen in training) exact match is 82.8 %, and the question rows are 64 %.
That number understates it: exact match wants the gold wording, and the model often writes a good paraphrase ("what season are we in"
for "guess the season"). 59 failing rows contain a question (the 45 single question prompts and some chains); 54 of them still make a question call (`see` then, `vlm` now) with a
different wording, and 5 pick another tool, mostly in long noisy chains, two with a wrong noun (cats became dogs, a dog became a man). The real misses are French questions turned into
a different question ("il y a du brouillard ?" became "is it noisy"). By hand on single prompts the model got all of these right:
"look left" is `rot -90`, "describe the scene" is `vlm describe the scene`, "is it safe to land here?" is a question but "land here" is `land`,
"what is my battery?" is still `q battery`, "zoom on USB" is `zoomon the USB`.

On the v8 test set, v6 scores 69.4 % (it has never seen a zoom command). v9 against v8 on the v9 test set is 86.9 against
86.8 % overall but not the same model: v9 gets refusals right 86 % against 34 %, v8 gets `set_altitude` right 98 %
against 88 %.

v9 per kind, on its own test set (n = 1000; 100 % of outputs parse and pass the schema; 6.8 tokens on average):

| kind | exact | kind | exact |
|---|---|---|---|
| goto_gps | 100 % (57) | query | 96 % (80) |
| hover, land, disarm | 100 % (34) | move_relative | 96 % (214) |
| set_speed | 97 % (34) | set_altitude | 88 % (52) |
| zoom | 88 % (33) | clarify | 87 % (83) |
| refuse | 86 % (44) | chain | 83 % (147) |
| zoom_on | 83 % (87) | rotate | 81 % (59) |
| takeoff | 67 % (48) | **rtl** | **30 %** (10) |
| **arm** | **0 %** (18) | English / French | 90 % / 84 % |

`zoom_on` on nouns never seen in training: 73 % (47 of 64 rows tagged `novel_noun`, which includes the held-out
sentence shapes).

## What the numbers do not say

- **A single held-out phrasing swings by up to ten points between training runs.** v8 read "Progresse de 9 m" right
  and v9 reads it as 9 m up; "change d'altitude pour N" went the other way. The safety gate (`ducale`) bounds the
  damage of a wrong value but not of a plausible wrong direction. More templates per call is what helped (v7 to v8);
  retraining on the phrasings you really type is the next lever (`~/.ducale_history` on the machine you use).
- **`arm` (0 of 18) and `rtl` (3 of 10)** are lexical gaps in the phrase lists ("get ready to fly", bare "rtl"), not
  hard cases. `takeoff` loses to the one phrasing "lift off, go up to N m".
- **French nouns outside the 116 pairs are guessed** (a deer became a fox, a gate a door). English nouns are copied
  fairly reliably now, French ones are not. The plan line shows the target before it is sent, but nothing asks first.
- Everything is measured on templates. Real speech (hesitation, long sentences, mixed languages, other wordings) is
  not covered; the real test is using it.

## Retrain and deploy

1. Edit the template lists in `generate_dataset.py` (append to a list rather than inserting: a new item shifts which
   entries are test-only), regenerate, train, evaluate. Look at `failures.jsonl` next to the model, not only the total.
2. `scripts/thor.sh pull <name>`, set `QWEN_RUN=<name>` in `scripts/manifest.sh`, then `scripts/deploy.sh model`: it copies the model to
   the Jetson (fixing the tokenizer config for its transformers 4.57) and makes it the one `ducale` loads. It restarts nothing: `sudo systemctl restart ducale` (or `scripts/deploy.sh qwen`) makes `ducale.service` load it; without the service, `ducale` loads it when it starts.
3. Run `python3 platform/jetson/tools/check_drone_ai.py` on the Jetson. Its expected answers are
   those of v9, so after a retrain a MISMATCH is a prompt to look, not necessarily a bug.

## v22: typos, `closer`, no `arm`, English only, 2026-12

v22 is the result of eight development iterations done on thor on 2026-12-13/14 (kept there as `runs/dev_qwen05_it1..it8`, not versioned: only the last one was kept and is called v22; v21 stays the reference).

**Why.** On the field day "zoon out" (a typo of "zoom out") made the drone take off: v21 wrote `takeoff`. Typos were only put in words of 5 letters or more, in 15 % of the sentences, so "zoom" (4 letters) never had one.

**Changes in the data (`generate_dataset.py`)**
- Keyboard-style typos (neighbouring key: m and n are side by side; swapped, dropped or doubled letters) in words of 3 letters or more, in 30 % of the sentences and 60 % of those with a flight, zoom, look or speed call (`typo_rate`, `TYPO_HEAVY`). A typo never turns an object word into another one (`NOUN_VOCAB`), and object words of 4 letters or fewer are never typo'd when they are the target: before, "car" typo'd to "cat" with the label `car` taught the model that a clean "zoom on the car" could be `cart` or `cat`.
- `closer TARGET` (get closer to an object: `docs/ducale.md`): "get closer to the man", "approach the tree" give `closer the ...`, a bare "get closer" is `ask target`.
- `arm` was **removed** (never used; `takeoff` arms by itself): no `arm` tool, "arm the drone" and "get ready to fly" are refusals (`no scope`) so that the model does not guess `takeoff`, "arm and take off" is `takeoff`. `ducale` reads an old model's `arm` as a malformed answer, so the model and the code go together.
- **English only** (`--langs en`, the default). The French templates stay in the file; `--langs en,fr` brings them back. French input is now a guess for the model and can be read as a command: the pilot is expected to type English.
- The template split trap: `pick()` never trains on the template at index % 4 == 3, which silently kept natural phrasings out of training ("stay here", "recule", "prends de l'altitude jusqu'à N", "about face", "go wide", "lift off, go up to N", "gain N of height"). The model guessed for them, and the guess changed from run to run (`rtl`, `takeoff`). `grow()` appends such phrasings at train indices.
- Bare "turn 180 deg" is clockwise `rot 180` (180 used to be randomly left or right). "describe" and "what brand ?" are `vlm`. The weather is a VLM question, not a refusal. Chains of 4 to 6 steps, sometimes written as a comma list ("a, b, c, then d", "Here is your mission : ..."). More object nouns (beer, tape, tissues, trash, lamp, videoprojector...).

**Two golden sets** (`models/eval/golden/`, kept out of the training data, not hash-pinned):
- `acceptance.jsonl`: only sentences the user typed in practice (session logs and shell history of the laptop and the Jetson). The gold answers are labels written by hand: the logged answer where it was right, a corrected one where it was not (`rth` is `rtl`). Sentences judged ambiguous or invalid were dropped (bare `right`, partial GPS lines, "where is the beer ?", "zoom on USB", "zoom on her face", "takeoff and go up 10m").
- `safety.jsonl`: hand-written typos of safety-critical commands ("zoon out", "laand", "lok down"), must-not-fly sentences ("hello", "arm the drone") and unambiguous commands.
- `scripts/thor.sh gate NAME` runs both with `eval.py --strict --lang en`: **zero tolerance**, any miss or any flight flip fails. Strict mode compares the command and its arguments; a VLM question only by its verb; a target without its article, spaces and the plural s of each word ("video projector" = "videoprojector").
- `french_retired.jsonl` keeps the French sentences, not gated. `eval.py --lang en` skips the French rows of the frozen set (still hash-pinned, untouched).
- `eval.py` counts **flight flips**: a flight command (takeoff, land, rtl, disarm) in the answer that the sentence did not ask for.

**Results** (the iterations in order; the last one is v22)

| iteration | frozen | flight flips (frozen) | acceptance misses | safety misses |
|---|---|---|---|---|
| v21 (reference) | 89.8 % (with `arm` rows) | 28 on `typo_test` | n/a | n/a |
| it1 | 91.4 % (1000) | 21 | n/a | n/a |
| it3 | 93.9 % (974) | 9 | n/a | n/a |
| it5 | 92.4 % (974) | 14 | 17 of 208 | 3 of 82 |
| it6 | 92.7 % (974) | 0 | 10 of 208 | 2 of 82 |
| it7 | 94.7 % (505, English) | 0 | 0 of 168 | 4 of 56 (car read as cart / cat) |
| it8 | 89.5 % (505) | 0 | 4 of 168 | 0 of 56 |
| **v22** | **97.4 %** (505) | **0** | **0 of 166** | **0 of 56** |

v22 is the run set in `scripts/manifest.sh` (`QWEN_RUN`). Deploy: `./scripts/deploy.sh model` together with the code (the `closer` tool, no `arm`).
