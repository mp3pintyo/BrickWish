// All text of the interface (index.html, app.js) and of the printed guide (guide.html), in English and Hungarian.
// The English text is also in the HTML files; change both. An entry is a string or a function that returns one.
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export const STRINGS = {
  en: {
    title: 'BrickWish – build from a sentence',
    controls: 'Controls', language: 'Language',
    promptLabel: 'What shall we build?',
    promptHint: 'In any language. For example: a red car, a brown dog, or: une fusée blanche et rouge',
    examplesLabel: 'Examples',
    examples: ['a brown dog', 'a white house with a red roof', 'a red car', 'a brown table with yellow legs', 'un gatto arancione'],
    build: 'Build', building: 'Building…',
    settings: 'Settings', mode: 'Way of building',
    modeText3d: 'Picture → 3D shape → bricks (recommended)', modeOriginal: 'AvaLovelace/BrickGPT (original, Llama-1B)',
    sizeBefore: 'Size: the longest side is', sizeAfter: 'studs',
    temperature: 'Creativity (temperature)', seed: 'Random seed', regens: 'Retries for stability (max)',
    guidance: 'Faithfulness to the text', guidanceAuto: 'Set the faithfulness automatically', auto: 'auto',
    guidanceTip: 'How closely to follow the description. Automatic: 1.5 for short descriptions (1–3 words, such as “cat”), off for longer ones. Without it, a short word often becomes a plain block or tower. Higher: a more typical shape, but slower. Moving the slider overrides the automatic value.',
    candidates: 'Variants (the best one is kept)',
    candidatesTip: 'Builds this many models and keeps the one most typical of the description. Every variant takes extra time.',
    translate: 'Translate to English', translateAuto: 'automatic (if the model does not know Hungarian)', translateOn: 'always', translateOff: 'never',
    start: 'Describe something and press Build.', progress: 'Progress of the build',
    pictureAlt: 'The picture the model was made from', pictureNote: 'The model is made from this picture.',
    pictureEnglish: d => `In English, your wish reads “${d.text}”.`,
    bricks: 'Parts', time: 'Time', retries: 'Retries', stable: 'Stable', yes: 'yes', no: 'no',
    exportWanted: 'BrickLink list (.xml)', exportWantedTip: 'All parts with their BrickLink numbers and colours. On BrickLink, choose Want, then Upload, and paste the file into the XML field.',
    wanted: 'Wanted list saved. On BrickLink, choose Want, then Upload, and paste it into the XML field.',
    wantedRecolored: d => `Wanted list saved. ${plural(d.n, 'part')} of this older model never existed in this colour; the list has the most similar one.`,
    wantedFailed: 'The wanted list could not be made.',
    exportTxt: 'Text (.txt)', exportPng: 'Image (.png)', guideButton: 'Building guide',
    history: 'Earlier builds', historyEmpty: 'Nothing built yet.', historyLoaded: 'Earlier build loaded.',
    historyCount: d => plural(d.n, 'part') + (d.stable ? '' : ', unstable'),
    view: '3D view', coloring: 'Colouring', colorModel: 'Colours', colorLayers: 'Layers', colorLoad: 'Load', colorMono: 'Yellow',
    loadNone: 'no load', loadLimit: 'at the limit of the grip', loadBad: 'unstable',
    prev: 'Previous step', next: 'Next step', stepWord: 'steps', wholeModel: 'Whole model', stepSlider: 'Building step',
    partsStep: 'Needed for this step', partsAll: 'Needed for the whole model',
    belowAll: 'click on from below, under the part above', belowSome: d => `click ${d.n} on from below`,
    hold: 'hold it until the next steps are done',
    needPrompt: 'First describe what you want to build.',
    stageCaption: 'Describing the picture…', stagePicture: 'Drawing the picture…', stageModel: 'Making a 3D shape from the picture…',
    stageBricks: 'Laying the bricks…', stageLoad: d => `Loading the model: ${d.name}`, stageGenerate: 'Building…',
    inEnglish: d => `In English: “${d.text}”`,
    variant: d => `Building variant ${d.k} of ${d.n}…`, rollback: d => `Found an unstable part, retry ${d.n}…`,
    done: d => 'Done. The model is physically stable and can be built.' + (d.n > 1 ? ` It is the most typical of ${d.n} variants.` : ''),
    doneUnstable: d => 'Done, but the model is not stable. Try another random seed.' + (d.n > 1 ? ` It is the most typical of ${d.n} variants.` : ''),
    lost: 'The connection to the server was lost. Is brickwish still running?', error: d => `Error: ${d.message}`,
    brick: d => `brick ${d.size}`, plate: d => `plate ${d.size}`, round: d => `round brick ${d.size}`, slope: d => `slope 45° ${d.size}`,
    slope33: d => `slope 33° ${d.size}`, slope65: d => `slope 65° ${d.size}`, ridge: d => `roof ridge ${d.size}`, corner: d => `roof corner ${d.size}`,
    inv: d => `inverted slope ${d.size}`, pin: d => `brick ${d.size} with pin`, window: d => `window ${d.size} with glass`,
    wheel: d => `wheel ${d.rim} with tyre ${d.tyre}`,
    realWheels: 'Vehicles get real wheels', realWheelsTip: 'Standard wheels that turn on the pin of a 2x2 brick. If no clear wheels are found on the vehicle, they are built from bricks.',
    putWheels: 'push a wheel onto every pin, on both sides', guideWheels: 'Push a wheel onto every pin, on both sides.',
    guideTitle: d => `Building guide – ${d.name}`, guideFoot: 'BrickWish building guide',
    perPage: 'Steps per page', bigPicture: '2 (large pictures)', print: 'Print or save as PDF',
    guideNone: 'No model is loaded. Build one in BrickWish, then press “Building guide”.',
    guideFacts: d => `${plural(d.bricks, 'part')}, ${d.wheels ? `${plural(d.wheels, 'wheel')}, ` : ''}${plural(d.steps, 'step')}${d.stable ? ', physically stable' : ''}`,
    guideWish: d => `Made from the wish “${d.prompt}”`,
    guideModel: 'The finished model', guideParts: 'What you need',
    viewBelow: 'Seen from below.', viewOther: 'Seen from another side.',
    guideBelowAll: 'Click on from below, under the part above.', guideBelowSome: d => `Click ${d.n} on from below.`,
    guideHold: 'Hold it until the next steps are done.', guideStep: d => `Step ${d.n}`,
    guideSummary: d => `${plural(d.steps, 'step')}, ${plural(d.pages, 'page')}. For a PDF, choose “Save as PDF” in the print window.`,
  },
  hu: {
    title: 'BrickWish – építs egy mondatból',
    controls: 'Vezérlőpult', language: 'Nyelv',
    promptLabel: 'Mit építsünk?',
    promptHint: 'Például: piros autó, barna kutya, vagy: a white house with a red roof',
    examplesLabel: 'Példák',
    examples: ['barna kutya', 'fehér ház piros tetővel', 'piros autó', 'barna asztal sárga lábakkal', 'a yellow duck'],
    build: 'Építés', building: 'Építés folyamatban…',
    settings: 'Beállítások', mode: 'Építési mód',
    modeText3d: 'Kép → 3D modell → kocka (ajánlott)', modeOriginal: 'AvaLovelace/BrickGPT (eredeti, Llama-1B)',
    sizeBefore: 'Méret: a leghosszabb oldal', sizeAfter: 'bütyök',
    temperature: 'Kreativitás (hőmérséklet)', seed: 'Véletlenmag', regens: 'Stabilitási újrapróbák (max)',
    guidance: 'Szöveghűség', guidanceAuto: 'Szöveghűség automatikusan', auto: 'auto',
    guidanceTip: 'Mennyire kövesse a leírást. Automatikus: rövid leírásnál (1–3 szó, például „macska”) 1,5, hosszabbnál kikapcsolva. Nélküle rövid szóra gyakran általános tömböt vagy tornyot épít. Nagyobb érték: jellegzetesebb alak, lassabb generálás. A csúszka mozgatása felülírja az automatikust.',
    candidates: 'Változatok (a legjobb marad)',
    candidatesTip: 'Ennyi modellt épít, és azt tartja meg, amelyik a leginkább a leírásra jellemző. Minden változat külön idő.',
    translate: 'Fordítás angolra', translateAuto: 'automatikus (ha a modell nem tud magyarul)', translateOn: 'mindig', translateOff: 'soha',
    start: 'Írj be egy leírást, és nyomd meg az Építés gombot.', progress: 'Az építés állapota',
    pictureAlt: 'A kép, amelyből a modell készült', pictureNote: 'Ebből a képből készül a modell.',
    pictureEnglish: d => `A kérés angolul: „${d.text}”.`,
    bricks: 'Elem', time: 'Idő', retries: 'Újrapróba', stable: 'Stabil', yes: 'igen', no: 'nem',
    exportWanted: 'BrickLink-lista (.xml)', exportWantedTip: 'Az összes elem BrickLink-számmal és színnel. A BrickLinken a Want, majd az Upload menüpontnál illeszd be a fájl tartalmát az XML-mezőbe.',
    wanted: 'A kívánságlista elkészült. A BrickLinken a Want, majd az Upload menüpontnál illeszd be az XML-mezőbe.',
    wantedRecolored: d => `A kívánságlista elkészült. Ennek a régebbi modellnek ${d.n} eleme sosem létezett ilyen színben; a listába a leghasonlóbb szín került.`,
    wantedFailed: 'A kívánságlista nem készült el.',
    exportTxt: 'Szöveg (.txt)', exportPng: 'Kép (.png)', guideButton: 'Építési útmutató',
    history: 'Korábbi építések', historyEmpty: 'Még nincs korábbi építés.', historyLoaded: 'Korábbi építés betöltve.',
    historyCount: d => `${d.n} elem${d.stable ? '' : ', instabil'}`,
    view: '3D nézet', coloring: 'Színezés', colorModel: 'Színek', colorLayers: 'Rétegek', colorLoad: 'Terhelés', colorMono: 'Sárga',
    loadNone: 'terheletlen', loadLimit: 'a tapadás határán', loadBad: 'instabil',
    prev: 'Előző lépés', next: 'Következő lépés', stepWord: 'lépés', wholeModel: 'Teljes modell', stepSlider: 'Építési lépés',
    partsStep: 'Ehhez a lépéshez kell', partsAll: 'A teljes modellhez kell',
    belowAll: 'alulról pattintsd fel a fenti elemre', belowSome: d => `${d.n} elemet alulról pattints fel`,
    hold: 'tartsd meg, amíg a következő lépések el nem készülnek',
    needPrompt: 'Előbb írd le, mit szeretnél építeni.',
    stageCaption: 'Megfogalmazom a képet…', stagePicture: 'Megrajzolom a képet…', stageModel: 'Térbeli modellt készítek a képből…',
    stageBricks: 'Kirakom kockákból…', stageLoad: d => `Modell betöltése: ${d.name}`, stageGenerate: 'Építem…',
    inEnglish: d => `Angolul: „${d.text}”`,
    variant: d => `Építem a változatokat: ${d.k} / ${d.n}…`, rollback: d => `Instabil részt találtam, ${d.n}. újrapróba…`,
    done: d => 'Kész. A modell fizikailag stabil, megépíthető.' + (d.n > 1 ? ` ${d.n} változatból a leírásra legjellemzőbb.` : ''),
    doneUnstable: d => 'Kész, de a modell nem stabil. Próbálj másik véletlenmagot.' + (d.n > 1 ? ` ${d.n} változatból a leírásra legjellemzőbb.` : ''),
    lost: 'A kapcsolat megszakadt a szerverrel. Fut még a brickwish?', error: d => `Hiba: ${d.message}`,
    brick: d => `kocka ${d.size}`, plate: d => `lap ${d.size}`, round: d => `kerek kocka ${d.size}`, slope: d => `45°-os ferde ${d.size}`,
    slope33: d => `33°-os ferde ${d.size}`, slope65: d => `65°-os ferde ${d.size}`, ridge: d => `tetőgerinc ${d.size}`, corner: d => `tetősarok ${d.size}`,
    inv: d => `fordított ferde ${d.size}`, pin: d => `csapos kocka ${d.size}`, window: d => `ablak ${d.size} üveggel`,
    wheel: d => `kerék ${d.rim}, gumi ${d.tyre}`,
    realWheels: 'A járművek valódi kereket kapnak', realWheelsTip: 'Szabványos kerekek, amelyek egy 2x2-es kocka csapján forognak. Ha a járművön nem látszanak tisztán a kerekek, kockákból épülnek.',
    putWheels: 'nyomj egy-egy kereket minden csapra, mindkét oldalon', guideWheels: 'Nyomj egy-egy kereket minden csapra, mindkét oldalon.',
    guideTitle: d => `Építési útmutató – ${d.name}`, guideFoot: 'BrickWish építési útmutató',
    perPage: 'Lépés oldalanként', bigPicture: '2 (nagy kép)', print: 'Nyomtatás vagy mentés PDF-be',
    guideNone: 'Nincs betöltött modell. Generálj egyet a BrickWish felületén, majd nyomd meg az „Építési útmutató” gombot.',
    guideFacts: d => `${d.bricks} elem, ${d.wheels ? `${d.wheels} kerék, ` : ''}${d.steps} lépés${d.stable ? ', fizikailag stabil' : ''}`,
    guideWish: d => `A kívánság: „${d.prompt}”`,
    guideModel: 'A kész modell', guideParts: 'Ami kell hozzá',
    viewBelow: 'Alulnézet.', viewOther: 'Más szögből nézve.',
    guideBelowAll: 'Alulról pattintsd fel a fenti elemre.', guideBelowSome: d => `${d.n} elemet alulról pattints fel.`,
    guideHold: 'Tartsd meg, amíg a következő lépések el nem készülnek.', guideStep: d => `${d.n}. lépés`,
    guideSummary: d => `${d.steps} lépés, ${d.pages} oldal. A PDF-hez a nyomtatási ablakban válaszd a „Mentés PDF-ként” lehetőséget.`,
  },
};

const KEY = 'brickwish-language';
const known = l => (l in STRINGS ? l : null);
// the address (?lang=en) wins, then the last choice, then the language of the browser
export let lang = known(new URLSearchParams(location.search).get('lang')) || known(localStorage.getItem(KEY))
  || (navigator.language.toLowerCase().startsWith('hu') ? 'hu' : 'en');

export function t(key, data = {}) {
  const s = STRINGS[lang][key] ?? key;
  return typeof s === 'function' ? s(data) : s;
}

const listeners = [];
// `redraw` runs after every change of the language, for the text that the scripts write
export function onLanguage(redraw) { listeners.push(redraw); }

// data-t="key" sets the text of an element, data-t-title="key" its title, and so on
const ATTRIBUTES = ['title', 'alt', 'placeholder', 'aria-label'];
function apply() {
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-t]').forEach(el => { el.textContent = t(el.dataset.t); });
  for (const a of ATTRIBUTES)
    document.querySelectorAll(`[data-t-${a}]`).forEach(el => el.setAttribute(a, t(el.getAttribute(`data-t-${a}`))));
  document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.lang === lang)));
}

function setLanguage(l) {
  lang = l;
  localStorage.setItem(KEY, l);
  const url = new URL(location.href);
  if (url.searchParams.has('lang')) { url.searchParams.delete('lang'); history.replaceState(null, '', url); }
  apply();
  listeners.forEach(redraw => redraw());
}

document.querySelectorAll('[data-lang]').forEach(b => b.addEventListener('click', () => setLanguage(b.dataset.lang)));
apply();
