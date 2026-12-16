"""
The language model of the pipeline, Qwen3.5-9B in 4 bits (7.6 GB on disk instead of 19). It does two jobs:
it turns a short request in any language into an English picture caption, and it is the text encoder of MOSS-Image.
"""
import functools
import re

import torch

REPO = 'techwithsergiu/Qwen3.5-text-9B-bnb-4bit'  # Qwen/Qwen3.5-9B (Apache-2.0), text part, bitsandbytes NF4
REVISION = '220c703421073067939e7ad5cd733b5a85e07118'

NEGATIVE = 'busy background, floor, base plate, pedestal, grass, shadow, multiple objects, text, watermark, thin parts, cropped, blurry'
# Asking for a picture of a LEGO model gives shapes that survive the conversion better than a smooth figurine does: thick
# legs, a separate head, large eyes (better on 6 of 9 requests with the same seed, worse on 2, see FEJLESZTESEK.md).
STYLE = ('Studio photo of a LEGO model, about 20 studs long, built only from large standard LEGO bricks with visible '
         'studs and straight blocky steps. The model shows')
# Appended to every caption. Without a ground there is no shadow, which would become part of the 3D model;
# the background must have a colour the object does not have, or white walls cannot be told from it.
VIEW = ('Matte flat colors, every brick is opaque, also the windows. The model has no base plate. The object is level and upright, seen from a three-quarter angle slightly above, '
        'fully visible and centered. It floats in empty space in front of a perfectly uniform plain {0} background '
        'like a product cutout: there is no ground and no floor under it, it touches nothing and casts no shadow '
        'anywhere, the space below and between its parts is plain {0} too. Soft even light, no text, nothing else in '
        'the picture.')
TRANSLATE = '''Translate the name of an object to English. The input can be in any language, often Hungarian. Compound words have their own meaning: translate the whole word, not its parts. Keep every color and detail, add nothing. If it is English already, repeat it. A Hungarian-English dictionary program suggests a translation: for Hungarian input it is usually right, for other languages ignore it. Use the singular unless a number is given. Output only the translation.'''
# What makes an object recognizable depends on its kind. The writer gets only the rule of that kind: with all of them in
# one prompt a sailboat got legs, a car a tail and a rocking chair wheels.
KINDS = {
    'mammal': 'first what only this animal has, such as a trunk, a mane, horns or long ears, very large; then a short body, not longer than it is high, four separate thick legs with clear gaps between them, a big head turned forward, the typical ears and muzzle, two large black eyes and a large black nose, a thick tail held away from the body',
    'bird': 'exactly two thick legs, a clear beak, two large black eyes, folded wings, a short tail, no ears',
    'creature': 'the typical body of this animal with only the limbs, fins, wings or shell it has in real life, two large black eyes',
    'person': 'a big head with two large black eyes, arms away from the body, the typical clothes, two thick legs',
    'building': 'thick walls, the typical roof (for a house a steep gable roof overhanging the walls), a large door and large windows of one dark color such as blue or dark brown, never of the same color as the walls',
    'vehicle': 'big wheels standing out from the body, always black even if the vehicle has one color, a distinct cabin, light blue windows',
    'aircraft': 'a thick body, two wide wings, a tail with fins, light blue windows',
    'helicopter': 'a thick round cabin with light blue windows, a large thick rotor on top, a thick tail boom, two landing skids',
    'boat': 'a wide hull with a pointed bow, and its typical cabin, mast or thick sail; no wheels, no legs',
    'plant': 'a thick trunk or stem and a full crown, without ground, grass or pot',
    'object': 'its own typical parts',
}
KIND = '''Which kind is the object the user names? Answer with one word of this list:
mammal (cat, horse, elephant), bird (duck, owl, chicken), creature (fish, frog, turtle, insect, snake, dragon, dinosaur), person (man, pirate, angel), building (house, castle, tower, bridge), vehicle (car, bus, train, tractor), aircraft (airplane, jet), helicopter, boat (sailboat, ship), plant (tree, flower, cactus, mushroom), object (everything else: furniture, tools, food, toys, robots, snowmen, rockets, musical instruments).'''
SYSTEM = '''You write captions for an image model. The picture will be turned into a small model about 20 cells long, so the object must be instantly recognizable from its silhouette alone.
Output only the caption, one paragraph, 35 to 70 words, English only.
Start with "A single" and the object. Describe only the object: not the background, the light or the camera. Never write the words brick, block, toy or LEGO.
Proportions: compact and stocky like a collectible figurine, short in length and large in height, with the typical features enlarged. Say so in the caption.
Colors: if the user names one color for the object, the whole object has that color; only small features have another color. If the user gives colors to parts, use exactly those. Never add another large colored area. If the user names no color, choose typical real-life solid colors, name each of them, and make the main parts clearly different.
Name the 3 to 6 parts that make this very object recognizable, slightly exaggerated, and only parts it has in real life: {0}.
All parts are thick and solid, nothing thin, no whiskers, no tiny details.'''


BACKGROUNDS = [('white', r'white|snow|ivory|cream|beige|silver|gr[ae]y|pale|light|glass|metal'),
               ('light green', r'green|mint|teal|turquoise|lime'), ('light pink', r'pink|magenta|purple|rose'),
               ('light blue', '')]  # the first one whose words the caption does not contain


def background_for(caption: str) -> str:
    return next(name for name, words in BACKGROUNDS if not words or not re.search(rf'\b({words})', caption.lower()))


def picture_caption(description: str) -> str:
    return f'{STYLE} {description[:1].lower()}{description[1:]} {VIEW.format(background_for(description))}'


@functools.cache
def _dictionary():
    from transformers import MarianMTModel, MarianTokenizer
    name = 'Helsinki-NLP/opus-mt-hu-en'
    return MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name)


def forget_dictionary():
    _dictionary.cache_clear()


def translate_hu_en(text: str) -> str:
    """Small Hungarian-English translation model on the CPU."""
    tokenizer, model = _dictionary()
    tokens = tokenizer([text], return_tensors='pt', truncation=True, max_length=256)
    return tokenizer.decode(model.generate(**tokens, num_beams=4, max_new_tokens=128)[0], skip_special_tokens=True)


class Writer:
    def __init__(self, device='cuda'):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(REPO, revision=REVISION, dtype=torch.bfloat16,
                                                          device_map={'': device}).eval()

    def _tokens(self, messages, thinking):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=thinking)
        return self.tokenizer(text, return_tensors='pt').to(self.model.device)

    @torch.inference_mode()
    def describe(self, request: str, max_new_tokens=160) -> str:
        """English request -> description of the object. Always the same answer for the same request. `kind` (of KINDS) is
        set as well."""
        self.kind = self._answer(KIND, request, 5).lower().strip('". ')
        return self._answer(SYSTEM.format(KINDS.get(self.kind, KINDS['object'])), request, max_new_tokens)

    def translate(self, request: str) -> str:
        """Request in any language -> English. A step of its own: in one step with the description, "hóember" (snowman)
        became a blue human figure. The language model knows many languages but not the rare Hungarian words ("hintaszék",
        rocking chair, became "fire escape"); the small translation model knows those."""
        return self._answer(TRANSLATE, f'{request}\nDictionary suggestion: {translate_hu_en(request)}', 60)

    def _answer(self, system, request, max_new_tokens):
        tokens = self._tokens([dict(role='system', content=system), dict(role='user', content=request)], False)
        out = self.model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.tokenizer.decode(out[0, tokens['input_ids'].shape[1]:], skip_special_tokens=True)
        return ' '.join(text.split())

    @torch.inference_mode()
    def encode(self, text: str) -> torch.Tensor:
        """(1, tokens, 4096) features for MOSS-Image, with the chat frame it was trained with."""
        tokens = self._tokens([dict(role='user', content=text)], True)
        return self.model.model(**tokens, use_cache=False).last_hidden_state.clone()
