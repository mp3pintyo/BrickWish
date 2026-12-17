<p align="center">
  <img src="assets/header.webp" alt="BrickWish: a house, a duck, a snowman, a sailboat, a tree and a car built from bricks">
</p>

<p align="center">
  Type a wish in any language and get a stable, coloured brick model with a step-by-step building guide.<br>
  It uses only official LEGO parts, in colours they were really made in.<br>
  Everything runs on your own graphics card.
</p>

<p align="center">
  <b><a href="https://mp3pintyo.github.io/BrickWish/">See it build a duck, a rocket or a blue elephant, brick by brick</a></b>
</p>

<p align="center">
  <b>Built with</b><br>
  <a href="https://github.com/QwenLM"><img src="https://img.shields.io/badge/Qwen3.5-language%20model-615CED?style=for-the-badge" alt="Qwen3.5: language model"></a>
  <a href="https://github.com/OpenMOSS/MOSS-Image"><img src="https://img.shields.io/badge/MOSS--Image-picture-E4572E?style=for-the-badge" alt="MOSS-Image: picture"></a>
  <a href="https://github.com/microsoft/TRELLIS.2"><img src="https://img.shields.io/badge/TRELLIS.2-3D%20model-0078D4?style=for-the-badge" alt="TRELLIS.2: 3D model"></a>
  <a href="https://github.com/facebookresearch/dinov3"><img src="https://img.shields.io/badge/DINOv3-image%20features-0668E1?style=for-the-badge&logo=meta&logoColor=white" alt="DINOv3: image features"></a>
  <br>
  <a href="https://github.com/ERGO-Code/HiGHS"><img src="https://img.shields.io/badge/HiGHS-physics-15803D?style=for-the-badge" alt="HiGHS: physics"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/mrdoob/three.js"><img src="https://img.shields.io/badge/three.js-viewer-1B2A34?style=for-the-badge&logo=threedotjs&logoColor=white" alt="three.js: viewer"></a>
  <a href="https://www.ldraw.org"><img src="https://img.shields.io/badge/LDraw-export-F2A900?style=for-the-badge" alt="LDraw: export"></a>
</p>

<p align="center">
  <b>Inspired by</b><br>
  <a href="https://github.com/AvaLovelace1/BrickGPT"><img src="https://img.shields.io/badge/BrickGPT-code-C91A09?style=for-the-badge&logo=github&logoColor=white" alt="BrickGPT: code"></a>
  <a href="https://arxiv.org/abs/2505.05469"><img src="https://img.shields.io/badge/BrickGPT-paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="BrickGPT: paper"></a>
  <a href="https://github.com/xjtunzy/BrickAnything"><img src="https://img.shields.io/badge/BrickAnything-3D%20to%20bricks-7C3AED?style=for-the-badge&logo=github&logoColor=white" alt="BrickAnything: 3D to bricks"></a>
  <a href="https://github.com/miniHuiHui/STABLE"><img src="https://img.shields.io/badge/STABLE-point%20clouds%20to%20bricks-0F766E?style=for-the-badge&logo=github&logoColor=white" alt="STABLE: point clouds to bricks"></a>
  <br>
  <a href="https://huggingface.co/datasets/AvaLovelace/StableText2Brick"><img src="https://img.shields.io/badge/StableText2Brick-dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="StableText2Brick: dataset"></a>
  <a href="https://objaverse.allenai.org"><img src="https://img.shields.io/badge/Objaverse-3D%20models-265ED4?style=for-the-badge" alt="Objaverse: 3D models"></a>
  <a href="https://github.com/lovisdotio/cloud-lab"><img src="https://img.shields.io/badge/cloud--lab-clouds-7BA7C7?style=for-the-badge&logo=github&logoColor=white" alt="cloud-lab: clouds"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-15803d" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Windows-native-0078D4" alt="Runs natively on Windows">
  <a href="FEJLESZTESEK.md"><img src="https://img.shields.io/badge/fejleszt%C3%A9si%20napl%C3%B3-magyarul-477050" alt="Development log in Hungarian"></a>
</p>

## What it makes

![Six requests with the picture the program drew and the brick model it built](assets/examples.webp)

These are unedited results. The Hungarian requests mean "white house with a red roof", "snowman" and "sailboat", the German one
"a red car". All eleven models on the
[project page](https://mp3pintyo.github.io/BrickWish/) were physically stable on the first attempt.

Every part exists, and exists in the colour it is used in: bricks, plates where the shape needs them, rows of slopes on a roof, windows
with glass. The parts list can be saved as a wanted list for [BrickLink](https://www.bricklink.com).

Vehicles drive on real wheels:

![A pickup truck, a school bus, a police car and a van, each standing on four standard wheels with tyres](assets/wheels.webp)

The wheels are ordinary parts without any Technic: they are pushed onto the pin of a 2 × 2 brick
([6232](https://www.bricklink.com/v2/catalog/catalogitem.page?P=6232)) and turn freely. If no clear pairs of wheels can be found on
the model, as on a tractor with large and small wheels, they are built from bricks.

## How it works

1. **Understand.** Qwen3.5-9B (4-bit) translates the request to English and describes a compact, buildable version of the object.
2. **Draw.** MOSS-Image draws it as a brick model in front of a plain background, which is then cut away.
3. **Turn into 3D.** TRELLIS.2 turns the picture into a coloured 3D model.
4. **Build.** The 3D model is divided into official parts, at most 20 studs long, wide and high. Sloping planes become roofs made of slopes, and
   glass becomes windows. Eyes, buttons and other small details get a part of their own.
5. **Check.** A physics model solved with HiGHS confirms that the structure holds together and stands up, and that a vehicle also holds while it stands on its wheels.

The picture and 3D steps are written in plain PyTorch inside this project. You need no ComfyUI, no compiled extensions and
no paid solver licence.

## The web interface

![The web interface with a finished model, its parts list and the picture it was made from](assets/web-ui.webp)

Turn the model around, step through the build, see the parts for each step, or colour the bricks by physical load.
The interface and the printed guide are in English or Hungarian: they follow your browser, and EN / HU at the top switches
them. Requests can be in any language.

![The cover and two pages of the printable building guide](assets/guide.webp)

The building guide can be printed or saved as a PDF. It orders the bricks so that every step can really be built, and
warns you when a part has to be held for a moment.

Two more files can be saved: a wanted list to paste into BrickLink (Want, then Upload), and an LDraw file, already divided into steps, for
[Stud.io](https://www.bricklink.com/v3/studio/download.page), LeoCAD or LPub3D.

## Install

You need an NVIDIA graphics card with about 10 GB of free memory, about 27 GB of disk space for the models, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). It is developed and tested on Windows 11 with an RTX 3090.

```
git clone https://github.com/mp3pintyo/BrickWish.git
cd BrickWish
uv sync
uv run brickwish
```

Then open <http://127.0.0.1:7860>. The first request downloads the models from Hugging Face. After that, a model takes 60 to
100 seconds on an RTX 3090, and the first one after a start a little longer.

Nothing stays on the graphics card between requests. Whatever else is still loaded is dropped after 10 idle minutes;
change this with `--idle-minutes 30`, or turn it off with `--idle-minutes 0`.

## Command line

```
uv run brickwish-build "a white house with a red roof" --out house        # text to bricks
uv run python -m brickwish.mesh_to_bricks model.glb --out model.json      # any 3D model to bricks
uv run python -m brickwish.bricklink house.json                           # its parts as a wanted list for BrickLink
```

With `--no-wheels`, `brickwish-build` makes the wheels of vehicles from bricks.

<details>
<summary><b>The other way: a language model that writes the bricks directly</b></summary>

The project started here. A small language model fine-tuned from Qwen3-0.6B writes one token per brick, in English or
Hungarian, and usually finishes within seconds. Its shapes are much harder to recognise than those of the picture
route, so it is no longer the default. The code for training and evaluation is in [tools](tools); the trained weights are not
published. To use your own, start with `uv run brickwish --model path/to/model`, or put them in a folder named by the
`BRICKWISH_MODELS_DIR` variable.

The original [BrickGPT model](https://huggingface.co/AvaLovelace/BrickGPT) can also be selected in the interface. It is based
on Llama 3.2, so you need to request access to `meta-llama/Llama-3.2-1B-Instruct` and set `HF_TOKEN`.

Measurements and the lessons learned are in the [development log](FEJLESZTESEK.md) (in Hungarian).
</details>

## Limits

- The longest side is 20 studs, so whiskers, spokes and other thin parts disappear.
- It builds one object at a time, not a scene.
- The wanted list asks for parts that were made, but not all of them are on sale at any moment.
- All wheels of a vehicle are the same size, and they do not steer. Trains, tractors and bicycles keep wheels made of bricks.
- Rare words can be mistranslated. The interface shows the picture and the English wording, so you can spot it and rephrase.

## Tests

```
uv run pytest
```

Tests that need model weights are skipped when the weights are not on your machine.

## Credits and licences

BrickWish is released under the [MIT License](LICENSE). It grew out of
[BrickGPT](https://github.com/AvaLovelace1/BrickGPT) by Ava Pun, Kangle Deng, Ruixuan Liu, Deva Ramanan, Changliu Liu and
Jun-Yan Zhu (Carnegie Mellon University, ICCV 2025), and still contains parts of its code: the brick structure, the stability
model and the first language model decoder.

Two papers helped us decide to build from a 3D shape instead of letting a language model invent one:
[BrickAnything](https://github.com/xjtunzy/BrickAnything) ([paper](https://arxiv.org/abs/2605.26182)) and
[STABLE](https://github.com/miniHuiHui/STABLE) ([paper](https://arxiv.org/abs/2605.06947)). BrickWish uses none of their code,
models or data.

| Part | Used for | Licence |
|---|---|---|
| [BrickGPT](https://github.com/AvaLovelace1/BrickGPT) | brick structure, stability model | MIT |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | translation, description, text features | Apache-2.0 |
| [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | picture | Apache-2.0 |
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) | 3D model | MIT |
| [DINOv3](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) | picture features for TRELLIS.2 | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) |
| [opus-mt-hu-en](https://huggingface.co/Helsinki-NLP/opus-mt-hu-en) | Hungarian dictionary | Apache-2.0 |
| [three.js](https://github.com/mrdoob/three.js) | 3D viewer | MIT |
| [Chivo](https://github.com/Omnibus-Type/Chivo) | typeface | OFL-1.1 |
| [cloud-lab](https://github.com/lovisdotio/cloud-lab) | clouds of the [development log page](showcase) | MIT |

The models are downloaded from their own pages and keep their own licences. Full licence texts of the included code are in
[licenses](licenses). The header picture was arranged with an image model from renders of real BrickWish results; all other
pictures are direct output of the program.

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this project.

If you use the stability model or the language model in research, please cite the original paper:

```bibtex
@inproceedings{pun2025brickgpt,
    title     = {Generating Physically Stable and Buildable Brick Structures from Text},
    author    = {Pun, Ava and Deng, Kangle and Liu, Ruixuan and Ramanan, Deva and Liu, Changliu and Zhu, Jun-Yan},
    booktitle = {ICCV},
    year      = {2025}
}
```
