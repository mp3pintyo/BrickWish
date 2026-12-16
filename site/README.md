# Project page

<https://mp3pintyo.github.io/BrickWish/>, in English and Hungarian. Plain HTML, CSS and JavaScript modules with three.js; there
is nothing to build. Every push to `main` that changes `site/` or `showcase/` publishes it (`.github/workflows/pages.yml`).
The development log in `showcase/` becomes `/devlog/`.

Try it locally: `python -m http.server 8000 -d site`, then open <http://127.0.0.1:8000>.

| To change | Look in |
|---|---|
| texts, both languages | `js/strings.js` (the English text is also in `index.html`) |
| table colour of each model | `js/theme.js` |
| type, spacing, colours | `style.css` |
| cameras, light, movement | `js/stage.js` (`SHOTS` at the top) |
| parts on the table, key bricks | `js/layout.js` |
| scrolling, buttons, language | `js/main.js` |

Useful addresses: `?lang=hu`, `?model=rocket`, `?u=1.5` (freezes the story halfway between the second and the third stop).

## The models

They are unedited results of the program for the requests listed in `tools/make_site_models.py`, all with seed 42. To add one,
put a request there, then:

```
uv run python tools/make_site_models.py build      # NVIDIA card, 1-2 minutes per model and the check of every building step
uv run --with fast-simplification --with scikit-image python tools/make_site_models.py pack
uv run --with playwright python tools/make_site_pictures.py      # the still picture and the one for shared links
uv run --with playwright python tools/make_ui_pictures.py        # the program and its guide, English and Hungarian
```

`build` and `pack` take ids to do only some of them, for example `pack car`. Vehicles get real wheels, as in the program: their data
has a `wheels` list, and the page treats them as parts that go on in the last step.

## The idea

The page behaves like a building guide for the wish you pick. One model goes through everything the program does: drawing, 3D
shape, bricks, parts on the table, building step by step, and the test, where the reader pulls bricks out of it. All
numbers, parts and steps come from the model's own data. The smallest set of key bricks is calculated in the browser.
