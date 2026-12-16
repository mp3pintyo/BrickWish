"""The interface texts (webui/static/i18n.js) are complete in both languages."""
import re

import pytest

from brickwish.webui.server import _STAGE_SPAN, STATIC

SOURCE = (STATIC / 'i18n.js').read_text(encoding='utf-8')


def keys(lang: str) -> list[str]:
    block = re.search(rf'^  {lang}: {{\n(.*?)^  }},\n', SOURCE, re.S | re.M).group(1)
    return re.findall(r"(?:^ {4}|, )(\w+): (?=['`\[]|d =>)", block, re.M)


def test_languages_have_the_same_texts():
    assert len(keys('en')) > 80
    assert keys('en') == keys('hu')


@pytest.mark.parametrize('file', ['index.html', 'guide.html', 'app.js'])
def test_used_texts_exist(file):
    text = (STATIC / file).read_text(encoding='utf-8')
    used = set(re.findall(r'data-t(?:-[a-z-]+)?="(\w+)"', text)) | set(re.findall(r"\b(?:t|setStatus)\('(\w+)'", text))
    assert used and used <= set(keys('en'))


def test_stages_have_texts():
    app = (STATIC / 'app.js').read_text(encoding='utf-8')
    stages = dict(re.findall(r"(\w+): '(stage\w+)'", app))
    assert set(_STAGE_SPAN) | {'load', 'generate'} == set(stages)
    assert set(stages.values()) <= set(keys('en'))
