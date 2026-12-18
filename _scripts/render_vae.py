"""Run python3 _scripts/render_vae.py to rebuild both VAE lectures from their Markdown sources."""
from pathlib import Path
import re
from html import escape
import io
import tokenize
import keyword

pages = Path(__file__).resolve().parents[1] / '_pages'
results = set()


def math(tex, display=False):
    tag = 'div' if display else 'span'
    return f'<{tag} class="tex">{escape(tex.strip())}</{tag}>'

def local_result(match):
    label, number = match.groups()
    return f'<a href="#result-{number}">{label}</a>' if label in results else label

def inline(text):
    # Shield math from Markdown punctuation, especially stars and underscores.
    parts = re.split(r'(\$[^$]+\$)', text)
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = math(part[1:-1])
            continue
        part = escape(part)
        part = re.sub(r'\[([^\]]+)\]\(((?:https?://|/|#)[^)]+)\)', r'<a href="\2">\1</a>', part)
        part = re.sub(r'`([^`]+)`', r'<code>\1</code>', part)
        part = re.sub(r'\b(Section (\d+(?:\.\d+)?))\b', r'<a href="#section-\2">\1</a>', part)
        part = re.sub(r'\b((?:Theorem|Lemma|Corollary) (\d+\.\d+))\b', local_result, part)
        parts[i] = part
    return re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', ''.join(parts))

def highlight(code):
    lines = code.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    result, cursor = [], 0
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        cls = {tokenize.COMMENT:'comment',tokenize.NUMBER:'number'}.get(tok.type)
        if keyword.iskeyword(tok.string):
            cls = 'keyword'
        if not cls:
            continue
        pos = starts[tok.start[0]-1]+tok.start[1]
        result.append(escape(code[cursor:pos]))
        result.append(f'<span class="{cls}">{escape(tok.string)}</span>')
        cursor = pos + len(tok.string)
    result.append(escape(code[cursor:]))
    return ''.join(result)

def algorithm(text):
    """Render a numbered algorithm, with indented steps and display continuations."""
    title, inputs, outputs, *steps = text.splitlines()
    number, caption = title.split('. ', 1)
    assert number.isdigit() and inputs.startswith('Input: ') and outputs.startswith('Output: ')
    rows = []
    for line in steps:
        step = line.lstrip()
        depth = len(line) - len(step)
        assert depth in (0, 2)
        if step.startswith('$$'):
            assert step.endswith('$$') and rows
            rows[-1] += math(step[2:-2], True)
        else:
            cls = ' class="nested"' if depth else ''
            rows.append(f'<li{cls}>'+inline(step))
    return (f'<figure class="algorithm" id="algorithm-{number}">'
            f'<figcaption><strong>Algorithm {number}</strong> {escape(caption)}</figcaption>'
            f'<p><strong>Input</strong> {inline(inputs[7:])}</p>'
            f'<p><strong>Output</strong> {inline(outputs[8:])}</p>'
            '<ol>'+''.join(row+'</li>' for row in rows)+'</ol></figure>')


def table(block):
    """Render a simple pipe table, keeping inline math in each cell."""
    header, separator, *rows = block.splitlines()
    def cells(line):
        return [cell.strip() for cell in line.strip('|').split('|')]
    headings = cells(header)
    assert len(cells(separator)) == len(headings) and rows
    assert all(re.fullmatch(r'-{3,}', cell) for cell in cells(separator))
    head = ''.join(f'<th scope="col">{inline(cell)}</th>' for cell in headings)
    body_rows = []
    for row in rows:
        values = cells(row)
        assert len(values) == len(headings)
        if len(headings) > 2:
            row = f'<th scope="row">{inline(values[0])}</th>'
            row += ''.join(f'<td data-label="{escape(label)}"><span>{inline(cell)}</span></td>'
                           for label, cell in zip(headings[1:], values[1:]))
        else:
            row = ''.join(f'<td>{inline(cell)}</td>' for cell in values)
        body_rows.append(f'<tr>{row}</tr>')
    style = ' class="comparison"' if len(headings) > 2 else ''
    return f'<table{style}><thead><tr>{head}</tr></thead><tbody>' + ''.join(body_rows) + '</tbody></table>'

def body(md):
    blocks = []
    for i, text in enumerate(re.split(r'(\$\$.*?\$\$|```(?:python|algorithm)\n.*?\n```)', md, flags=re.S)):
        if i % 2:
            if text.startswith('$$'):
                blocks.append(math(text[2:-2], True))
            elif text.startswith('```algorithm'):
                blocks.append(algorithm(text[len('```algorithm\n'):-4]))
            else:
                code = highlight(text[len('```python\n'):-4])
                blocks.append('<div class="snippet"><div>Python · PyTorch<button hidden type="button">Copy code</button></div>'
                              f'<pre tabindex="0"><code>{code}</code></pre></div>')
            continue
        for block in re.split(r'\n\s*\n', text.strip()):
            if not block: continue
            if block.startswith('<!-- figure: '):
                key, title, caption = block.removeprefix('<!-- figure: ').removesuffix(' -->').split(' | ')
                assert re.fullmatch('[a-z-]+', key)
                blocks.append(f'<figure class="illustration" id="{key}" aria-labelledby="{key}-title" hidden>'
                              f'<div class="fig-head"><strong id="{key}-title">{escape(title)}</strong></div>'
                              f'<div class="plot"></div><figcaption>{escape(caption)}</figcaption></figure>')
            elif image := re.fullmatch(r'!\[([^\]]*)\]\((/images/[\w.-]+)\)', block):
                blocks.append(f'<img class="diagram" src="{image[2]}" alt="{escape(image[1])}">')
            elif block.startswith('### '):
                number = re.match(r'(\d+\.\d+)\s', block[4:])
                anchor = f' id="section-{number[1]}"' if number else ''
                blocks.append(f'<h3{anchor}>'+inline(block[4:])+'</h3>')
            elif block.startswith('| '):
                blocks.append(table(block))
            elif block.startswith('1. ') and '\n2. ' in block:
                items = re.split(r'^\d+\. ', block, flags=re.M)[1:]
                blocks.append('<ol>'+''.join('<li>'+inline(item.strip())+'</li>' for item in items)+'</ol>')
            elif block.startswith('- '):
                blocks.append('<ul>'+''.join('<li>'+inline(line[2:])+'</li>' for line in block.splitlines())+'</ul>')
            else:
                cls = ' class="notation"' if block.startswith('**Notation.') else ''
                blocks.append(f'<p{cls}>'+inline(block)+'</p>')
    return '\n'.join(blocks)

def chapter(md):
    segments = re.split(r'^\*\*((?:Theorem|Lemma|Corollary) (\d+\.\d+)) \((.+?)\)\.\*\* ', md, flags=re.M)
    output = [body(segments[0])]
    for label, number, name, text in zip(*[iter(segments[1:])]*4):
        statement, proof = text.split('*Proof.*',1)
        proof, after = proof.split(r'$\square$',1)
        derivation = body(proof + r'$\square$')
        output.append(f'''<section class="result" id="result-{number}">
<h4><span>{escape(label)}</span> {escape(name)}</h4>
{body(statement)}
<details class="proof" id="proof-{number}">
<summary>Proof <span class="sr">of {escape(label)}</span></summary>
<div class="derivation">{derivation}</div>
</details>
</section>
{body(after)}''')
    return '\n'.join(output)

def render(filename, slug, excerpt, extra=''):
    source = (pages / filename).read_text(encoding='utf8').strip()
    title, rest = source.split('\n', 1)
    assert title.startswith('# ')
    title = title[2:]
    results.clear()
    results.update(re.findall(r'^\*\*((?:Theorem|Lemma|Corollary) \d+\.\d+)',source,re.M))
    toc, sections = [], []
    chapters = re.split(r'^(?:## (Part [IV]+\. .+)\n\n)?## (\d+)\. (.+)\n',rest,flags=re.M)
    assert not chapters[0].strip()
    for part, number, name, md in zip(*[iter(chapters[1:])]*4):
        assert int(number) == len(sections)+1
        anchor = 'section-'+number
        label = f'<strong class="part">{escape(part)}</strong>' if part else ''
        if label:
            toc.append(label)
        toc.append(f'<a href="#{anchor}"><span>{int(number):02}</span>{escape(name)}</a>')
        sections.append(f'<section class="chapter" id="{anchor}">{label}<h2><span>{number}.</span> {escape(name)}</h2>\n{chapter(md)}</section>')

    markup = '''---
layout: profile
title: "'''+title+'''"
permalink: /teaching/'''+slug+'''/
lecture: true'''+extra+'''
excerpt: "'''+excerpt+'''"
---
{% raw %}
<!-- Generated from '''+filename+''' by _scripts/render_vae.py -->
<div class="wrap reader">
  <aside class="guide" aria-label="Lecture navigation">
    <details class="contents" open>
      <summary>Contents</summary>
      <div>'''+'\n'.join(toc)+'''</div>
    </details>
    <div class="actions" hidden>
      <button type="button" id="proofs">Expand all proofs</button>
      <button type="button" id="print">Print</button>
    </div>
  </aside>
  <article class="notes">
'''+ '\n'.join(sections) + '''
  </article>
</div>
{% endraw %}
'''
    assert markup.count('class="illustration"') == source.count('<!-- figure: ')
    assert markup.count('class="proof"') == source.count('*Proof.*') == source.count(r'$\square$')
    assert markup.count('class="tex"') == (source.count('$')-source.count('$$'))//2
    assert markup.count('class="algorithm"') == source.count('```algorithm')
    assert markup.count('<pre ') == source.count('```python')
    (pages / (slug + '.html')).write_text(markup, encoding='utf8')


render('VAE_Tutorial.md', 'vae',
       'Three approaches to marginal likelihood lead to the VAE, with interactive examples, proofs and PyTorch code.')
render('Beyond_VAE.md', 'beyond-vae',
       'From rate and distortion to importance weighting, flows, hierarchical VAEs, discrete codes and representation autoencoders.',
       '\nadvanced_vae: true')
