"""Convert the document's literal content into grouped, editable Markdown."""
import ast
import json
from pathlib import Path

source = Path(__file__).with_name('build_api_document.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
pages = [[]]
for node in tree.body:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        continue
    call = node.value
    if not isinstance(call.func, ast.Name) or call.func.id not in {'p', 'page', 'heading', 'table', 'code'}:
        continue
    name = call.func.id
    args = [ast.literal_eval(arg) for arg in call.args]
    if name == 'page':
        pages.append([])
    else:
        pages[-1].append((name, args))

def prose(value):
    return (str(value).replace('<b>', '**').replace('</b>', '**')
        .replace('详见第4页', '详见下文空气质量和气象参数说明')
        .replace('见第8页', '见下文“坐标和距离政策”')
        .replace('参见第6～8页', '参见接口一的响应参数、网格元数据及响应示例')
        .replace('详见本页下方', '详见请求参数说明中的“坐标和距离政策”'))

def cell(value):
    return prose(value).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '\\|').replace('\n', '<br>')

def render(records, level=4):
    out = []
    for name, args in records:
        if name == 'heading':
            out.append('#' * level + ' ' + args[0])
        elif name == 'p':
            text = prose(args[0])
            if len(args) > 1 and args[1] == 'title':
                text = '# ' + text
            out.append(text)
        elif name == 'table':
            headers, rows = args[:2]
            out.append('\n'.join([
                '| ' + ' | '.join(cell(x) for x in headers) + ' |',
                '| ' + ' | '.join('---' for _ in headers) + ' |',
                *['| ' + ' | '.join(cell(x) for x in row) + ' |' for row in rows],
            ]))
        elif name == 'code':
            text = args[0].strip('\n')
            language = 'json' if text.startswith('{') else 'bash' if text.startswith('curl') else 'java' if text.startswith('import java') else 'http'
            out.append('```' + language + '\n' + text + '\n```')
    return '\n\n'.join(out)

def section(title, content):
    return title + '\n\n' + content

# The PDF used page titles for navigation. Here each API owns one continuous section.
first = pages[1]
request_index = next(i for i, (name, args) in enumerate(first) if name == 'heading' and args[0] == '请求参数')
metadata = pages[7]
time_index = next(i for i, (name, args) in enumerate(metadata) if name == 'heading' and args[0] == '时间对齐')
parts = [render(pages[0], 2)]
parts.append(section('## 接口一　模型网格反演接口', render(first[:request_index], 3)))
parts.append(section('### 请求参数说明', render(first[request_index + 1:] + pages[2] + pages[3] + metadata[time_index:])))
parts.append(section('### 请求示例', render(pages[4])))
parts.append(section('### 响应参数说明', render(pages[5])))
parts.append(section('#### 网格元数据', render(metadata[:time_index])))
parts.append(section('### 响应示例', render(pages[6])))
parts.append(section('### 调用示例', render(pages[8])))
parts.append(section('## 接口二　三个JSON文件上传反演', render(pages[9], 3)))
parts.append(section('## 接口三　输入校验与就绪检查', render(pages[10], 3)))
parts.append(section('## 异常响应与后续需求变更说明', render(pages[11], 3)))
document = '\n\n'.join(parts) + '\n'
assert document.count('## 接口一') == 1
assert '第4页' not in document and '第8页' not in document and '第6～8页' not in document
assert document.count('```') == 18
print(json.dumps(document, ensure_ascii=False))
