import ast
import sys

try:
    with open('HybridInference_08.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print("语法检查通过")
except SyntaxError as e:
    print(f"语法错误: 行 {e.lineno}, {e.msg}")
    print(f"错误行内容: {e.text}")