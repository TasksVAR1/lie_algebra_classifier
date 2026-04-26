"""
Модуль синтаксического анализатора (Parser).
Преобразует входные данные во внутренние структуры данных Python.
Поддерживает два формата ввода:
  1. Векторные поля e_i = (f1, f2, f3, f4) с выражениями в SymPy.
  2. Таблица структурных констант C^k_{ij}.
"""

import json
import re
from sympy import symbols, sympify, Matrix, zeros
from sympy import I as sympy_I


# Координаты пространства C^4
z1, z2, z3, z4 = symbols('z1 z2 z3 z4')
COORD_SYMBOLS = {'z1': z1, 'z2': z2, 'z3': z3, 'z4': z4}


def parse_vector_field_string(expr_str: str):
    """
    Разбирает строку вида '(f1, f2, f3, f4)' в список символьных выражений.
    Пример: '(1, 0, 0, -z2)' -> [1, 0, 0, -z2]
    """
    expr_str = expr_str.strip()
    # Убираем внешние скобки
    if expr_str.startswith('(') and expr_str.endswith(')'):
        expr_str = expr_str[1:-1]

    components = _split_components(expr_str)
    result = []
    for comp in components:
        comp = comp.strip()
        try:
            expr = sympify(comp, locals=COORD_SYMBOLS)
            result.append(expr)
        except Exception as e:
            raise ValueError(f"Не удалось разобрать компонент '{comp}': {e}")

    if len(result) != 4:
        raise ValueError(
            f"Векторное поле должно иметь 4 компоненты, получено {len(result)}: {result}"
        )
    return result


def _split_components(s: str):
    """
    Разбивает строку компонентов с учётом вложенных скобок.
    """
    parts = []
    depth = 0
    current = []
    for ch in s:
        if ch in '([{':
            depth += 1
            current.append(ch)
        elif ch in ')]}':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        parts.append(''.join(current).strip())
    return parts


def parse_fields_from_dict(data: dict) -> list:
    """
    Разбирает поля из словаря формата:
    {
        "e1": "(1, 0, 0, -z2)",
        "e2": "(A2, B2, C2, -z3 - B2*z1 + D2)",
        ...
    }
    Возвращает список из 4-компонентных символьных векторов.
    """
    fields = []
    for key in sorted(data.keys()):
        field_str = data[key]
        components = parse_vector_field_string(field_str)
        fields.append(components)
    return fields


def parse_structure_constants(data: dict, dim: int) -> list:
    """
    Разбирает таблицу структурных констант из словаря.
    Формат данных:
    {
        "dim": 7,
        "constants": {
            "1,2,3": "1",   # C^3_{12} = 1
            "1,3,5": "-1",
            ...
        }
    }
    Возвращает трёхмерный список C[k][i][j] (индексы с 0).
    """
    n = dim
    C = [[[sympify(0) for _ in range(n)] for _ in range(n)] for _ in range(n)]

    constants = data.get('constants', {})
    for key, val in constants.items():
        parts = key.split(',')
        if len(parts) != 3:
            raise ValueError(f"Ключ '{key}' должен иметь формат 'i,j,k'")
        i, j, k = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2]) - 1
        value = sympify(val)
        C[k][i][j] = value
        C[k][j][i] = -value  # антисимметрия

    return C


def load_from_json(filepath: str) -> dict:
    """
    Загружает конфигурацию алгебры Ли из JSON-файла.
    Возвращает словарь с ключами 'mode', 'name', 'fields' или 'constants'.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def parse_config(config: dict):
    """
    Разбирает конфигурационный словарь.
    Возвращает (mode, name, fields_or_constants).
    mode: 'fields' или 'constants'
    """
    mode = config.get('mode', 'fields')
    name = config.get('name', 'Unnamed Algebra')

    if mode == 'fields':
        fields_data = config.get('fields', {})
        fields = parse_fields_from_dict(fields_data)
        return mode, name, fields

    elif mode == 'constants':
        dim = config.get('dim', 7)
        constants_data = config
        C = parse_structure_constants(constants_data, dim)
        return mode, name, C

    else:
        raise ValueError(f"Неизвестный режим: '{mode}'. Ожидается 'fields' или 'constants'.")
