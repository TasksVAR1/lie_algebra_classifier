"""
Модуль интерфейса командной строки (CLI).
Обеспечивает:
  - Загрузку конфигурации из файла
  - Вывод таблицы коммутаторов
  - Проверку тождества Якоби
  - Анализ орбиты в заданной точке
  - Пакетный перебор подслучаев и семейств R-W
"""

import argparse
import sys
from sympy import symbols, sympify

from core.parser import (
    load_from_json, parse_config,
    z1, z2, z3, z4
)
from core.lie_algebra import LieAlgebra
from core.orbit_analyzer import OrbitAnalyzer
from core.batch_processor import BatchProcessor, BUILTIN_SUBCASES


def _color(text, code):
    """ANSI-цвет для терминала."""
    return f"\033[{code}m{text}\033[0m"

GREEN   = lambda s: _color(s, '92')
RED     = lambda s: _color(s, '91')
YELLOW  = lambda s: _color(s, '93')
CYAN    = lambda s: _color(s, '96')
BOLD    = lambda s: _color(s, '1')
DIM     = lambda s: _color(s, '2')


def print_header():
    print()
    print(BOLD(CYAN("=" * 62)))
    print(BOLD(CYAN("   Классификатор Алгебр Ли  |  Скобка Ли  |  Орбиты")))
    print(BOLD(CYAN("=" * 62)))
    print()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Классификация и анализ алгебр Ли",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python main.py --file algebra.json --jacobi --table
  python main.py --file algebra.json --orbit "1,1j,0,0.5j"
  python main.py --subcase 1.1 --jacobi
  python main.py --batch-subcases
  python main.py --batch-rw
        """
    )

    # Источник алгебры
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--file', metavar='PATH',
                     help='JSON-файл с конфигурацией алгебры')
    src.add_argument('--subcase', metavar='N',
                     choices=['1.1', '1.2', '1.3', '2'],
                     help='Встроенный подслучай: 1.1, 1.2, 1.3, 2')

    # Действия
    parser.add_argument('--jacobi', action='store_true',
                        help='Проверить тождество Якоби')
    parser.add_argument('--table', action='store_true',
                        help='Вывести таблицу коммутаторов')
    parser.add_argument('--constants', action='store_true',
                        help='Вычислить структурные константы')
    parser.add_argument('--orbit', metavar='z1,z2,z3,z4',
                        help='Анализ орбиты в точке (через запятую, например 1,1j,0,0.5j)')
    parser.add_argument('--levi', action='store_true',
                        help='Вычислить форму Леви (требует --orbit)')

    # Пакетная обработка
    parser.add_argument('--batch-subcases', action='store_true',
                        help='Пакетный анализ всех встроенных подслучаев')
    parser.add_argument('--batch-rw', action='store_true',
                        help='Пакетный анализ семейств R-W')

    return parser


def load_algebra_from_args(args) -> LieAlgebra:
    """Загружает алгебру из аргументов командной строки."""
    if args.file:
        config = load_from_json(args.file)
        mode, name, data = parse_config(config)
        if mode == 'fields':
            return LieAlgebra(data, name=name)
        else:
            print(RED("Режим структурных констант в CLI пока поддерживается "
                      "только через --batch-rw"))
            sys.exit(1)

    elif args.subcase:
        key_map = {
            '1.1': 'subcase_1_1',
            '1.2': 'subcase_1_2',
            '1.3': 'subcase_1_3',
            '2':   'subcase_2_general',
        }
        key = key_map[args.subcase]
        sc = BUILTIN_SUBCASES[key]
        return LieAlgebra(sc['fields'], name=sc['name'])

    return None


def parse_point(point_str: str) -> dict:
    """Разбирает строку точки '1,1j,0,0.5j' в словарь."""
    coords = [z1, z2, z3, z4]
    parts = point_str.split(',')
    if len(parts) != 4:
        raise ValueError(f"Точка должна иметь 4 координаты, получено {len(parts)}")
    point = {}
    for i, p in enumerate(parts):
        try:
            val = complex(eval(p.strip()))
            point[coords[i]] = val
        except Exception:
            raise ValueError(f"Не удалось разобрать координату: '{p}'")
    return point


def cmd_jacobi(algebra: LieAlgebra):
    print(BOLD(CYAN(f"\n── Тождество Якоби: {algebra.name} ──")))
    print("Вычисление...", end='\r')
    result = algebra.check_jacobi_all()
    n = algebra.dim
    total = n * (n-1) * (n-2) // 6

    if result['passed']:
        print(GREEN(f"✓  Тождество Якоби выполнено для всех {total} троек."))
    else:
        print(RED(f"✗  Нарушения обнаружены!"))
        for triple in result['violations']:
            print(YELLOW(f"   J({triple[0]},{triple[1]},{triple[2]}) ≠ 0"))
        print(DIM(f"   Всего нарушений: {len(result['violations'])} из {total}"))


def cmd_table(algebra: LieAlgebra):
    print(BOLD(CYAN(f"\n── Таблица коммутаторов: {algebra.name} ──")))
    print(DIM("Вычисление..."))
    n = algebra.dim

    # Заголовок
    header = "       " + "  ".join(f"{'e'+str(j+1):>12}" for j in range(n))
    print(header)
    print(DIM("─" * len(header)))

    for i in range(n):
        row_parts = [BOLD(f"e{i+1:<5}")]
        for j in range(n):
            b = algebra.bracket(i, j)
            non_zero = [k for k in range(4) if b[k] != 0]
            if not non_zero:
                row_parts.append(DIM("           0"))
            else:
                # Краткое представление
                short = "+".join(
                    f"({b[k]})∂{k+1}" for k in non_zero
                )[:12]
                row_parts.append(CYAN(f"{short:>12}"))
        print("  ".join(row_parts))


def cmd_constants(algebra: LieAlgebra):
    print(BOLD(CYAN(f"\n── Структурные константы: {algebra.name} ──")))
    print(DIM("Вычисление..."))
    try:
        C = algebra.compute_structure_constants()
        n = algebra.dim
        found = False
        for k in range(n):
            for i in range(n):
                for j in range(i+1, n):
                    if C[k][i][j] != 0:
                        print(f"  C^{k+1}_{{{i+1}{j+1}}} = {CYAN(str(C[k][i][j]))}")
                        found = True
        if not found:
            print(DIM("  Все структурные константы равны нулю."))
    except Exception as ex:
        print(RED(f"Ошибка: {ex}"))


def cmd_orbit(algebra: LieAlgebra, point_str: str, do_levi=False):
    print(BOLD(CYAN(f"\n── Анализ орбиты: {algebra.name} ──")))
    try:
        point = parse_point(point_str)
    except ValueError as ex:
        print(RED(f"Ошибка разбора точки: {ex}"))
        return

    print(f"Точка: {', '.join(f'{k}={v}' for k, v in point.items())}")
    analyzer = OrbitAnalyzer(algebra)
    report = analyzer.analyze_point(point)
    print(analyzer.format_report(report))

    if do_levi:
        levi = analyzer.levi_nondegeneracy(point)
        print(BOLD(CYAN("\n── Форма Леви ──")))
        L = levi.get('levi_matrix')
        if L:
            print(f"Матрица Леви:\n{L}")
        rank = levi.get('levi_rank')
        sig = levi.get('levi_signature')
        nd = levi.get('is_nondegenerate')
        print(f"Ранг: {rank}  |  Сигнатура: {sig}")
        status = (GREEN("✓ Невырожденная") if nd
                  else (RED("✗ Вырожденная") if nd is False else "Н/Д"))
        print(f"Статус: {status}")


def cmd_batch_subcases():
    print(BOLD(CYAN("\n── Пакетный анализ встроенных подслучаев ──")))
    bp = BatchProcessor()

    def progress(cur, tot, name):
        print(DIM(f"  [{cur+1}/{tot}] {name}"))

    results = bp.analyze_all_subcases(progress_callback=progress)
    print()
    print(bp.format_batch_results(results))


def cmd_batch_rw():
    print(BOLD(CYAN("\n── Пакетный анализ семейств R-W ──")))
    bp = BatchProcessor()

    def progress(cur, tot, name):
        print(DIM(f"  [{cur+1}/{tot}] {name}"))

    results = bp.analyze_all_rw(progress_callback=progress)
    print()
    print(bp.format_batch_results(results))


def run_cli(argv=None):
    print_header()
    parser = build_parser()
    args = parser.parse_args(argv)

    # Пакетные операции не требуют загрузки конкретной алгебры
    if args.batch_subcases:
        cmd_batch_subcases()
        return
    if args.batch_rw:
        cmd_batch_rw()
        return

    # Загрузка алгебры
    if not args.file and not args.subcase:
        parser.print_help()
        print(YELLOW("\nУкажите --file или --subcase, или --batch-subcases/--batch-rw"))
        sys.exit(0)

    print(DIM("Загрузка алгебры..."))
    algebra = load_algebra_from_args(args)

    if algebra is None:
        print(RED("Не удалось загрузить алгебру."))
        sys.exit(1)

    print(GREEN(f"✓  Загружена: {algebra.name}  (dim={algebra.dim})"))

    # Выполнение запрошенных действий
    if args.jacobi:
        cmd_jacobi(algebra)

    if args.table:
        cmd_table(algebra)

    if args.constants:
        cmd_constants(algebra)

    if args.orbit:
        cmd_orbit(algebra, args.orbit, do_levi=args.levi)

    if not any([args.jacobi, args.table, args.constants, args.orbit]):
        print(DIM("\nНет действий. Используйте --jacobi, --table, --orbit и др."))

    print()
