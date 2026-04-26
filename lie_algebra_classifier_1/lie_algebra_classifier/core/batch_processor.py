"""
Модуль пакетной обработки (BatchProcessor).
Реализует автоматический перебор семейств алгебр и подслучаев.
Содержит встроенные подслучаи 1.1, 1.2, 1.3, 2.x из статьи
(базисные поля нильрадикала N5).
"""

from sympy import symbols, Function, sympify, Symbol, sqrt, I
from core.parser import z1, z2, z3, z4, COORD_SYMBOLS
from core.lie_algebra import LieAlgebra
from core.orbit_analyzer import OrbitAnalyzer

# Параметрические символы для подслучаев
A2, B1, B2, C1, C2, D1, D2 = symbols('A2 B1 B2 C1 C2 D1 D2')

# -----------------------------------------------------------------------
# Встроенные подслучаи из работы (подслучаи 1.1, 1.2, 1.3)
# -----------------------------------------------------------------------

BUILTIN_SUBCASES = {
    "subcase_1_1": {
        "name": "Подслучай 1.1 (a1(z1) ≠ 0)",
        "description": "e1=(1,0,0,-z2), e2=(A2,B2,C2,-z3-B2*z1+D2), e3=(0,1,0,0), e4=(0,0,1,0), e5=(0,0,0,1)",
        "fields": [
            [1, 0, 0, -z2],
            [A2, B2, C2, -z3 - B2*z1 + D2],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    },
    "subcase_1_2": {
        "name": "Подслучай 1.2 (a1≡0, a2(z1)≠0)",
        "description": "e1=(0,B1,C1,-z2-C1*z1+D1), e2=(1,0,0,-z3), e3=(0,1,0,0), e4=(0,0,1,0), e5=(0,0,0,1)",
        "fields": [
            [0, B1, C1, -z2 - C1*z1 + D1],
            [1, 0, 0, -z3],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    },
    "subcase_1_3": {
        "name": "Подслучай 1.3 (a1≡0, a2≡0)",
        "description": "Общий вид с функциями b1,c1,c2,d1,d2 от z1",
        "fields_symbolic": True,
        "fields_description": [
            "e1 = (0, b1(z1), c1(z1), -z2 + d1(z1))",
            "e2 = (0, c1(z1), c2(z1), -z3 + d2(z1))",
            "e3 = (0, 1, 0, 0)",
            "e4 = (0, 0, 1, 0)",
            "e5 = (0, 0, 0, 1)",
        ],
        # Конкретизированный вариант для численного анализа
        "fields": [
            [0, 1, z1, -z2 + z1**2],
            [0, z1, z1**2, -z3 + z1**3],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    },
    "subcase_2_general": {
        "name": "Подслучай 2 (общий вид для N5)",
        "description": "Пять базисных полей с функциями от z1 и z1,z2",
        "fields_symbolic": True,
        "fields_description": [
            "e1 = (a1(z1), b1(z1), c1(z1,z2), d1(z1,z2))",
            "e2 = (0, 1, c2(z1,z2), -z3+d2(z1,z2))",
            "e3 = (0, 0, c3(z1), -z2*c3(z1)+d3(z1))",
            "e4 = (0, 0, 1, 0)",
            "e5 = (0, 0, 0, 1)",
        ],
        "fields": [
            [1, z1, z1*z2, z1*z2 + z2],
            [0, 1, z2, -z3 + z2**2],
            [0, 0, z1, -z2*z1 + z1**2],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    }
}

# -----------------------------------------------------------------------
# Семейства R1-R96 (выборка ключевых семейств из классификации R-W)
# Структурные константы задаются в виде {(i,j,k): value}
# -----------------------------------------------------------------------

RW_FAMILIES = {
    "R1": {
        "name": "R1 — Нильпотентная алгебра g_{7,1}",
        "dim": 7,
        "description": "Свободная нильпотентная ступени 2",
        "constants": {
            (1, 2, 5): 1,
            (1, 3, 6): 1,
            (2, 3, 7): 1,
        }
    },
    "R2": {
        "name": "R2 — Алгебра g_{7,2}",
        "dim": 7,
        "description": "Нильпотентная ступени 3",
        "constants": {
            (1, 2, 3): 1,
            (1, 3, 5): 1,
            (2, 4, 6): 1,
        }
    },
    "R3": {
        "name": "R3 — Алгебра Гейзенберга h_3 ⊕ R^4",
        "dim": 7,
        "description": "Прямая сумма с абелевой частью",
        "constants": {
            (1, 2, 3): 1,
        }
    },
    "R10": {
        "name": "R10 — Разложимая g_{7,10}",
        "dim": 7,
        "description": "Нильпотентная ступени 4",
        "constants": {
            (1, 2, 3): 1,
            (1, 3, 4): 1,
            (1, 4, 5): 1,
        }
    },
    "R25": {
        "name": "R25 — Алгебра g_{7,25}",
        "dim": 7,
        "description": "Нильпотентная с центром размерности 3",
        "constants": {
            (1, 2, 5): 1,
            (1, 3, 6): 1,
            (2, 4, 7): 1,
            (3, 4, 5): -1,
        }
    },
}


class BatchProcessor:
    """
    Пакетный обработчик для анализа семейств алгебр Ли.
    """

    def __init__(self, test_point=None):
        """
        test_point: точка для анализа орбит.
        По умолчанию — общая точка (1, i, 1+i, i).
        """
        if test_point is None:
            self.test_point = {z1: 1, z2: 1j, z3: 1+1j, z4: 1j}
        else:
            self.test_point = test_point

    # ------------------------------------------------------------------
    # Анализ встроенных подслучаев
    # ------------------------------------------------------------------

    def analyze_subcase(self, subcase_key: str, point=None) -> dict:
        """
        Анализирует один встроенный подслучай.
        """
        if subcase_key not in BUILTIN_SUBCASES:
            return {'error': f"Подслучай '{subcase_key}' не найден"}

        sc = BUILTIN_SUBCASES[subcase_key]
        fields = sc['fields']
        p = point or self.test_point

        algebra = LieAlgebra(fields, name=sc['name'])
        analyzer = OrbitAnalyzer(algebra)

        jacobi = algebra.check_jacobi_all()
        orbit_info = analyzer.is_hypersurface_orbit(p)
        levi = analyzer.levi_nondegeneracy(p)

        return {
            'name': sc['name'],
            'description': sc.get('description', ''),
            'jacobi': jacobi,
            'orbit_dim': orbit_info['orbit_dim'],
            'is_hypersurface': orbit_info['is_hypersurface'],
            'levi': levi,
            'algebra': algebra,
        }

    def analyze_all_subcases(self, point=None, progress_callback=None) -> list:
        """
        Анализирует все встроенные подслучаи.
        progress_callback(current, total, name) — колбэк прогресса.
        """
        results = []
        keys = list(BUILTIN_SUBCASES.keys())
        total = len(keys)

        for idx, key in enumerate(keys):
            if progress_callback:
                progress_callback(idx, total, BUILTIN_SUBCASES[key]['name'])
            result = self.analyze_subcase(key, point)
            result['key'] = key
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Анализ семейств R-W
    # ------------------------------------------------------------------

    def build_algebra_from_rw(self, family_key: str) -> LieAlgebra:
        """
        Строит алгебру Ли из таблицы структурных констант семейства R-W.
        Использует регулярное представление (присоединённое представление).
        """
        if family_key not in RW_FAMILIES:
            return None

        fam = RW_FAMILIES[family_key]
        n = fam['dim']
        constants = fam['constants']

        # Строим структурные константы
        from sympy import zeros as sz
        C = [[[sympify(0)] * n for _ in range(n)] for _ in range(n)]
        for (i, j, k), val in constants.items():
            C[k-1][i-1][j-1] = sympify(val)
            C[k-1][j-1][i-1] = -sympify(val)

        # Создаём алгебру Ли через структурные константы
        return LieAlgebraFromConstants(n, C, name=fam['name'])

    def analyze_rw_family(self, family_key: str) -> dict:
        """
        Анализирует семейство R-W: проверяет тождество Якоби.
        """
        if family_key not in RW_FAMILIES:
            return {'error': f"Семейство '{family_key}' не найдено"}

        fam = RW_FAMILIES[family_key]
        algebra = self.build_algebra_from_rw(family_key)

        if algebra is None:
            return {'error': 'Не удалось построить алгебру'}

        jacobi = algebra.check_jacobi_all()

        return {
            'name': fam['name'],
            'description': fam.get('description', ''),
            'dim': fam['dim'],
            'jacobi': jacobi,
            'algebra': algebra,
        }

    def analyze_all_rw(self, progress_callback=None) -> list:
        """
        Анализирует все семейства R-W из встроенной базы.
        """
        results = []
        keys = list(RW_FAMILIES.keys())
        total = len(keys)

        for idx, key in enumerate(keys):
            if progress_callback:
                progress_callback(idx, total, RW_FAMILIES[key]['name'])
            result = self.analyze_rw_family(key)
            result['key'] = key
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Форматирование результатов пакетной обработки
    # ------------------------------------------------------------------

    def format_batch_results(self, results: list) -> str:
        """Форматирует результаты пакетной обработки."""
        lines = ["=" * 70, "РЕЗУЛЬТАТЫ ПАКЕТНОЙ ОБРАБОТКИ", "=" * 70, ""]

        for res in results:
            lines.append(f"▶ {res.get('name', res.get('key', '?'))}")
            if 'description' in res:
                lines.append(f"  {res['description']}")

            if 'error' in res:
                lines.append(f"  ОШИБКА: {res['error']}")
                lines.append("")
                continue

            jacobi = res.get('jacobi', {})
            j_passed = jacobi.get('passed', None)
            lines.append(f"  Якоби: {'✓ Выполнено' if j_passed else '✗ Нарушено'}")

            if not j_passed:
                for triple in jacobi.get('violations', [])[:3]:
                    lines.append(f"    - Нарушение в тройке {triple}")

            if 'orbit_dim' in res:
                lines.append(f"  Размерность орбиты: {res['orbit_dim']}")
                lines.append(f"  Гиперповерхность: {'Да' if res['is_hypersurface'] else 'Нет'}")

            lines.append("")

        return "\n".join(lines)


# -----------------------------------------------------------------------
# Вспомогательный класс: алгебра Ли из структурных констант
# -----------------------------------------------------------------------

from sympy import sympify


class LieAlgebraFromConstants:
    """
    Алгебра Ли, заданная таблицей структурных констант.
    Адаптер для совместимости с LieAlgebra.
    """

    def __init__(self, dim: int, C: list, name: str = ""):
        self.dim = dim
        self.C = C  # C[k][i][j]
        self.name = name
        self.fields = None  # Нет явных векторных полей

    def bracket_constants(self, i: int, j: int) -> list:
        """Возвращает C^k_{ij} для всех k."""
        return [self.C[k][i][j] for k in range(self.dim)]

    def jacobi_identity(self, i: int, j: int, k: int) -> list:
        """
        J^m(i,j,k) = sum_l (C^l_{ij} * C^m_{lk} + C^l_{jk} * C^m_{li} + C^l_{ki} * C^m_{lj})
        """
        n = self.dim
        result = []
        for m in range(n):
            val = sympify(0)
            for l in range(n):
                val += self.C[l][i][j] * self.C[m][l][k]
                val += self.C[l][j][k] * self.C[m][l][i]
                val += self.C[l][k][i] * self.C[m][l][j]
            result.append(val)
        return result

    def check_jacobi_all(self) -> dict:
        n = self.dim
        violations = []
        details = {}
        passed = True

        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    J = self.jacobi_identity(i, j, k)
                    non_zero = [c for c in J if c != 0]
                    if non_zero:
                        passed = False
                        violations.append((i+1, j+1, k+1))
                        details[(i+1, j+1, k+1)] = J

        return {
            'passed': passed,
            'violations': violations,
            'details': details
        }

    def commutator_table_data(self) -> list:
        n = self.dim
        table = []
        for i in range(n):
            row = []
            for j in range(n):
                coeffs = self.bracket_constants(i, j)
                non_zero = [(k+1, c) for k, c in enumerate(coeffs) if c != 0]
                if not non_zero:
                    row.append("0")
                else:
                    parts = [f"{c}·e{k}" for k, c in non_zero]
                    row.append("+".join(parts))
            table.append(row)
        return table
