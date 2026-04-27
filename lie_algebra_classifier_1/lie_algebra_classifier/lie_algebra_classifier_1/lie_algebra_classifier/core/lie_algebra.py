"""
Модуль ядра алгебры Ли (LieAlgebra).
Реализует класс LieAlgebra, который:
  1. Вычисляет скобку Ли двух векторных полей.
  2. Вычисляет матрицу структурных констант C^k_{ij}.
  3. Проверяет тождество Якоби J(i,j,k) = 0.
"""

from sympy import (
    symbols, sympify, Matrix, zeros, diff, simplify,
    expand, Rational, Symbol
)
from core.parser import COORD_SYMBOLS, z1, z2, z3, z4

COORDS = [z1, z2, z3, z4]  # координаты в C^4


class LieAlgebra:
    """
    Алгебра Ли, заданная набором векторных полей на C^4.
    Каждое поле e_i представлено как список из 4 символьных функций
    (компонент по координатам z1, z2, z3, z4).
    """

    def __init__(self, fields: list, name: str = "Алгебра Ли"):
        """
        fields: список векторных полей [[f1,f2,f3,f4], ...].
        """
        self.name = name
        self.fields = fields
        self.dim = len(fields)
        self._bracket_cache = {}
        self._structure_constants = None

    # ------------------------------------------------------------------
    # Скобка Ли
    # ------------------------------------------------------------------

    def lie_bracket(self, u: list, v: list) -> list:
        """
        Вычисляет скобку Ли [u, v] двух векторных полей.
        [u, v]^k = sum_j (u^j * d v^k/d z_j  -  v^j * d u^k/d z_j)
        """
        result = []
        for k in range(4):
            term = sympify(0)
            for j in range(4):
                term += u[j] * diff(v[k], COORDS[j])
                term -= v[j] * diff(u[k], COORDS[j])
            result.append(expand(term))
        return result

    def bracket(self, i: int, j: int) -> list:
        """
        Вычисляет [e_i, e_j] с кешированием (индексы с 0).
        """
        if (i, j) in self._bracket_cache:
            return self._bracket_cache[(i, j)]
        if (j, i) in self._bracket_cache:
            cached = self._bracket_cache[(j, i)]
            result = [-c for c in cached]
            self._bracket_cache[(i, j)] = result
            return result

        result = self.lie_bracket(self.fields[i], self.fields[j])
        self._bracket_cache[(i, j)] = result
        return result

    # ------------------------------------------------------------------
    # Структурные константы
    # ------------------------------------------------------------------

    def compute_structure_constants(self) -> list:
        """
        Вычисляет структурные константы C^k_{ij} разложением [e_i, e_j]
        по базису. Работает только если [e_i, e_j] линейно выражается
        через базисные поля с числовыми (или символьными) коэффициентами.

        Возвращает C[k][i][j] (индексы с 0).
        """
        n = self.dim
        # Для алгебр, заданных векторными полями, константы могут быть
        # функциями координат. Мы возвращаем символьное представление,
        # вычисляя разложение в точке p=0 или храня скобки как есть.
        C = [[[sympify(0)] * n for _ in range(n)] for _ in range(n)]

        for i in range(n):
            for j in range(i + 1, n):
                bracket_ij = self.bracket(i, j)
                coeffs = self._decompose(bracket_ij)
                for k, coeff in enumerate(coeffs):
                    C[k][i][j] = coeff
                    C[k][j][i] = -coeff

        self._structure_constants = C
        return C

    def _decompose(self, field: list):
        """
        Пытается разложить поле по базису e_1,...,e_n.
        Упрощённый вариант: решает систему символьных уравнений.
        Если разложение невозможно, возвращает нули.
        """
        from sympy import symbols as syms, solve, linsolve, Matrix

        n = self.dim
        c = syms(f'c0:{n}')

        # Составляем матрицу [e_1 | e_2 | ... | e_n] по строкам компонент
        # и решаем систему sum_k c_k * e_k^j = field^j
        equations = []
        for comp_idx in range(4):
            eq = sum(c[k] * self.fields[k][comp_idx] for k in range(n)) - field[comp_idx]
            equations.append(expand(eq))

        try:
            sol = solve(equations, list(c), dict=True)
            if sol:
                s = sol[0]
                return [s.get(c[k], sympify(0)) for k in range(n)]
        except Exception:
            pass

        return [sympify(0)] * n

    # ------------------------------------------------------------------
    # Тождество Якоби
    # ------------------------------------------------------------------

    def jacobi_identity(self, i: int, j: int, k: int) -> list:
        """
        Вычисляет J(i,j,k) = [[e_i,e_j],e_k] + [[e_j,e_k],e_i] + [[e_k,e_i],e_j].
        Возвращает список из 4 компонент (должны быть нулями).
        """
        eij = self.bracket(i, j)
        ejk = self.bracket(j, k)
        eki = self.bracket(k, i)

        t1 = self.lie_bracket(eij, self.fields[k])
        t2 = self.lie_bracket(ejk, self.fields[i])
        t3 = self.lie_bracket(eki, self.fields[j])

        result = [expand(t1[c] + t2[c] + t3[c]) for c in range(4)]
        return result

    def check_jacobi_all(self) -> dict:
        """
        Проверяет тождество Якоби для всех троек (i < j < k).
        Возвращает словарь:
          'passed': True/False
          'violations': список троек (i,j,k) с ненулевым якобианом
          'details': {(i,j,k): [J_comp1, ...]}
        """
        n = self.dim
        violations = []
        details = {}
        passed = True

        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    J = self.jacobi_identity(i, j, k)
                    # Упрощаем компоненты
                    J_simplified = [simplify(comp) for comp in J]
                    non_zero = [comp for comp in J_simplified if comp != 0]
                    if non_zero:
                        passed = False
                        violations.append((i + 1, j + 1, k + 1))
                        details[(i + 1, j + 1, k + 1)] = J_simplified

        return {
            'passed': passed,
            'violations': violations,
            'details': details
        }

    # ------------------------------------------------------------------
    # Таблица коммутаторов
    # ------------------------------------------------------------------

    def commutator_table_str(self) -> str:
        """
        Возвращает читаемую таблицу коммутаторов [e_i, e_j].
        """
        n = self.dim
        lines = [f"Таблица коммутаторов алгебры Ли '{self.name}'", ""]
        header = "     " + "  ".join(f"e{j+1:>3}" for j in range(n))
        lines.append(header)
        lines.append("-" * len(header))

        for i in range(n):
            row_parts = [f"e{i+1:<3}"]
            for j in range(n):
                if i == j:
                    row_parts.append("    0")
                elif j < i:
                    # Уже посчитано: [e_i,e_j] = -[e_j,e_i]
                    b = self.bracket(i, j)
                    row_parts.append(self._field_to_short_str(b))
                else:
                    b = self.bracket(i, j)
                    row_parts.append(self._field_to_short_str(b))
            lines.append("  ".join(row_parts))

        return "\n".join(lines)

    def commutator_table_data(self) -> list:
        """
        Возвращает таблицу как 2D список строк для отображения в GUI.
        """
        n = self.dim
        table = []
        for i in range(n):
            row = []
            for j in range(n):
                if i == j:
                    row.append("0")
                else:
                    b = self.bracket(i, j)
                    row.append(self._field_to_short_str(b))
            table.append(row)
        return table

    def _field_to_short_str(self, field: list) -> str:
        """Краткое строковое представление векторного поля."""
        non_zero = [(k, field[k]) for k in range(4) if field[k] != 0]
        if not non_zero:
            return "0"
        parts = []
        for k, expr in non_zero:
            parts.append(f"({expr})∂/∂z{k+1}")
        return "+".join(parts)

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    def __repr__(self):
        return (f"LieAlgebra(name='{self.name}', dim={self.dim}, "
                f"fields_count={len(self.fields)})")
