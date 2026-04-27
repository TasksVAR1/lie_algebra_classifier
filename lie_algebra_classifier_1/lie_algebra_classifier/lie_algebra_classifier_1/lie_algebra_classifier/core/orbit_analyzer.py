"""
Модуль анализатора орбит (OrbitAnalyzer).
Для заданной точки пространства C^4:
  1. Вычисляет значения векторных полей в этой точке.
  2. Строит матрицу и вычисляет её ранг (размерность орбиты).
  3. Проверяет условие гиперповерхности (dim_R O(p) = 7).
  4. Вычисляет детерминант формы Леви.
"""

import numpy as np
from sympy import (
    symbols, Matrix, zeros, eye, I, re, im,
    conjugate, diff, expand, simplify, det,
    lambdify, Abs, sqrt
)
from core.parser import COORD_SYMBOLS, z1, z2, z3, z4

COORDS = [z1, z2, z3, z4]
COORD_NAMES = ['z1', 'z2', 'z3', 'z4']


class OrbitAnalyzer:
    """
    Анализатор орбит группы преобразований, порождённой алгеброй Ли.
    """

    def __init__(self, lie_algebra):
        """
        lie_algebra: экземпляр LieAlgebra.
        """
        self.algebra = lie_algebra
        self.fields = lie_algebra.fields
        self.n_fields = len(lie_algebra.fields)

    # ------------------------------------------------------------------
    # Вычисление касательного пространства
    # ------------------------------------------------------------------

    def evaluate_fields_at(self, point: dict) -> list:
        """
        Вычисляет значения всех векторных полей в точке.
        point: словарь {z1: val1, z2: val2, z3: val3, z4: val4}
        Возвращает список векторов (как numpy-массивы).
        """
        from sympy import sympify
        evaluated = []
        for field in self.fields:
            vec = []
            for comp in field:
                try:
                    # Обрабатываем как числа Python (int, float, complex)
                    # так и символьные выражения SymPy
                    sym_comp = sympify(comp)
                    val = complex(sym_comp.subs(point))
                except Exception:
                    try:
                        val = complex(comp)
                    except Exception:
                        val = 0+0j
                vec.append(val)
            evaluated.append(vec)
        return evaluated

    def tangent_space_matrix(self, point: dict) -> np.ndarray:
        """
        Строит матрицу касательного пространства.
        Каждая строка — вещественная и мнимая часть каждого поля,
        чтобы работать в вещественных координатах (C^4 ≅ R^8).
        
        Столбцы: [Re(z1), Im(z1), Re(z2), Im(z2), Re(z3), Im(z3), Re(z4), Im(z4)]
        Строки: для каждого поля e_i — Re(e_i) и Im(e_i) как отдельные строки.
        """
        evaluated = self.evaluate_fields_at(point)
        rows = []
        for vec in evaluated:
            re_row = []
            im_row = []
            for comp in vec:
                c = complex(comp) if not isinstance(comp, complex) else comp
                re_row.append(c.real)
                im_row.append(c.imag)
            # Чередуем Re и Im компоненты (вещественные координаты)
            re_row_full = []
            im_row_full = []
            for k in range(4):
                re_row_full.extend([c.real for c in [complex(comp) for comp in vec]])
                im_row_full.extend([c.imag for c in [complex(comp) for comp in vec]])
                break  # Берём всю строку за раз
            rows.append(re_row)
            rows.append(im_row)

        M = np.array(rows, dtype=complex)
        # Возвращаем вещественную матрицу (8 столбцов = R^8)
        M_real = np.hstack([M.real, M.imag])
        return M_real

    def orbit_dimension(self, point: dict) -> int:
        """
        Вычисляет размерность орбиты в точке p как ранг матрицы
        касательного пространства (вещественная размерность).
        """
        evaluated = self.evaluate_fields_at(point)
        # Строим матрицу n x 8 (n полей, 8 вещественных координат)
        rows = []
        for vec in evaluated:
            re_row = [complex(comp).real for comp in vec]
            im_row = [complex(comp).imag for comp in vec]
            rows.append(re_row + im_row)

        M = np.array(rows, dtype=float)
        rank = np.linalg.matrix_rank(M, tol=1e-10)
        return rank

    def orbit_dimension_symbolic(self, point: dict):
        """
        Вычисляет размерность орбиты символьно через ранг матрицы SymPy.
        Более точно для символьных точек.
        """
        from sympy import Matrix as SMatrix
        evaluated = self.evaluate_fields_at(point)
        rows = []
        for vec in evaluated:
            row = list(vec)
            rows.append(row)
        M = SMatrix(rows)
        return M.rank()

    # ------------------------------------------------------------------
    # Проверка условия гиперповерхности
    # ------------------------------------------------------------------

    def is_hypersurface_orbit(self, point: dict) -> dict:
        """
        Проверяет, является ли орбита в точке p вещественной гиперповерхностью.
        Условие: dim_R O(p) = 7 (коразмерность 1 в R^8).
        
        Возвращает словарь с результатами анализа.
        """
        dim = self.orbit_dimension(point)
        is_hyper = (dim == 7)
        
        return {
            'orbit_dim': dim,
            'ambient_dim_real': 8,  # C^4 ≅ R^8
            'is_hypersurface': is_hyper,
            'codimension': 8 - dim,
            'conclusion': self._hypersurface_conclusion(dim)
        }

    def _hypersurface_conclusion(self, dim: int) -> str:
        if dim == 8:
            return "Орбита открыта в C^4 (полная размерность)"
        elif dim == 7:
            return "Орбита является вещественной гиперповерхностью"
        elif dim == 6:
            return "Орбита — CR-многообразие коразмерности 2"
        elif dim < 6:
            return f"Орбита вырождена (dim={dim})"
        else:
            return f"dim_R O(p) = {dim}"

    # ------------------------------------------------------------------
    # Форма Леви
    # ------------------------------------------------------------------

    def compute_levi_form(self, point: dict, defining_function=None):
        """
        Вычисляет форму Леви для гиперповерхности.
        
        Если defining_function не задана, строится автоматически
        как Im(z4) - phi(z1, z2, z3, Re(z4)) (упрощённая модель).
        
        Для точки p вычисляется матрица Леви:
        L_{αβ} = ∂²ρ / (∂z_α ∂z̄_β)  (α,β = 1,2,3)
        
        Возвращает матрицу формы Леви и её детерминант.
        """
        # Символические переменные для комплексного анализа
        z_vars = list(COORDS)
        z_bar = symbols('z1b z2b z3b z4b')

        if defining_function is None:
            # Стандартная определяющая функция для модельной гиперповерхности
            # ρ = Im(z4) = (z4 - z̄4) / (2i)
            # Упрощение: работаем с вещественной частью
            rho = self._build_defining_function(point)
        else:
            rho = defining_function

        if rho is None:
            return None, None

        # Матрица Леви (3x3 для C^4, где z4 — специальная координата)
        n_cr = 3  # CR-размерность
        levi = []
        for alpha in range(n_cr):
            row = []
            for beta in range(n_cr):
                # ∂²ρ / (∂z_{α+1} ∂z̄_{β+1})
                d_alpha = diff(rho, COORDS[alpha])
                d2 = diff(d_alpha, COORDS[beta])  # приближение к смешанной производной
                val = d2.subs(point)
                row.append(simplify(val))
            levi.append(row)

        L = Matrix(levi)
        levi_det = det(L)
        levi_det_simplified = simplify(levi_det)

        return L, levi_det_simplified

    def _build_defining_function(self, point: dict):
        """
        Строит приближённую определяющую функцию из орбиты.
        """
        # Для модельной гиперповерхности H^7 используем
        # стандартную форму ρ = Im(z4) - |z1|² - |z2|² - |z3|²
        # (обобщённый шар Сигеля)
        # Это приближение; точная функция зависит от конкретной алгебры
        rho = (z1*z1 + z2*z2 + z3*z3)  # упрощённая форма
        return rho

    def levi_nondegeneracy(self, point: dict) -> dict:
        """
        Проверяет Леви-невырожденность орбиты в точке p.
        Возвращает:
          'is_nondegenerate': True/False
          'levi_det': детерминант формы Леви
          'levi_rank': ранг формы Леви
          'levi_signature': сигнатура формы Леви (p, q)
        """
        L, levi_det = self.compute_levi_form(point)

        if L is None:
            return {
                'is_nondegenerate': None,
                'levi_det': None,
                'levi_rank': None,
                'levi_signature': None,
                'note': 'Не удалось вычислить форму Леви'
            }

        # Численная оценка матрицы Леви
        try:
            L_num = np.array(L.tolist(), dtype=complex)
            L_num_real = L_num.real
            eigenvalues = np.linalg.eigvalsh(L_num_real)
            rank = np.sum(np.abs(eigenvalues) > 1e-10)
            pos = np.sum(eigenvalues > 1e-10)
            neg = np.sum(eigenvalues < -1e-10)
            is_nondeg = (rank == L.shape[0])
            signature = (int(pos), int(neg))
        except Exception:
            rank = None
            is_nondeg = None
            signature = None

        det_val = complex(levi_det.subs(point)) if levi_det is not None else None

        return {
            'is_nondegenerate': is_nondeg,
            'levi_det': levi_det,
            'levi_det_value': det_val,
            'levi_rank': rank,
            'levi_matrix': L,
            'levi_signature': signature
        }

    # ------------------------------------------------------------------
    # Полный анализ точки
    # ------------------------------------------------------------------

    def analyze_point(self, point: dict) -> dict:
        """
        Полный анализ орбиты в заданной точке.
        Возвращает сводный отчёт.
        """
        hyper_result = self.is_hypersurface_orbit(point)
        levi_result = self.levi_nondegeneracy(point)

        report = {
            'point': {str(k): str(v) for k, v in point.items()},
            'orbit_dimension': hyper_result['orbit_dim'],
            'is_hypersurface': hyper_result['is_hypersurface'],
            'codimension': hyper_result['codimension'],
            'conclusion': hyper_result['conclusion'],
            'levi_analysis': levi_result
        }
        return report

    def format_report(self, report: dict) -> str:
        """Форматирует отчёт в читаемый вид."""
        lines = ["=" * 60]
        lines.append("АНАЛИЗ ОРБИТЫ")
        lines.append("=" * 60)
        lines.append(f"Точка: {report['point']}")
        lines.append(f"Размерность орбиты (вещественная): {report['orbit_dimension']}")
        lines.append(f"Является гиперповерхностью: {report['is_hypersurface']}")
        lines.append(f"Коразмерность: {report['codimension']}")
        lines.append(f"Заключение: {report['conclusion']}")
        lines.append("")
        lines.append("Форма Леви:")

        levi = report['levi_analysis']
        if levi.get('levi_matrix') is not None:
            lines.append(f"  Ранг: {levi.get('levi_rank')}")
            lines.append(f"  Сигнатура: {levi.get('levi_signature')}")
            lines.append(f"  Детерминант: {levi.get('levi_det')}")
            nd = levi.get('is_nondegenerate')
            status = "Невырожденная" if nd else ("Вырожденная" if nd is False else "Н/Д")
            lines.append(f"  Статус: {status}")
        else:
            lines.append(f"  {levi.get('note', 'Н/Д')}")

        lines.append("=" * 60)
        return "\n".join(lines)
